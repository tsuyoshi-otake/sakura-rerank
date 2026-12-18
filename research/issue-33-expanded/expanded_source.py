"""Bounded, deterministic research-corpus pass, with source-level exclusions."""
import bz2
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import mmap
from pathlib import Path
import re
import sys
import time
import xml.etree.ElementTree as ET

from sakura_rerank.data.growth_corpus import partition, wiki_page_selected
from sakura_rerank.data.jawiki_preprocess import clean_wikitext
from sakura_rerank.data.source_quality import quality_flags
from ruby_extents import RUBY, RECEIPTS_SHA, _work, _checked

DUMP = Path("data/downloads/jawiki-20260801-pages-articles-multistream.xml.bz2")
HISTORICAL = Path("data/generated/issue-33-data-growth-v1/historical-articles.json")
DUMP_SHA = "4822a58b180fc0057ce6f64325f11c34fe6396fb5ed2e4a04eaf7a9658acc12d"
OLD_SHA = "5204858add57e0aee4da8be6e79013699fa9046daa5b534d43902e27a4b43eb1"
SIZE = 100_000_000
WIDTH = 96


def allowed(article, excluded):
    return (article.isdigit() and "jawiki-page-" + article not in excluded
            and not any(wiki_page_selected(article, slot) for slot in (0, 1))
            and partition("jawiki", article) == "train")


def windows(text):
    if len(text) < 16 or not re.search("[ぁ-ゖァ-ヺ一-鿿]", text):
        return
    for start in range(0, len(text), WIDTH):
        piece = text[start:start+WIDTH]
        cut = len(piece)//2
        if len(piece) >= 16 and not quality_flags(piece[:cut], piece[cut:]):
            yield piece


def indexes(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DUMP_SHA:
            raise ValueError("dump digest changed")
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
            positions = [m.start() for m in re.finditer(b"BZh91AY&SY", data)]
    if len(positions) < 1000 or positions[0] != 0:
        raise ValueError("multistream boundaries unavailable")
    # Header and footer are separate from the page streams. Do not favor low page IDs.
    ranges = list(zip(positions[1:-2], positions[2:-1]))
    return sorted(ranges, key=lambda r: hashlib.sha256(str(r[0]).encode()).digest())[:6000]


def init_worker():
    global excluded
    excluded = set(json.loads(_checked(HISTORICAL, OLD_SHA)))


def extract(offset):
    begin, end = offset
    with DUMP.open("rb") as stream:
        stream.seek(begin)
        raw = bz2.decompress(stream.read(end-begin))
    articles = []
    for page in ET.fromstring(b"<pages>" + raw + b"</pages>"):
        article = page.findtext("id") or ""
        if (page.findtext("ns") != "0" or page.find("redirect") is not None
                or not allowed(article, excluded)):
            continue
        body = page.findtext("revision/text") or ""
        if not body or len(body) > 1_000_000:
            continue
        paragraphs, _ = clean_wikitext(body)
        pieces = [chunk for paragraph in paragraphs for chunk in windows(paragraph)]
        if pieces:
            articles.append(("jawiki", article, pieces))
    return articles


def aozora():
    receipts = json.loads(_checked(RUBY / "source-receipts.json", RECEIPTS_SHA))
    for work in receipts:
        pieces = [piece for paragraph in _work(work) for piece in windows(paragraph["text"])]
        yield "aozora", work["work_id"], pieces


def protected():
    from retention_data import checked_groups, GROWTH, sha
    from protected_context import SOURCE_PANELS
    rows = [(context, target) for name, group in checked_groups().items() if name != "train"
            for _, context, target in group]
    selection = GROWTH / "isolation/selected.jsonl"
    if sha(selection) != "fc66cef7c60c44f6efa8862ab9519be6fd17ff34424e26a7f63496659ae3b069":
        raise ValueError("growth selection changed")
    with selection.open("rb") as stream:
        rows.extend((r["left_context"], r["target"]) for r in map(json.loads, stream)
                    if r["population"] == "evaluation")
    for folder, _, suffix, _, digest, _ in SOURCE_PANELS.values():
        path = Path("data/generated") / folder / ("forward-targets.jsonl" + suffix)
        if sha(path) != digest:
            raise ValueError("source boundary changed")
        with (gzip.open if suffix else open)(path, "rb") as stream:
            rows.extend((r["left_context"], r["target"]) for r in map(json.loads, stream))
    # Exclude short anchors spanning the requested conversion boundary, including literal repeats.
    return {(c + t)[-8:] for c, t in rows if len(c+t) >= 8}


def collect(directory):
    start = time.monotonic()
    protected_endings = protected()
    seen, counts, sources = set(), Counter(), {}
    hashes = hashlib.sha256()
    total = 0
    offsets = indexes(DUMP)
    with (directory / "expanded.txt").open("xb") as stream:
        def consume(items):
            nonlocal total
            for corpus, identity, pieces in items:
                for text in pieces:
                    if total >= SIZE:
                        return
                    digest = hashlib.sha256(text.encode()).digest()
                    if digest in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(digest)
                    if any(text[i:i+8] in protected_endings for i in range(len(text)-7)):
                        counts["anchor_overlap"] += 1
                        continue
                    if any(c in text for c in "\r\n"):
                        raise ValueError("ambiguous text boundary")
                    counts[corpus] += len(text)
                    counts["windows"] += 1
                    total += len(text)
                    sources[(corpus, identity)] = sources.get((corpus, identity), 0) + 1
                    raw = text.encode()+b"\n"
                    stream.write(raw)
                    hashes.update(raw)
        consume(aozora())
        print("Aozora", total, flush=True)
        with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as executor:
            for i in range(0, len(offsets), 16):
                if time.monotonic()-start > 1500:
                    raise TimeoutError("source budget")
                for articles in executor.map(extract, offsets[i:i+16], timeout=120):
                    consume(articles)
                if i % 128 == 0:
                    print(i+16, total, flush=True)
                if total >= SIZE:
                    break
    if not SIZE <= total < SIZE+WIDTH:
        raise ValueError("incomplete corpus")
    manifest = dict(tokens=total, counts=counts, anchors=len(protected_endings),
                    documents=Counter(c for c, _ in sources), text_sha256=hashes.hexdigest(),
                    dump_sha256=DUMP_SHA, source_ids_sha256=hashlib.sha256(
                        json.dumps(sorted(sources.items())).encode()).hexdigest())
    (directory / "expanded.json").write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode()+b"\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
