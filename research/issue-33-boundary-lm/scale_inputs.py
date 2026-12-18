"""Build nested, exact-input-disjoint weak supervision from train-only fragments."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from literal_corpus import FRAGMENTS, MANIFEST, MANIFEST_SHA256
from lexicon import load_lexicon
from ruby_extents import load_spans
from retention_data import checked_groups, require, sha
from teacher_pairs import history, key
from sakura_rerank.data.contracts import canonical_json_hash
from sakura_rerank.data.growth_numeric import eligible_target
from sakura_rerank.data.jawiki_preprocess import SurfaceMatcher, ExtractorConfig
from sakura_rerank.data.source_quality import quality_flags
from sakura_rerank.research_tiny import character_ids
from sakura_rerank.source_model_inputs import encode_snapshot, INPUT_NAMES

SIZES = (10000, 50000, 100000, 300000)
BOUND = {
    "lexicon.jsonl": "62de2b993f4a613ebfbdfd4d5b26438653fa03cd9cd57a825c4263559ae1276b",
    "ruby.json": "40a3de8476e33d3accdca55272f63e2bb0b77f719991ef478f551ba9024d39cd",
    "history.json": "886ac8321d574741fb29553833ae8dd583de740d25cabd794250476bae15ab5a",
}


def inputs(directory):
    if not (directory / "lexicon.jsonl").exists():
        with (directory / "lexicon.jsonl").open("xb") as stream:
            for row in load_lexicon().values():
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
    if not (directory / "ruby.json").exists():
        (directory / "ruby.json").write_bytes(json.dumps(load_spans(), sort_keys=True).encode())
    if not (directory / "history.json").exists():
        (directory / "history.json").write_bytes(json.dumps(sorted(history())).encode())
    for name, digest in BOUND.items():
        require(sha(directory / name) == digest, "changed source cache: " + name)
    excluded = set(json.loads((directory / "history.json").read_bytes()))
    for rows in checked_groups().values():
        excluded.update(map(key, rows))
    with (directory / "lexicon.jsonl").open("rb") as stream:
        native = {row["reading"]: row for row in map(json.loads, stream)}
    return native, json.loads((directory / "ruby.json").read_bytes()), excluded


def witnesses(spans, start, end, reading):
    overlap = [(a, b, value) for a, b, value in spans if a < end and b > start]
    return not overlap or overlap == [(start, end, reading)]


def pool(native, ruby, excluded):
    require(sha(MANIFEST) == MANIFEST_SHA256, "training manifest")
    require(sha(FRAGMENTS) == json.loads(MANIFEST.read_bytes())["artifacts"][FRAGMENTS.name], "fragments")
    dictionary, sources = {}, []
    with FRAGMENTS.open("rb") as stream:
        for row in map(json.loads, stream):
            require(row["population"] == "train" and row["corpus"] in ("jawiki", "aozora"), "wrong source")
            target, reading = row["target"], row["reading"]
            require(dictionary.setdefault(target, reading) == reading, "inconsistent dictionary")
            sources.append((row["stable_id"], row["corpus"], row["left_context"]+target))
    matcher = SurfaceMatcher([dict(surface=k, readings=[v]) for k, v in dictionary.items()],
                             ExtractorConfig(max_records_per_page=128, max_surface_chars=64,
                                             min_reading_chars=3, max_reading_chars=32))
    positions = {}
    for surface, reading in dictionary.items():
        candidates = native[reading]["candidate_snapshots"]["production_top6"]["candidates"]
        if eligible_target(surface, candidates)[0]:
            positions[surface] = next(i for i, c in enumerate(candidates) if c["surface"] == surface)
    counts, unique, conflict = Counter(), {}, set()
    for stable, corpus, text in sources:
        spans = ruby[stable] if corpus == "aozora" else []
        for start, end, surface in matcher.matches(text):
            counts["matched"] += 1
            reading = dictionary[surface]
            context = text[max(0, start-64):start]
            if start < 8 or quality_flags(context, surface):
                counts["short_or_flagged"] += 1
                continue
            digest = canonical_json_hash([context, reading])
            if digest in excluded:
                counts["prior_input"] += 1
                continue
            if not witnesses(spans, start, end, reading):
                counts["ruby_hold"] += 1
                conflict.add(digest)
                continue
            if surface not in positions:
                counts["not_rankable"] += 1
                continue
            if digest in unique:
                counts["repeated"] += 1
                if unique[digest][2] != positions[surface]:
                    conflict.add(digest)
                continue
            unique[digest] = (context, reading, positions[surface], corpus, stable, start)
    for digest in conflict:
        if unique.pop(digest, None) is not None:
            counts["conflicting_input"] += 1
    counts["eligible"] = len(unique)
    require(sum(counts.values()) == counts["matched"] * 2, "selection accounting")
    return unique, counts


def prepare(directory):
    native, ruby, excluded = inputs(directory)
    eligible, counts = pool(native, ruby, excluded)
    print(json.dumps(counts), flush=True)
    require(len(eligible) >= max(SIZES), "insufficient distinct inputs")
    digests = sorted(eligible)[:max(SIZES)]
    rows = [eligible[k] for k in digests]
    del eligible
    report = dict(selection=counts, independent_gold=False, sizes={})
    for size in SIZES:
        part = rows[:size]
        report["sizes"][size] = dict(sources=Counter(r[3] for r in part),
                                     readings=len({r[1] for r in part}),
                                     labels=Counter(r[2] for r in part),
                                     inputs_hash=canonical_json_hash(digests[:size]),
                                     provenance_hash=canonical_json_hash(part))
    words = sorted({row[1] for row in rows})
    indices = {r: i for i, r in enumerate(words)}
    table = [encode_snapshot(native[r])[0] for r in words]
    compact = {name: np.concatenate([r[name] for r in table]) for name in INPUT_NAMES[2:]}
    compact["word_index"] = np.asarray([indices[r[1]] for r in rows], dtype=np.int64)
    compact["gold"] = np.asarray([r[2] for r in rows], dtype=np.int64)
    compact["context_ids"] = np.array([character_ids(r[0], 64)[0] for r in rows], dtype=np.int32)
    compact["context_lengths"] = np.asarray([len(r[0]) for r in rows], dtype=np.int64)
    output = directory / "train.npz"
    with output.open("xb") as stream:
        np.savez(stream, **compact)
    report["cache_hash"] = sha(output)
    with (directory / "training.json").open("xb") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True).encode()+b"\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
