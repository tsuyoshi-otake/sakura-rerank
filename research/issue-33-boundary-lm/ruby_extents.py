"""Recover original Aozora annotations across each frozen training fragment."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from literal_corpus import FRAGMENTS, MANIFEST, MANIFEST_SHA256, ROOT
from sakura_rerank.data.aozora_ruby_evidence import paragraphs_with_ruby, ruby_state


RUBY = ROOT / "data/generated/issue-48-contrast-data-v1/ruby-v1"
ARCHIVES = ROOT / "data/generated/issue-33-data-growth-v1/aozora-download"
# reports/issue-48-ruby-evidence-v1.json, artifacts
RECEIPTS_SHA = "99d2c6d1ef9f3fdea93928b72f215694349d15a6522dc27820ede68abd25d461"
EVIDENCE_SHA = "802fcafaef4b0f4cecc32fc7416172e62a32099809a2b07b5552f00c4736f415"


def _checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("ruby source artifact changed")
    return raw


def _rows(path, digest):
    observed = sha256()
    with path.open("rb") as stream:
        for line in stream:
            observed.update(line)
            yield json.loads(line)
    if observed.hexdigest() != digest:
        raise ValueError("ruby row inventory changed")


def _work(receipt):
    raw = _checked(ARCHIVES / (receipt["work_id"] + ".zip"), receipt["archive_sha256"])
    with ZipFile(BytesIO(raw)) as archive:
        entry, = archive.infolist()
        if entry.is_dir() or entry.file_size != receipt["decoded_bytes"]:
            raise ValueError("unexpected ruby archive member")
        text = archive.read(entry)
    if sha256(text).hexdigest() != receipt["decoded_sha256"]:
        raise ValueError("ruby original source changed")
    paragraphs, _ = paragraphs_with_ruby(text)
    if len(paragraphs) != receipt["paragraph_count"]:
        raise ValueError("ruby paragraph count changed")
    return paragraphs


def _relative_spans(paragraph, begin, end):
    """Return half-open offsets. A clipped or uncertain span cannot certify a reading."""
    if paragraph["flags"]["orphan_marker"]:
        return [(0, end - begin, None)]
    spans = []
    for span in paragraph["spans"]:
        a, b = span["start"], span["end"]
        if a == b and begin <= a < end:
            return [(0, end - begin, None)]
        if a >= end or b <= begin:
            continue
        reading = None
        if begin <= a and b <= end:
            kana = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in span["reading"])
            state, _ = ruby_state(paragraph, a, b, kana)
            if state == "exact_ruby_reading_match":
                reading = kana
        spans.append((max(a, begin) - begin, min(b, end) - begin, reading))
    return spans


def load_spans() -> dict[str, list[tuple[int, int, str | None]]]:
    """Index every admitted Aozora ID against its exact left_context + target."""
    manifest = json.loads(_checked(MANIFEST, MANIFEST_SHA256))
    receipts = json.loads(_checked(RUBY / "source-receipts.json", RECEIPTS_SHA))
    works = {item["work_id"]: item for item in receipts}
    locations = {row["stable_id"]: (row["paragraph_index"], row["paragraph_start"],
                                    row["paragraph_end"], row["source_line_sha256"])
                 for row in _rows(RUBY / "evidence.jsonl", EVIDENCE_SHA)}
    if len(works) != 546 or len(locations) != 58813:
        raise ValueError("unexpected ruby evidence population")
    grouped = defaultdict(list)
    for row in _rows(FRAGMENTS, manifest["artifacts"][FRAGMENTS.name]):
        if row["corpus"] != "aozora":
            continue
        work = row["source_id"]
        if row["population"] != "train" or row["source_revision"] != works[work]["decoded_sha256"]:
            raise ValueError("ruby work provenance mismatch")
        grouped[work].append((row["stable_id"], row["left_context"], row["target"]))
    result = {}
    for work, receipt in works.items():
        if len(grouped[work]) != receipt["target_rows"]:
            raise ValueError("ruby training work extent changed")
        paragraphs = _work(receipt)
        for stable_id, context, target in grouped[work]:
            index, start, end, line_sha = locations.pop(stable_id)
            paragraph = paragraphs[index]
            begin = max(0, start - 64)
            if (paragraph["source_line_sha256"] != line_sha
                    or paragraph["text"][begin:start] != context
                    or paragraph["text"][start:end] != target):
                raise ValueError("original ruby source does not match the fragment")
            result[stable_id] = _relative_spans(paragraph, begin, end)
    if locations or len(result) != 58813:
        raise ValueError("unaccounted ruby fragments")
    return result
