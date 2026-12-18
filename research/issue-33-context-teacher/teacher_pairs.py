"""Synthetic contrast pairs. No row is independent Gold, calibration or release evidence."""
import importlib.util
import json
from pathlib import Path
import sys

from sakura_rerank.data.contracts import canonical_json_hash

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PILOT = RESEARCH / "issue-33-teacher-pilot"
REFERENCE = RESEARCH.parent / "reports/issue-33-teacher-pilot-v1.json"
PREVIOUS = RESEARCH.parent / "data/generated/issue-33-teacher-pilot-v1"


def parse(lines, width):
    rows = []
    for line in lines:
        reading, target, *contexts = line.split()
        if len(contexts) != width or any(len(c) > 64 for c in contexts):
            raise ValueError("invalid context group")
        rows.append((reading, target, contexts))
    if not rows or len(rows) % 2:
        raise ValueError("unpaired contexts")
    seen = set()
    for a, b in zip(rows[::2], rows[1::2]):
        if a[0] in seen or a[0] != b[0] or a[1] == b[1]:
            raise ValueError("invalid contrast")
        seen.add(a[0])
    return [(r, contexts[i], target) for a, b in zip(rows[::2], rows[1::2])
            for i in range(width) for r, target, contexts in (a, b)]


def key(row):
    return canonical_json_hash([row[1], row[0]])


def cohorts():
    from pilot import population
    train, dev = [parse((HERE / name).read_text(encoding="utf8").splitlines(), width)
                  for name, width in (("train.txt", 10), ("development.txt", 3))]
    if len(train) != 400 or len(dev) != 120:
        raise ValueError("unexpected groups")
    for offset in (0, 1):
        if [(r, s) for r, _, s in train[offset::20]] != [(r, s) for r, _, s in dev[offset::6]]:
            raise ValueError("sense mismatch")
    if any(s in c for _, c, s in train + dev):
        raise ValueError("answer in context")
    previous = [(r["reading"], r["left_context"], r["proposed_surface"]) for r in population()]
    rows = previous + train + dev
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError("pilot reuse, duplicate or conflicting label")
    return previous, train, dev


def history():
    sys.path.insert(0, str(RESEARCH / "issue-33-knbc-screening"))
    try:
        spec = importlib.util.spec_from_file_location("teacher_knbc_inputs", Path(sys.path[0]) / "history.py")
        inventory = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inventory)
        inventory.authenticate("a0d740e3dd6d7f2091bd496d06d49826e31d46e3")
        hashes = {r["input_hash"] for r in inventory.historical_records() if r.get("input_hash")}
        hashes.update(inventory.historical_aliases())
        for row in inventory.read(inventory.ROOT / "source-slots.private.json")["rows"]:
            if row["input"]:
                hashes.add(row["input"]["input_hash"])
        return hashes
    finally:
        sys.path.pop(0)


def audit():
    previous, train, dev = cohorts()
    hashes = history()
    result = dict(historical_keys=len(hashes), pilot_hits=sum(key(r) in hashes for r in previous),
                  train_hits=sum(key(r) in hashes for r in train), dev_hits=sum(key(r) in hashes for r in dev),
                  train_sha=canonical_json_hash(train), dev_sha=canonical_json_hash(dev))
    if len(hashes) != 396794 or result["train_hits"] or result["dev_hits"]:
        raise ValueError("prior input collision")
    return result


if __name__ == "__main__":
    print(json.dumps(audit()))
