"""Exposure checks and frozen research-only inputs for #33 retention."""
import json
from pathlib import Path

import numpy as np
import torch

from teacher_pairs import cohorts, history, key, parse
from experiment import INPUT_NAMES, canonical_json_hash, character_ids, sha, tensors

HERE = Path(__file__).resolve().parent
GROWTH = Path("data/generated/issue-33-data-growth-v2")
COSTS = Path("data/generated/issue-21-retrain/costs.npz")
AUDIT = HERE / "audit.json"
TRAIN_AUDIT = HERE.parent / "issue-33-context-teacher/audit.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_pairs(familiar, untrained, previous, train, dev):
    familiar_senses = {(r, target) for r, _, target in familiar}
    require(familiar_senses == {(r, target) for r, _, target in train}, "senses changed")
    require(not {r for r, _, _ in train}.intersection(r for r, _, _ in untrained), "overlap in readings")
    fresh = familiar + untrained
    require(not any(target in context for _, context, target in fresh), "answer in prompt")
    rows = previous + train + dev + fresh
    require(len({key(r) for r in rows}) == len(rows), "repeated context and reading")


def populations():
    previous, train, dev = cohorts()
    old = json.loads(TRAIN_AUDIT.read_bytes())
    require(old["train_sha"] == canonical_json_hash(train) and old["dev_sha"] == canonical_json_hash(dev),
            "previous split changed")
    familiar, untrained = [parse((HERE / name).read_text(encoding="utf8").splitlines(), 5)
                           for name in ("familiar.txt", "untrained.txt")]
    require(len(familiar) == 200 and len(untrained) == 180, "incomplete fresh development")
    check_pairs(familiar, untrained, previous, train, dev)
    return dict(train=train, prior=previous, old_dev=dev, familiar=familiar, untrained=untrained)


def manifest(groups, hashes=None):
    hashes = history() if hashes is None else hashes
    require(len(hashes) == 396794, "unexpected historical population")
    result = dict(historical_keys=len(hashes), groups={})
    for name, rows in groups.items():
        hits = sum(key(row) in hashes for row in rows)
        require(hits == 0, f"{name} overlaps with prior input history")
        result["groups"][name] = dict(rows=len(rows), sha256=canonical_json_hash(rows), hits=hits)
    return result


def checked_groups():
    groups = populations()
    recorded = json.loads(AUDIT.read_bytes())
    require(recorded["historical_keys"] == 396794, "invalid inventory")
    for name, rows in groups.items():
        require(recorded["groups"][name] == dict(rows=len(rows), sha256=canonical_json_hash(rows), hits=0),
                "unaudited input")
    return groups


def reading_filter(ids, readings):
    # Match the entire padded encoding. A collision removes extra replay rows.
    excluded = {tuple(character_ids(word, 32)[0]) for word in readings}
    return np.array([tuple(row) not in excluded for row in ids])


def ordinary(h, readings):
    h.verify_inputs()
    h.require_hash(COSTS, "1d802a932a75cf7284f0b7b1a2b2ca7248aece0bd6ecdbbb032cb5485c457bdf")
    arrays = h.load_split("train")
    with np.load(COSTS, allow_pickle=False) as z:
        arrays["features"] = h.recipe_features(arrays, z["train"], "C2")
    labels = arrays["gold"]
    require(len(labels) == 12516, "train rows")
    keep = reading_filter(arrays["reading_ids"], readings) & (labels >= 0)
    require(keep.sum() >= 4800 and arrays["candidate_mask"][keep, labels[keep]].all(), "invalid replay")
    return [torch.from_numpy(arrays[name][keep]) for name in INPUT_NAMES], torch.from_numpy(labels[keep]).long()


def growth():
    files = {
        "cache/evaluation.npz": "812bcfa93fb363ded0805776e14c5158ff7d4a39ba00043cc8fee4806e1b8b5c",
        "cache/evaluation-metadata.jsonl": "962e4a844d5a46c24401cadf8b279e00d4bf058eac7604330c27e77e7a3399a1",
        "isolation/selected.jsonl": "fc66cef7c60c44f6efa8862ab9519be6fd17ff34424e26a7f63496659ae3b069",
    }
    for path, expected in files.items():
        require(sha(GROWTH / path) == expected, "growth artifact changed")
    with (GROWTH / "isolation/selected.jsonl").open("rb") as stream:
        readings = {r["stable_id"]: r["reading"] for r in map(json.loads, stream)
                    if r["population"] == "evaluation"}
    metadata = [json.loads(line) for line in (GROWTH / "cache/evaluation-metadata.jsonl").read_bytes().splitlines()]
    require(len(metadata) == len(readings) == 4000 and set(readings) == {r["stable_id"] for r in metadata},
            "growth evaluation alignment")
    words = [readings[r["stable_id"]] for r in metadata]
    with np.load(GROWTH / "cache/evaluation.npz", allow_pickle=False) as z:
        feed = [torch.from_numpy(z[name]) for name in INPUT_NAMES]
        require(np.array_equal(z["reading_ids"], [character_ids(r, 32)[0] for r in words]), "wrong reading")
        meta = {name: z[name] for name in ("correct_mask", "baseline_equivalent", "candidate_mask")}
    return feed, meta, words


def panels(groups, native):
    for label in ("familiar", "untrained", "prior"):
        rows = groups[label][:1000]
        feed, meta = tensors(rows, native, require_target=label != "prior")
        yield label, feed, meta, [r for r, _, _ in rows]
    yield "growth", *growth()


if __name__ == "__main__":
    print(json.dumps(manifest(populations()), indent=2, sort_keys=True))
