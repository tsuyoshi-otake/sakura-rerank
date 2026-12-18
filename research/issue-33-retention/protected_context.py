"""Exploratory follow-up. A new suggestion may never undo a reference override."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
from retention_data import INPUT_NAMES, checked_groups, panels, require, sha
from retention_eval import compare, route
from retention_fit import infer

SOURCE_PANELS = {
    "kwdlc40": ("issue-40-context-contrast-v1", "cache/evaluation.npz", "",
                "a898b46d183f01ba187dce5eedabce022e25e1788fc20ccb80c419d8a1cbd785",
                "485a8ad5f56dc8b96ef94caa6e1e3d39b19b5c5638d4067bedea52c6cfb1a6a4", 991),
    "kwdlc33": ("issue-33-annotation-experiment-v1", "evaluation-cache/arrays.npz", ".gz",
                "073d7e7a0bf4881e6ca7bc0b5c904adaa096457a0130d26c23576db28b07596d",
                "1fbf03097125cb61128b9dc38e1f13980d94a4ba27a711f4fd614006b1690e9a", 985),
}


def source_panel(name):
    folder, cache, extension, array_hash, row_hash, size = SOURCE_PANELS[name]
    root = Path("data/generated") / folder
    targets = root / ("forward-targets.jsonl" + extension)
    require(sha(root / cache) == array_hash and sha(targets) == row_hash, "unbound KWDLC panel")
    with (gzip.open if extension else open)(targets, "rb") as stream:
        rows = [json.loads(line) for line in stream]
    main = [i for i, row in enumerate(rows) if "main" in row["roles"]]
    require(len(main) == size and len({rows[i]["stable_id"] for i in main}) == size, "main panel")
    words = [rows[i]["reading"] for i in main]
    with np.load(root / cache, allow_pickle=False) as arrays:
        for field, width, source in (("reading_ids", 32, "reading"), ("context_ids", 64, "left_context")):
            expected = [base.character_ids(rows[i][source], width)[0] for i in main]
            require(np.array_equal(arrays[field][main], expected), "row alignment")
        feed = [torch.from_numpy(arrays[k][main]) for k in INPUT_NAMES]
        meta = {k: arrays[k][main] for k in ("correct_mask", "baseline_equivalent", "candidate_mask")}
    return feed, meta, words


def target_slots(train, native, words, feed):
    """Only use known pairs in the same ordered encoded candidate list."""
    pairs = {}
    for reading, _, surface in train:
        pairs.setdefault(reading, set()).add(surface)
    arrays = dict(zip(INPUT_NAMES, feed, strict=True))
    allowed = np.zeros((len(words), 6), dtype=bool)
    for i, word in enumerate(words):
        if word not in pairs:
            continue
        expected, surfaces = native[word]
        if any(not np.array_equal(arrays[field][i].numpy(), expected[field][0])
               for field in ("candidate_mask", "candidate_ids", "candidate_lengths")):
            continue
        allowed[i, :len(surfaces)] = [s in pairs[word] for s in surfaces]
    return allowed


def protect(ref, student, empty, mask, allowed):
    """Use no label information when routing."""
    require(ref.shape == student.shape == empty.shape == mask.shape == allowed.shape
            and mask.dtype == allowed.dtype == np.bool_, "invalid protection input")
    require(all(np.isfinite(x).all() for x in (ref, student, empty)), "nonfinite score")
    idx = np.arange(len(student))
    proposed = np.where(mask, student, -np.inf).argmax(axis=1)
    margin = (student[idx, proposed] - student[:, 0]).astype(np.float64)
    neutral = (empty[idx, proposed] - empty[:, 0]).astype(np.float64)
    original = (np.where(mask, ref, -np.inf).max(axis=1) - ref[:, 0]).astype(np.float64)
    apply = (mask[:, 0] & allowed[:, 0] & allowed[idx, proposed] & (original <= 1.7)
             & (margin > 1.7) & (margin - neutral > 1.7))
    return route(ref, student, apply)


def assess(models, data, native, label, feed, meta, words):
    paired = label in ("familiar", "untrained")
    slots = target_slots(data["train"], native, words, feed)
    empty = base.contexts(feed, "empty")
    ref = infer(models["reference"], feed).numpy()
    values = {"reference": compare(meta, ref, ref, paired)}
    trained = {r for r, _, _ in data["train"]}
    result = dict(in_scope=sum(r in trained for r in words), eligible=int(slots[:, 0].sum()), scores=values)
    if paired:
        swapped = base.contexts(feed, "swapped")
        swapped_ref = infer(models["reference"], swapped).numpy()
    for name, model in models.items():
        if name == "reference":
            continue
        student, neutral = infer(model, feed).numpy(), infer(model, empty).numpy()
        selected = protect(ref, student, neutral, meta["candidate_mask"], slots)
        values[name] = compare(meta, ref, selected, paired)
        if paired:
            swapped_scores = protect(swapped_ref, infer(model, swapped).numpy(), neutral,
                                     meta["candidate_mask"], slots)
            values[name]["swapped_both"] = base.metrics(meta, swapped_scores, "gated", True)["both"]
    return result


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = checked_groups()
    native = base.snapshots(data["prior"])
    h = base.harness()
    initial = h.build_model("C2")
    initial.load_state_dict(torch.load(base.CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
    initial.eval()
    training = base.tensors(data["train"], native)
    models = {"reference": initial}
    for seed in base.SEEDS:
        models[str(seed)] = base.fit(h, initial, training, "normal", seed)
    results = {}
    for label, feed, meta, words in panels(data, native):
        results[label] = assess(models, data, native, label, feed, meta, words)
    for label in SOURCE_PANELS:
        results[label] = assess(models, data, native, label, *source_panel(label))
    return dict(exploratory=True, gold=False, panels=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    if path.exists():
        raise FileExistsError(path)
    report = run()
    with path.open("xb") as stream:
        stream.write((json.dumps(report, indent=2, sort_keys=True)+"\n").encode())
