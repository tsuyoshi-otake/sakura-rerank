"""Exploratory protection using original training rows. Never a release calibration."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import experiment as base
from boundary_eval import decide
from continuation_rank import load_model, panel_features, features, SEEDS
from protected_context import SOURCE_PANELS, source_panel
from retention_data import checked_groups, panels, ordinary, require, sha

MARGIN = 1.7


def threshold(scores, mask, labels):
    """Strict > rejects ties. Keep at most one harmful override per thousand."""
    require(np.isfinite(scores).all() and mask[:, 0].all(), "invalid threshold input")
    correct = labels == 0
    require(correct.any(), "empty safety population")
    margins = np.where(mask, scores, -np.inf).max(axis=1) - scores[:, 0]
    ranked = np.sort(margins[correct])[::-1]
    limit = len(ranked) // 1000
    cutoff = max(MARGIN, float(ranked[limit]))
    return dict(reference_correct=len(ranked), limit=limit, cutoff=cutoff,
                observed=int((ranked > cutoff).sum()))


def predict(scores, mask, cutoff):
    require(np.isfinite(scores).all() and np.isfinite(cutoff) and cutoff >= MARGIN, "invalid policy")
    idx = np.arange(len(scores))
    best = np.where(mask, scores, -np.inf).argmax(axis=1)
    return np.where(mask[:, 0] & (scores[idx, best] - scores[:, 0] > cutoff), best, 0)


def summary(meta, scores, cutoff, paired):
    pos = predict(scores, meta["candidate_mask"], cutoff)
    idx = np.arange(len(pos))
    ok = meta["correct_mask"][idx, pos]
    baseline = meta["correct_mask"][:, 0]
    result = dict(n=len(pos), correct=int(ok.sum()), harm=int((baseline & ~ok).sum()),
                  rescue=int((ok & ~baseline).sum()), baseline=int(baseline.sum()))
    if paired:
        result["both"] = int((ok[::2] & ok[1::2]).sum())
    return result


@torch.inference_mode()
def cpu_benchmark(model, mapping, weights, feed, expected, cutoff):
    """One preencoded request at a time. Excludes native search and IPC."""
    model = model.cpu()
    mapping = mapping.cpu()
    mask = feed[-1].numpy()
    require(len(mask) == 4000, "benchmark population")
    requests = [[a[i:i+1] for a in feed] for i in range(len(mask))]
    times = []
    started = time.monotonic()
    outputs = []
    for i in range(-100, 10000):
        index = i % len(requests)
        if i % 200 == 0 and time.monotonic()-started > 180:
            raise TimeoutError("CPU benchmark exceeded 180 seconds")
        before = time.perf_counter_ns()
        scores = (features(model, mapping, requests[index]) @ weights).numpy()
        selected = predict(scores, mask[index:index+1], cutoff)
        elapsed = time.perf_counter_ns() - before
        if i >= 0:
            times.append(elapsed / 1e6)
            outputs.append(int(selected[0]))
    paired = np.asarray(outputs) == np.resize(predict(expected, mask, cutoff), len(times))
    return dict(requests=len(times), rank_mismatches=int((~paired).sum()),
                p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                p99_ms=float(np.percentile(times, 99)))


def run(directory):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old = json.loads((directory / "measured.json").read_bytes())
    require(sha(directory / "fits.json") == old["fits_sha256"], "unbound fits")
    fits = json.loads((directory / "fits.json").read_bytes())["fits"]
    train, labels = ordinary(base.harness(), set())
    models, rules = {}, {}
    for seed in map(str, SEEDS):
        path = directory / f"models/{seed}.pt"
        require(sha(path) == fits[seed]["model_sha"], "model changed")
        model, mapping = load_model(path, int(seed), "cuda")
        weights = torch.tensor(fits[seed]["weights"]["300000"])
        scores = (panel_features(model, mapping, train) @ weights).numpy()
        rules[seed] = threshold(scores, train[-1].numpy(), labels.numpy())
        models[seed] = model, mapping, weights
    # Freeze all thresholds on legacy training data before any policy comparisons.
    with (directory / "thresholds.json").open("xb") as stream:
        stream.write(json.dumps(rules, sort_keys=True).encode())
    groups = checked_groups()
    native = base.snapshots(groups["prior"])
    results, benches = {}, {}

    def measure(name, feed, meta, words):
        paired = name in ("familiar", "untrained")
        original = old["panels"][name]
        item = dict(reference=original["reference"], seeds={})
        for seed, (model, mapping, weights) in models.items():
            scores = (panel_features(model, mapping, feed) @ weights).numpy()
            check = summary(meta, scores, MARGIN, paired)
            require(all(original["seeds"][seed]["300000"][k] == v for k, v in check.items()),
                    "fixed policy replay mismatch")
            item["seeds"][seed] = {"300000": summary(meta, scores, rules[seed]["cutoff"], paired)}
            if name == "growth":
                benches[seed] = cpu_benchmark(model, mapping, weights, feed, scores, rules[seed]["cutoff"])
        results[name] = item

    for name in SOURCE_PANELS:
        measure(name, *source_panel(name))
    for panel in panels(groups, native):
        measure(*panel)
    return dict(research_only=True, independent_calibration=False, rules=rules, panels=results,
                cpu=benches, decision={s: decide(results, s) for s in rules})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    output = args.directory / "policy.json"
    if output.exists():
        raise FileExistsError(output)
    result = run(args.directory)
    with output.open("xb") as stream:
        stream.write((json.dumps(result, indent=2, sort_keys=True)+"\n").encode())
    print(result["decision"])
