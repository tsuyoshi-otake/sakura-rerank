"""Fixed historical comparisons. No final Test or parameter tuning."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
from continuation_rank import load_model, panel_features, SEEDS
from protected_context import SOURCE_PANELS, source_panel
from retention_data import checked_groups, panels, require, sha
from retention_eval import compare
from retention_fit import infer

PRIMARY = ("growth", "kwdlc40", "kwdlc33")


def diagnose(meta, scores):
    observation = base.observe(meta, scores, "gated")
    available = (meta["candidate_mask"] & meta["correct_mask"]).any(1)
    baseline, correct = observation["baseline"], observation["correct"]
    absent = ~available
    selectable = available & ~baseline
    return dict(rows=len(scores), converter=int(baseline.sum()), oracle6=int(available.sum()),
                missing=int(absent.sum()), opportunities=int(selectable.sum()),
                unresolved=int((selectable & ~correct).sum()))


def summarize(meta, reference, x, weights, paired):
    weights = torch.tensor(weights, dtype=x.dtype)
    scores = (x[:, :, :len(weights)] @ weights).numpy()
    scores = np.where(meta["candidate_mask"], scores, -10000.)
    result = compare(meta, reference, scores, paired)
    ungated = base.metrics(meta, scores, "ungated", paired)
    result.update(ungated=ungated["correct"], ungated_harm=ungated["harm"])
    return result


def report_panel(label, feed, meta, models, reference, fits):
    paired = label in ("familiar", "untrained")
    ref = infer(reference, feed).numpy()
    reference_counts = compare(meta, ref, ref, paired)
    outcomes = dict(reference=reference_counts, bottleneck=diagnose(meta, ref), seeds={})
    for seed, (model, mapping) in models.items():
        weights = fits[seed]["weights"]
        x = panel_features(model, mapping, feed)
        counts = {k: summarize(meta, ref, x, v, paired) for k, v in weights.items()}
        for mode in (("empty", "swapped") if paired else ("empty",)):
            control = panel_features(model, mapping, base.contexts(feed, mode))
            counts[mode] = summarize(meta, ref, control, weights["300000"], paired)
        outcomes["seeds"][seed] = counts
    return outcomes


def decide(results, seed):
    reasons = []
    gain = 0
    for name in PRIMARY:
        panel = results[name]
        baseline, challenger = panel["reference"], panel["seeds"][seed]["300000"]
        change = challenger["correct"] - baseline["correct"]
        gain += change
        if change < 0:
            reasons.append(name + "_accuracy")
        if challenger["harm"] > baseline["harm"]:
            reasons.append(name + "_harm")
    if gain <= 0:
        reasons.append("no_net_gain")
    return dict(gain=gain, failures=reasons)


def run(directory):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    log = json.loads((directory / "fits.json").read_bytes())
    fits = log.pop("fits")
    require(set(fits) == set(map(str, SEEDS)), "missing fit")
    require(log["scale"] == json.loads(Path("reports/issue-33-boundary-inputs-v1.json").read_bytes()),
            "different ranking population")
    models = {}
    for seed, fit in fits.items():
        path = directory / f"models/{seed}.pt"
        require(sha(path) == fit["model_sha"], "language model changed")
        models[seed] = load_model(path, int(seed), "cuda")
    groups = checked_groups()
    native = base.snapshots(groups["prior"])
    h = base.harness()
    reference = h.build_model("C2")
    reference.load_state_dict(torch.load(base.CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
    reference.eval()
    results = {}
    for label, feed, meta, _ in panels(groups, native):
        results[label] = report_panel(label, feed, meta, models, reference, fits)
    for label in SOURCE_PANELS:
        feed, meta, _ = source_panel(label)
        results[label] = report_panel(label, feed, meta, models, reference, fits)
    expected = json.loads(Path("reports/issue-33-protected-context-v1.json").read_bytes())["panels"]
    for name, panel in results.items():
        require(panel["reference"] == expected[name]["scores"]["reference"], "reference replay differs")
    decision = {seed: decide(results, seed) for seed in models}
    return dict(research_only=True, gold=False, language=log["language"], panels=results,
                fits_sha256=sha(directory / "fits.json"), decision=decision,
                advance=all(not d["failures"] for d in decision.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    output = args.directory / "measured.json"
    if output.exists():
        raise FileExistsError(output)
    results = run(args.directory)
    with output.open("xb") as stream:
        stream.write((json.dumps(results, indent=2, sort_keys=True)+"\n").encode())
    print(results["decision"])
