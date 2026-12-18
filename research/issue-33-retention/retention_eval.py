"""Evaluate every frozen arm, keeping the existing strict margin gate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
from retention_data import AUDIT, checked_groups, panels, require
from retention_fit import ARMS, fit_all, infer


def route(reference, adapted, in_scope):
    require(reference.shape == adapted.shape and in_scope.shape == (len(reference),)
            and in_scope.dtype == np.bool_, "invalid reading scope")
    return np.where(in_scope[:, None], adapted, reference)


def compare(meta, reference, scores, paired):
    result = base.metrics(meta, scores, "gated", paired)
    obs = base.observe(meta, scores, "gated")
    ref = base.observe(meta, reference, "gated")
    result["gained"] = int((obs["correct"] & ~ref["correct"]).sum())
    result["lost"] = int((~obs["correct"] & ref["correct"]).sum())
    result["rank_changes_vs_ref"] = int((obs["predicted"] != ref["predicted"]).sum())
    require(result["correct"] == result["baseline"] + result["rescue"] - result["harm"]
            == int(ref["correct"].sum()) + result["gained"] - result["lost"], "unreconciled counts")
    return result


def evaluate(models, feed, meta, words, trained, paired):
    scope = np.array([r in trained for r in words])
    result = {"in_scope": int(scope.sum()), "scores": {}}
    reference = infer(models["reference"], feed).numpy()
    for name, model in models.items():
        scores = reference if name == "reference" else infer(model, feed).numpy()
        summary = compare(meta, reference, scores, paired)
        if paired:
            summary["ungated_both"] = base.metrics(meta, scores, "ungated", True)["both"]
            for mode in ("swapped", "empty"):
                other = infer(model, base.contexts(feed, mode)).numpy()
                summary[mode + "_both"] = base.metrics(meta, other, "gated", True)["both"]
        result["scores"][name] = summary
        if name != "reference":
            limited = route(reference, scores, scope)
            result["scores"]["limited-" + name] = compare(meta, reference, limited, paired)
    return result


def failures(results, name):
    """Predeclared next-research screen, never a release or safety decision."""
    reasons = []
    for label in ("familiar", "untrained", "prior", "growth"):
        panel = results[label]["scores"]
        model, ref = panel[name], panel["reference"]
        if model["correct"] < ref["correct"]:
            reasons.append(label + "_lower")
        if label in ("prior", "growth") and model["harm"] > ref["harm"]:
            reasons.append(label + "_harm")
        if label == "familiar":
            full = panel[name.removeprefix("limited-")]
            if (model["both"] <= max(ref["both"], full["swapped_both"], full["empty_both"])
                    or model["correct"] <= ref["correct"]):
                reasons.append("missing_context_gain")
        if label == "untrained" and model["both"] < ref["both"]:
            reasons.append("untrained_pairs_lower")
    return reasons


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    groups = checked_groups()
    native = base.snapshots(groups["prior"])
    models = fit_all(groups, native)
    trained = {r for r, _, _ in groups["train"]}
    results = {}
    for label, feed, meta, words in panels(groups, native):
        results[label] = evaluate(models, feed, meta, words, trained, label in ("familiar", "untrained"))
    require(results["familiar"]["in_scope"] == 200 and results["untrained"]["in_scope"] == 0,
            "misclassified fresh panel")
    require(results["growth"]["scores"]["reference"]["correct"] == 3251, "growth control differs")
    require(results["prior"]["scores"]["reference"]["correct"] == 835, "pilot control differs")
    screen = {}
    for prefix in ("", "limited-"):
        for arm in ARMS:
            family = prefix + arm
            reasons = {str(seed): failures(results, f"{family}-{seed}") for seed in base.SEEDS}
            screen[family] = dict(failures=reasons, passes_all=not any(reasons.values()))
    return dict(research_only=True, independent_gold=False, audit=base.sha(AUDIT),
                checkpoint=base.sha(base.CHECKPOINT), torch=torch.__version__, numpy=np.__version__,
                steps=base.STEPS, screen=screen, panels=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    if path.exists():
        raise FileExistsError(path)
    report = run()
    with path.open("xb") as stream:
        stream.write((json.dumps(report, indent=2, sort_keys=True)+"\n").encode())
