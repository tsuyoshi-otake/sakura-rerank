"""Reduce suppression only on proposals agreed by two frozen CPU models."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import experiment as base
from cpu_compare import call, PRIMARY, SEEDS
from fast_inference import Predictor
from protected_context import SOURCE_PANELS, source_panel
from retention_data import ordinary, panels, checked_groups, require, sha
from safety_probe import MARGIN


def proposal(scores, mask):
    best = int(np.where(mask, scores, -np.inf).argmax())
    return best, float(scores[best] - scores[0])


def select(first, confirm, request, active, cutoff):
    scores = call(first, request)[0]
    best, margin = proposal(scores, active)
    if not active[0] or margin <= MARGIN:
        return 0, False, None
    if margin > cutoff:
        return best, False, None
    alternative, strength = proposal(call(confirm, request)[0], active)
    return 0, True, (best, strength) if best == alternative else None


def final_position(prior, addition, bound):
    return addition[0] if addition is not None and addition[1] > bound else prior


def calibrate(first, confirm, feed, labels, cutoff):
    require(len(labels) == 12466, "invalid historical subset")
    risks = []
    for i in np.flatnonzero(labels.numpy() == 0):
        _, _, extra = select(first, confirm, [x[i:i+1] for x in feed], feed[-1][i].numpy(), cutoff)
        if extra is not None:
            risks.append(extra[1])
    return dict(exposed=len(risks), bound=max([MARGIN, *risks]))


def measure(pair, label, feed, meta, cutoff, bound, old):
    requests = [[x[i:i+1] for x in feed] for i in range(len(feed[0]))]
    mask = meta["candidate_mask"]
    positions, confirmed, prior = [], 0, []
    for i, request in enumerate(requests):
        original, checked, extra = select(*pair, request, mask[i], cutoff)
        prior.append(original)
        positions.append(final_position(original, extra, bound))
        confirmed += int(checked)
    idx = np.arange(len(positions))
    valid = meta["correct_mask"]
    baseline = valid[:, 0]
    previous = valid[idx, prior]
    ok = valid[idx, positions]
    require(old["correct"] == previous.sum() and old["harm"] == (baseline & ~previous).sum(),
            "prior CPU counts changed")
    result = dict(n=len(ok), confirmed=confirmed, additional=int((np.array(prior) != positions).sum()),
                  correct=int(ok.sum()), harm=int((baseline & ~ok).sum()), rescue=int((~baseline & ok).sum()),
                  gained=int((~previous & ok).sum()), lost=int((previous & ~ok).sum()))
    if label in ("familiar", "untrained"):
        result["both"] = int((ok[::2] & ok[1::2]).sum())
    if label == "growth":
        require(len(requests) == 4000, "benchmark count")
        times = []
        for i in range(-100, 10000):
            k = i % len(requests)
            start = time.perf_counter_ns()
            original, _, extra = select(*pair, requests[k], mask[k], cutoff)
            actual = final_position(original, extra, bound)
            elapsed = time.perf_counter_ns()-start
            require(actual == positions[k], "unstable CPU result")
            if i >= 0:
                times.append(elapsed/1e6)
        result["benchmark"] = dict(requests=len(times),
                                   **{f"p{q}_ms": float(np.percentile(times, q)) for q in (50, 95, 99)})
    return result


def run(directory):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old, new = [json.loads(Path(f"reports/issue-33-{name}-v1.json").read_bytes())
                for name in ("boundary-onnx", "expanded-protection")]
    groups = checked_groups()
    all_data = list(panels(groups, base.snapshots(groups["prior"])))
    all_data.extend((name, *source_panel(name)) for name in SOURCE_PANELS)
    feed, labels = ordinary(base.harness(), set())
    report = dict(research_only=True, seeds={})
    for seed in map(str, SEEDS):
        files = [directory/name/f"{seed}.onnx" for name in ("prior-cpu", "new-cpu")]
        require(all(sha(path) == data["onnx"][seed] for path, data in zip(files, (old, new))),
                "ONNX digest changed")
        pair = [Predictor(path) for path in files]
        cutoff = old["rules"][seed]["cutoff"]
        rule = calibrate(*pair, feed, labels, cutoff)
        result, reasons, gain = {}, [], 0
        for name, batch, meta, _ in all_data:
            prior = old["panels"][name][seed]["cpu"]
            out = measure(pair, name, batch, meta, cutoff, rule["bound"], prior)
            result[name] = out
            if out["correct"] < prior["correct"] or out["harm"] > prior["harm"]:
                reasons.append(name)
            if name in PRIMARY:
                gain += out["correct"]-prior["correct"]
        if result["growth"]["benchmark"]["p95_ms"] > 1.0:
            reasons.append("p95")
        if gain <= 0:
            reasons.append("no_net_gain")
        report["seeds"][seed] = dict(rule=rule, panels=result, gain=gain, failures=reasons)
        print(seed, rule, gain, reasons, flush=True)
    with (directory/"selective.json").open("xb") as stream:
        stream.write((json.dumps(report, indent=2, sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
