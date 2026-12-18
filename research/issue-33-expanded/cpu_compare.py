"""Single-request FP32 comparison using identical GPU and ONNX input arrays."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from continuation_rank import load_model, panel_features, SEEDS
from expanded_train import PRIOR
from fast_inference import build, Predictor
from protected_context import SOURCE_PANELS, source_panel
from retention_data import checked_groups, panels, require, sha, ordinary
from safety_probe import threshold, predict, summary, MARGIN
import experiment as base

OLD = Path("reports/issue-33-boundary-protection-v1.json")
PRIMARY = ("growth", "kwdlc33", "kwdlc40")


def call(predictor, batch):
    logits = predictor.scores(batch)
    require(logits.shape == (1, 6) and np.isfinite(logits).all(), "invalid CPU result")
    return logits


def benchmark(predictor, batches, mask, cutoff, expected):
    require(len(batches) == 4000, "benchmark denominator")
    times, differences = [], 0
    deadline = time.monotonic()+180
    for i in range(-100, 10000):
        idx = i % len(batches)
        if i % 200 == 0 and time.monotonic() > deadline:
            raise TimeoutError("CPU measurement deadline")
        before = time.perf_counter_ns()
        logits = call(predictor, batches[idx])
        winner = predict(logits, mask[idx:idx+1], cutoff)
        elapsed = time.perf_counter_ns() - before
        if i >= 0:
            times.append(elapsed/1e6)
            differences += int(winner[0] != expected[idx])
    return dict(requests=len(times), rank_mismatches=differences,
                **{f"p{q}_ms": float(np.percentile(times, q)) for q in (50, 95, 99)})


def compare_one(label, feed, meta, predictors, models, rules, measured):
    batches = [[value[i:i+1] for value in feed] for i in range(len(feed[0]))]
    paired = label in ("familiar", "untrained")
    mask = meta["candidate_mask"]
    results, benches = {}, {}
    for seed, (model, mapping, weights) in models.items():
        gpu = (panel_features(model, mapping, feed) @ weights).numpy()
        original = measured["panels"][label]["seeds"][seed]["300000"]
        require(all(original[k] == v for k, v in summary(meta, gpu, MARGIN, paired).items()),
                "fixed margin control changed")
        cpu = np.concatenate([call(predictors[seed], batch) for batch in batches])
        cutoff = rules[seed]["cutoff"]
        expected = predict(gpu, mask, cutoff)
        actual = predict(cpu, mask, cutoff)
        results[seed] = dict(outcome=summary(meta, gpu, cutoff, paired),
                             cpu=summary(meta, cpu, cutoff, paired),
                             max_abs_score_error=float(np.abs(cpu-gpu).max()),
                             rank_mismatches=int((actual != expected).sum()))
        if label == "growth":
            benches[seed] = benchmark(predictors[seed], batches, mask, cutoff, expected)
    return results, benches


def screen(results, benches, previous):
    reasons = []
    for seed, bench in benches.items():
        if bench["p95_ms"] > 1.0:
            reasons.append([seed, "p95"])
        if bench["rank_mismatches"] or any(panel[seed]["rank_mismatches"] for panel in results.values()):
            reasons.append([seed, "parity"])
        gain = 0
        for name in PRIMARY:
            old = previous["panels"][name]["seeds"][seed]["300000"]
            current = results[name][seed]["outcome"]
            gain += current["correct"] - old["correct"]
            if current["correct"] < old["correct"] or current["harm"] > old["harm"]:
                reasons.append([seed, name])
        if gain <= 0:
            reasons.append([seed, "no_net_gain"])
    return reasons


def run(directory, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(exist_ok=False)
    measured = json.loads((directory / "measured.json").read_bytes())
    require(sha(directory/"fits.json") == measured["fits_sha256"], "unbound weights")
    fits = json.loads((directory/"fits.json").read_bytes())["fits"]
    previous = json.loads(OLD.read_bytes())
    is_prior = directory.resolve() == PRIOR.resolve()
    if is_prior:
        require(sha(directory/"measured.json") == sha("reports/issue-33-boundary-lm-v1.json"),
                "unrecognized prior comparison")
    train, labels = ordinary(base.harness(), set())
    predictors, models, rules, hashes = {}, {}, {}, {}
    for seed in map(str, SEEDS):
        path = directory / f"models/{seed}.pt"
        require(sha(path) == fits[seed]["model_sha"], "language model changed")
        model, mapping = load_model(path, int(seed), "cpu")
        weights = torch.tensor(fits[seed]["weights"]["300000"])
        dest = output / f"{seed}.onnx"
        build(model, mapping, weights, dest)
        predictors[seed] = Predictor(dest)
        hashes[seed] = sha(dest)
        model, mapping = model.cuda(), mapping.cuda()
        models[seed] = model, mapping, weights
        if is_prior:
            rules[seed] = previous["rules"][seed]
        else:
            scores = (panel_features(model, mapping, train) @ weights).numpy()
            rules[seed] = threshold(scores, train[-1].numpy(), labels.numpy())
    (output / "thresholds.json").write_bytes(json.dumps(rules, sort_keys=True).encode())
    groups = checked_groups()
    native = base.snapshots(groups["prior"])
    results, benches = {}, {}

    def measure(name, feed, meta, _words):
        results[name], benchmark_results = compare_one(name, feed, meta, predictors, models, rules, measured)
        benches.update(benchmark_results)
        if is_prior:
            for seed in rules:
                expected = previous["panels"][name]["seeds"][seed]["300000"]
                require(expected == results[name][seed]["outcome"], "previous protected output changed")
        print(name, "complete", flush=True)

    for panel in panels(groups, native):
        measure(*panel)
    for name in SOURCE_PANELS:
        measure(name, *source_panel(name))
    return dict(previous=is_prior, rules=rules, onnx=hashes, benchmarks=benches,
                research_only=True, panels=results, fits_sha256=measured["fits_sha256"],
                failures=None if is_prior else screen(results, benches, previous))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.directory, args.output)
    (args.output / "results.json").write_bytes((json.dumps(result, indent=2, sort_keys=True)+"\n").encode())
    print(result["benchmarks"])
