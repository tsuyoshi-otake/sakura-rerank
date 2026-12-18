"""Replay the checked public CPU entry against the frozen local 100M exports."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import experiment as base
from fast_inference import Predictor
from protected_context import SOURCE_PANELS, source_panel
from retention_data import checked_groups, panels, require, sha
from safety_probe import predict, summary
from sakura_rerank.continuation_cpu import ContinuationCPU

REPORT = Path("reports/issue-33-expanded-protection-v1.json")


def check(seed, directory, reference, datasets):
    path = directory / f"{seed}.onnx"
    ranker = ContinuationCPU(path, REPORT, seed)
    require(ranker.status == "ready", "CPU load failed")
    raw = Predictor(path)
    cutoff = reference["rules"][seed]["cutoff"]
    verified = {}
    for name, feed, meta, _ in datasets:
        rows = [[x[i:i+1] for x in feed] for i in range(len(feed[0]))]
        requests = [dict(zip(base.INPUT_NAMES, [x.numpy() for x in row], strict=True)) for row in rows]
        logits = np.concatenate([raw.scores(row) for row in rows])
        expected = predict(logits, meta["candidate_mask"], cutoff)
        counts = summary(meta, logits, cutoff, name in ("untrained", "familiar"))
        require(counts == reference["panels"][name][seed]["cpu"], "reference changed")
        for request, slot in zip(requests, expected, strict=True):
            decision = ranker.select(request, eligible=True)
            require(decision.reason in ("kept", "override", "singleton") and decision.slot == slot,
                    "unexpected fallback or ranking")
        verified[name] = len(rows)
        if name == "growth":
            elapsed = []
            require(len(rows) == 4000, "speed panel")
            for i in range(-100, 10000):
                k = i % len(rows)
                start = time.perf_counter_ns()
                decision = ranker.select(requests[k], eligible=True)
                duration = time.perf_counter_ns() - start
                require(decision.slot == expected[k] and decision.reason in ("kept", "override", "singleton"),
                        "unstable request")
                if i >= 0:
                    elapsed.append(duration/1e6)
            timing = {f"p{p}_ms": float(np.percentile(elapsed, p)) for p in (50, 95, 99)}
    return dict(verified=verified, differences=0, unexpected_fallbacks=0, requests=len(elapsed), **timing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = json.loads(REPORT.read_bytes())
    groups = checked_groups()
    datasets = list(panels(groups, base.snapshots(groups["prior"])))
    datasets.extend((name, *source_panel(name)) for name in SOURCE_PANELS)
    require(set(reference["panels"]) == {d[0] for d in datasets} and len(datasets) == 6, "missing panel")
    results = {}
    for seed in map(str, base.SEEDS):
        results[seed] = check(seed, args.directory, reference, datasets)
        print(seed, results[seed], flush=True)
    report = dict(research_only=True, reference_sha256=sha(REPORT), seeds=results)
    with args.output.open("xb") as stream:
        stream.write((json.dumps(report, indent=2, sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    main()
