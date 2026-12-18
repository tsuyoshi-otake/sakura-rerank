"""Exploratory exact-list pair suggestions layered over the protected 300k CPU model."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import experiment as base
from cpu_compare import call, SEEDS
from fast_inference import Predictor
from protected_context import SOURCE_PANELS, source_panel, target_slots, protect
from retention_data import checked_groups, panels, require, sha
from retention_fit import infer
from safety_probe import MARGIN, predict


def combine(prior, votes):
    require(votes.shape == (3, len(prior)), "expected three votes")
    agreed = (votes == votes[0]).all(axis=0)
    return np.where((prior == 0) & agreed, votes[0], prior)


def votes_for(models, train, native, feed, words):
    allowed = target_slots(train, native, words, feed)
    eligible = np.flatnonzero(allowed[:, 0] & (allowed.sum(axis=1) == 2))
    votes = np.zeros((3, len(words)), dtype=np.int64)
    if len(eligible):
        selected = [x[eligible] for x in feed]
        mask = selected[-1].numpy()
        for i, student in enumerate(models):
            scores = infer(student, selected).numpy()
            neutral = infer(student, base.contexts(selected, "empty")).numpy()
            options = protect(np.zeros_like(scores), scores, neutral, mask, allowed[eligible])
            votes[i, eligible] = predict(options, mask, MARGIN)
    return votes, len(eligible)


def assess(meta, prior, votes, old):
    actual = combine(prior, votes)
    idx = np.arange(len(prior))
    correct = meta["correct_mask"]
    previous, current = correct[idx, prior], correct[idx, actual]
    baseline = correct[:, 0]
    require(old["correct"] == previous.sum() and old["harm"] == (baseline & ~previous).sum(),
            "incorrect reference")
    result = dict(n=len(idx), correct=int(current.sum()), harm=int((baseline & ~current).sum()),
                  gained=int((~previous & current).sum()), lost=int((previous & ~current).sum()),
                  changed=int((prior != actual).sum()))
    if "both" in old:
        result["both"] = int((current[::2] & current[1::2]).sum())
    return result


def run(directory):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    old = json.loads(Path("reports/issue-33-boundary-onnx-v1.json").read_bytes())
    teacher = json.loads(Path("reports/issue-33-expanded-teacher-v1.json").read_bytes())
    groups = checked_groups()
    native = base.snapshots(groups["prior"])
    h = base.harness()
    students, predictors = [], {}
    for seed in map(str, SEEDS):
        name = f"expanded-{seed}"
        path = directory/"teacher"/(name+".pt")
        require(sha(path) == teacher["checkpoints"][name], "student changed")
        student = h.build_model("C2")
        student.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        students.append(student.eval())
        path = directory/"prior-cpu"/(seed+".onnx")
        require(sha(path) == old["onnx"][seed], "ranker changed")
        predictors[seed] = Predictor(path)
    inputs = list(panels(groups, native))
    inputs.extend((name, *source_panel(name)) for name in SOURCE_PANELS)
    results, failures = {}, []
    for name, feed, meta, words in inputs:
        votes, eligible = votes_for(students, groups["train"], native, feed, words)
        report = dict(eligible=eligible, seeds={})
        for seed, predictor in predictors.items():
            scores = np.concatenate([call(predictor, [x[i:i+1] for x in feed]) for i in range(len(words))])
            prior = predict(scores, meta["candidate_mask"], old["rules"][seed]["cutoff"])
            ref = old["panels"][name][seed]["cpu"]
            out = assess(meta, prior, votes, ref)
            report["seeds"][seed] = out
            if (out["correct"] < ref["correct"] or out["harm"] > ref["harm"]
                    or (name == "familiar" and out["both"] <= ref["both"])):
                failures.append([name, seed])
        results[name] = report
    with (directory/"consensus.json").open("xb") as stream:
        result = dict(research_only=True, panels=results, failures=failures)
        stream.write((json.dumps(result, indent=2, sort_keys=True)+"\n").encode())
    print(failures)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
