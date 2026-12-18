"""Small fixed-budget diagnostic. No production, Gold or model-selection path."""
import argparse
from collections import Counter
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from teacher_pairs import HERE, PILOT, PREVIOUS, REFERENCE, RESEARCH, cohorts, canonical_json_hash

sys.path.insert(0, str(PILOT))
from pilot import authenticate, character_ids, encode_snapshot, sha
sys.path.pop(0)
from sakura_rerank.data.contracts import canonical_json_bytes
from sakura_rerank.growth_metrics import observe
from sakura_rerank.source_model_inputs import INPUT_NAMES

CHECKPOINT = Path("data/generated/issue-29-distill-gate/final/student-s20260814.pt")
H21 = Path("data/generated/issue-21-retrain/run.py")
SEEDS = (20260814, 20261103, 20261104)
STEPS = 120


def harness():
    if (sha(H21) != sha(RESEARCH / "issue-21-retrain/run.py")
            or sha(H21) != "d0e24a57ccf9d5a1aa5fc3c9de0b3ff4ef8124bd15c126fc47c9c3bfbf55216d"
            or sha(CHECKPOINT) != "cf20755918400ae4ab79bc800cd59ded888124a3c96b54197b6e3d7581aa132a"):
        raise ValueError("unexpected architecture or weights")
    spec = importlib.util.spec_from_file_location("pair_h21", H21)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.INPUT_NAMES) != tuple(INPUT_NAMES):
        raise ValueError("feed contract changed")
    return module


def snapshots(previous):
    sys.path.insert(0, str(RESEARCH / "issue-31-quality"))
    try:
        from run_reference_probe import validate_result
    finally:
        sys.path.pop(0)
    identity = authenticate()
    if sha(PREVIOUS / "rows.jsonl") != json.loads(REFERENCE.read_bytes())["rows_sha256"]:
        raise ValueError("prior population changed")
    result = {}
    for i, reading in enumerate(sorted({r for r, _, _ in previous})):
        request = dict(reading=reading, stable_id="pilot-" + canonical_json_hash(reading))
        directory = PREVIOUS / "native" / f"request-{i:04d}"
        record, = validate_result(directory, canonical_json_bytes(request) + b"\n", identity)
        feed, _ = encode_snapshot(record)
        options = record["candidate_snapshots"]["production_top6"]["candidates"]
        result[reading] = feed, [c["surface"] for c in options]
    return result


def tensors(rows, native, require_target=True):
    arrays = {name: [] for name in INPUT_NAMES}
    correct, same = [], []
    for reading, context, target in rows:
        feed, options = native[reading]
        if require_target and options.count(target) != 1:
            raise ValueError("expected one native target")
        for name in INPUT_NAMES:
            arrays[name].append(feed[name][0])
        arrays["context_ids"][-1], arrays["context_lengths"][-1] = character_ids(context, 64)
        correct.append([s == target for s in options] + [False] * (6-len(options)))
        same.append([s == options[0] for s in options] + [False] * (6-len(options)))
    inputs = [torch.from_numpy(np.asarray(arrays[name])) for name in INPUT_NAMES]
    return inputs, dict(candidate_mask=inputs[-1].numpy(), correct_mask=np.array(correct),
                        baseline_equivalent=np.array(same))


def contexts(inputs, mode):
    if mode == "normal":
        return inputs
    if mode == "empty":
        return [torch.zeros_like(x) for x in inputs[:2]] + inputs[2:]
    if mode == "swapped" and len(inputs[0]) % 2 == 0:
        order = torch.arange(len(inputs[0])) ^ 1
        return [x[order] for x in inputs[:2]] + inputs[2:]
    raise ValueError("invalid pair operation")


def fit(h, initial, data, mode, seed):
    h.seed_everything(seed)
    model = copy.deepcopy(initial).train()
    inputs, meta = data
    inputs = contexts(inputs, mode)
    labels = torch.from_numpy(meta["correct_mask"].argmax(axis=1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    for step in range(STEPS):
        if time.monotonic() - started > 180:
            raise TimeoutError("CPU fit exceeded 180 seconds")
        if step % 10 == 0:
            batches = rng.permutation(200).reshape(10, 20)
        index = torch.from_numpy((2*batches[step % 10, :, None] + np.arange(2)).flatten())
        batch = [x[index] for x in inputs]
        optimizer.zero_grad(set_to_none=True)
        loss = h.loss_fn(model(*batch), labels[index], batch[-1], "C2")
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


def metrics(meta, scores, mode, paired):
    if not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    obs = observe(meta, scores, mode)
    ok, base = obs["correct"], obs["baseline"]
    result = dict(n=len(ok), correct=int(ok.sum()), baseline=int(base.sum()),
                  rescue=int((ok & ~base).sum()), harm=int((base & ~ok).sum()),
                  changes=int(obs["changed"].sum()))
    if paired:
        result["both"] = int((ok[::2] & ok[1::2]).sum())
    return result


def breakdown(rows, trained, meta, scores):
    obs = observe(meta, scores, "gated")
    counts = {"trained": Counter(), "other": Counter()}
    harms = Counter()
    for i, (reading, _, _) in enumerate(rows):
        bucket = counts["trained" if reading in trained else "other"]
        base, correct = bool(obs["baseline"][i]), bool(obs["correct"][i])
        bucket.update(n=1, correct=int(correct), baseline=int(base),
                      harm=int(base and not correct), rescue=int(correct and not base))
        if base and not correct:
            harms[reading] += 1
    return dict(groups=counts, harm_by_reading=harms)


@torch.inference_mode()
def evaluate(model, data, paired, regression=None):
    inputs, meta = data
    results = {}
    for mode in (("normal", "empty", "swapped") if paired else ("normal",)):
        feed = contexts(inputs, mode)
        scores = torch.cat([model(*(x[i:i+64] for x in feed))
                            for i in range(0, len(feed[0]), 64)]).numpy()
        results[mode] = {gate: metrics(meta, scores, gate, paired) for gate in ("gated", "ungated")}
        if regression is not None:
            results[mode]["exploratory"] = breakdown(*regression, meta, scores)
    return results


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous, train, dev = cohorts()
    history = json.loads((HERE / "audit.json").read_bytes())
    if (canonical_json_hash(train) != history["train_sha"] or canonical_json_hash(dev) != history["dev_sha"]
            or history["train_hits"] or history["dev_hits"]):
        raise ValueError("audited data required")
    h = harness()
    native = snapshots(previous)
    initial = h.build_model("C2")
    initial.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
    initial.eval()
    training = tensors(train, native)
    models = {"reference": initial}
    for seed in SEEDS:
        for mode in ("normal", "empty"):
            models[f"{mode}-{seed}"] = fit(h, initial, training, mode, seed)
    development = tensors(dev, native)
    pilot = previous[:1000]
    regression = tensors(pilot, native, require_target=False)
    groups = (pilot, {reading for reading, _, _ in train})
    results = {}
    for name, model in models.items():
        results[name] = dict(development=evaluate(model, development, True),
                             prior_pilot=evaluate(model, regression, False, groups)["normal"],
                             train_diagnostic=evaluate(model, training, True)["normal"])
    ref = results["reference"]["prior_pilot"]
    if (ref["gated"]["correct"], ref["ungated"]["correct"]) != (835, 810):
        raise ValueError("previous control count differs")
    return dict(research_only=True, gold=False, torch=torch.__version__, numpy=np.__version__,
                checkpoint=sha(CHECKPOINT), steps=STEPS, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    if destination.exists():
        raise FileExistsError(destination)
    result = run()
    with destination.open("xb") as stream:
        stream.write((json.dumps(result, indent=2, sort_keys=True)+"\n").encode())
