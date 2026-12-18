"""Matched-step supervised and replay comparisons with a frozen 300k teacher."""
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import experiment as base
from continuation_rank import load_model, panel_features
from expanded_train import PRIOR
from protected_context import SOURCE_PANELS, source_panel
from retention_data import panels, require, sha
from retention_eval import evaluate, failures
from retention_fit import distill
from teacher_data import prepare, replay_batch

ARMS = ("small", "expanded", "mixed", "distilled")
STEPS = 200
SIZE = 100


def batches(n, seed):
    require(n in (400, 10000), "unexpected supervised size")
    rng = np.random.default_rng(seed)
    for _ in range(STEPS * SIZE // n):
        pairs = rng.permutation(n // 2).reshape(-1, SIZE // 2)
        for batch in pairs:
            yield torch.from_numpy((2*batch[:, None] + np.arange(2)).flatten())


def adapt(h, initial, training, replay, seed, arm):
    require(arm in ARMS, "invalid condition")
    h.seed_everything(seed)
    model = copy.deepcopy(initial).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    feed, labels = training
    other, hard, soft = replay
    start = time.monotonic()
    for step, idx in enumerate(batches(len(labels), seed)):
        if time.monotonic() - start > 300:
            raise TimeoutError("teacher fit exceeded 300 seconds")
        optimizer.zero_grad(set_to_none=True)
        batch = [x[idx] for x in feed]
        extra = arm in ("mixed", "distilled")
        if extra:
            offset = slice(step*SIZE, (step+1)*SIZE)
            batch = [torch.cat((x, y[offset])) for x, y in zip(batch, other, strict=True)]
        logits = model(*batch)
        loss = h.loss_fn(logits[:SIZE], labels[idx], batch[-1][:SIZE], "C2")
        if extra:
            mask = batch[-1][SIZE:]
            retain = (distill(logits[SIZE:], soft[offset], mask) if arm == "distilled"
                      else h.loss_fn(logits[SIZE:], hard[offset], mask, "C2"))
            loss = (loss + retain) / 2
        require(torch.isfinite(loss), "nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return model.eval().cpu()


def replay_targets(arrays, eligible, seed, prior):
    fit = prior["fits"][str(seed)]
    path = PRIOR / f"models/{seed}.pt"
    require(sha(path) == fit["model_sha"], "prior teacher changed")
    language, mapping = load_model(path, seed, "cuda")
    feed, labels = replay_batch(arrays, eligible, seed)
    soft = panel_features(language, mapping, feed) @ torch.tensor(fit["weights"]["300000"])
    require(torch.isfinite(soft).all() and feed[-1].gather(1, labels[:, None]).all(), "invalid replay")
    return [x.cuda() for x in feed], labels.cuda(), soft.cuda()


def run(directory):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    groups, native, (feed, labels), arrays, eligible, audit = prepare(directory)
    print(audit, flush=True)
    h = base.harness()
    initial = h.build_model("C2")
    initial.load_state_dict(torch.load(base.CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
    models = {"reference": initial.eval()}
    small, meta = base.tensors(groups["train"], native)
    control = [x.cuda() for x in small], torch.from_numpy(meta["correct_mask"].argmax(axis=1)).cuda()
    expanded = [x.cuda() for x in feed], labels.cuda()
    prior_hash = json.loads(Path("reports/issue-33-boundary-lm-v1.json").read_bytes())["fits_sha256"]
    require(sha(PRIOR/"fits.json") == prior_hash, "unbound teacher")
    prior = json.loads((PRIOR/"fits.json").read_bytes())
    output = directory/"teacher"
    output.mkdir(exist_ok=False)
    hashes = {}
    for seed in base.SEEDS:
        replay = replay_targets(arrays, eligible, seed, prior)
        for arm in ARMS:
            name = f"{arm}-{seed}"
            data = control if arm == "small" else expanded
            models[name] = adapt(h, initial, data, replay, seed, arm)
            path = output/(name+".pt")
            torch.save(models[name].state_dict(), path)
            hashes[name] = sha(path)
            print(name, "complete", flush=True)
    results = {}
    trained = {r for r, _, _ in groups["train"]}

    def measure(name, inputs, meta, words):
        results[name] = evaluate(models, inputs, meta, words, trained, name in ("familiar", "untrained"))
        print(name, "complete", flush=True)

    for panel in panels(groups, native):
        measure(*panel)
    for name in SOURCE_PANELS:
        measure(name, *source_panel(name))
    reasons = {}
    for name in results["growth"]["scores"]:
        if name == "reference":
            continue
        reasons[name] = failures(results, name)
        for label in SOURCE_PANELS:
            panel = results[label]["scores"]
            for field, sign in (("correct", 1), ("harm", -1)):
                if sign * (panel[name][field] - panel["reference"][field]) < 0:
                    reasons[name].append(label + "_" + field)
    report = dict(audit=audit, steps=STEPS, batch=SIZE, prior_fits_sha256=prior_hash,
                  checkpoints=hashes, panels=results, failures=reasons, research_only=True)
    with (output/"results.json").open("xb") as stream:
        stream.write((json.dumps(report, indent=2, sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
