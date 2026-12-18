"""Matched C2 runs with original train examples or frozen teacher scores."""
import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

import experiment as base
from retention_data import require, ordinary

ARMS = ("pairs", "mixed", "distilled")
REPLAY_COUNT = 40 * base.STEPS


def distill(student, teacher, mask):
    """Temperature-scaled KL over active candidates only, including singleton lists."""
    if student.shape != teacher.shape or student.shape != mask.shape or not mask.any(1).all():
        raise ValueError("invalid teacher batch")
    temperature = 2.0
    target = (teacher.detach() / temperature).masked_fill(~mask, -torch.inf)
    logits = (student / temperature).masked_fill(~mask, -torch.inf)
    logprob = F.log_softmax(logits, dim=1).masked_fill(~mask, 0.)
    return F.kl_div(logprob, F.softmax(target, dim=1), reduction="batchmean") * temperature**2


def replay_indices(count, seed):
    require(count >= REPLAY_COUNT, "insufficient ordinary rows")
    order = np.random.default_rng(seed).permutation(count)[:REPLAY_COUNT]
    return torch.from_numpy(order.reshape(base.STEPS, 40))


def adapt(h, initial, training, replay, teacher, seed, arm):
    if arm == "pairs":
        return base.fit(h, initial, training, "normal", seed)
    require(arm in ARMS, "unknown retention arm")
    h.seed_everything(seed)
    model = copy.deepcopy(initial).train()
    inputs, meta = training
    labels = torch.from_numpy(meta["correct_mask"].argmax(axis=1))
    ordinary_inputs, ordinary_labels = replay
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    for step, other in enumerate(replay_indices(len(ordinary_labels), seed)):
        if time.monotonic() - started > 240:
            raise TimeoutError("retention fit exceeded 240 seconds")
        if step % 10 == 0:
            batches = rng.permutation(200).reshape(10, 20)
        paired = torch.from_numpy((2*batches[step % 10, :, None] + np.arange(2)).flatten())
        batch = [torch.cat((a[paired], b[other])) for a, b in zip(inputs, ordinary_inputs, strict=True)]
        optimizer.zero_grad(set_to_none=True)
        first, second = model(*batch).chunk(2)
        contrast = h.loss_fn(first, labels[paired], batch[-1][:40], "C2")
        mask = batch[-1][40:]
        if arm == "mixed":
            retain = h.loss_fn(second, ordinary_labels[other], mask, "C2")
        else:
            retain = distill(second, teacher[other], mask)
        loss = (contrast + retain) / 2
        require(torch.isfinite(loss), "nonfinite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def infer(model, feed):
    require(not model.training, "dropout active at inference")
    predictions = torch.cat([model(*(x[i:i+64] for x in feed))
                             for i in range(0, len(feed[0]), 64)])
    require(torch.isfinite(predictions).all(), "nonfinite predictions")
    return predictions


def fit_all(groups, native):
    h = base.harness()
    initial = h.build_model("C2")
    initial.load_state_dict(torch.load(base.CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
    initial.eval()
    training = base.tensors(groups["train"], native)
    excluded = {r for name in ("train", "untrained") for r, _, _ in groups[name]}
    require(len(excluded) == 38, "replay exclusion scope")
    replay = ordinary(h, excluded)
    require(len(replay[1]) == 12313, "replay count changed")
    teacher = infer(initial, replay[0])
    models = {"reference": initial}
    for seed in base.SEEDS:
        for arm in ARMS:
            name = f"{arm}-{seed}"
            models[name] = adapt(h, initial, training, replay, teacher, seed, arm)
            print(name, "complete", flush=True)
    return models
