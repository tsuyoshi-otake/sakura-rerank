"""An independent causal character scorer. No ranker checkpoint or future text."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from literal_corpus import load_fragments, MANIFEST_SHA256
from sakura_rerank.research_tiny import character_ids, VOCAB_SIZE

SEEDS = (20260814, 20261103, 20261104)
BATCH = 192
EPOCHS = 2
PAD, UNKNOWN, START = 0, 1, 2


def vocabulary(texts):
    counts = Counter()
    for text in texts:
        counts.update(character_ids(text, len(text))[0])
    mapping = torch.full((VOCAB_SIZE,), UNKNOWN, dtype=torch.long)
    mapping[0] = PAD
    common = [token for token, count in sorted(counts.items()) if count >= 5]
    mapping[common] = torch.arange(3, len(common) + 3)
    return mapping


class Continuation(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 96, padding_idx=PAD)
        self.encoder = nn.GRU(96, 192, batch_first=True)
        self.prediction = nn.Linear(192, size)

    def forward(self, tokens, state=None):
        return self.encoder(self.embedding(tokens), state)


def pack(texts, mapping):
    ordered = sorted(texts, key=len)
    width = len(ordered[-1])
    encoded = torch.tensor([character_ids(text, width)[0] for text in ordered])
    return mapping[encoded], [len(ordered[i:i+BATCH][-1]) for i in range(0, len(ordered), BATCH)]


def train_epoch(model, optimizer, scheduler, matrix, widths, rng, deadline):
    # Every fragment starts a new state. No transition across documents.
    total = torch.zeros((), device=matrix.device)
    tokens = 0
    for step, bucket in enumerate(rng.permutation(len(widths))):
        if step % 50 == 0 and time.monotonic() > deadline:
            raise TimeoutError("sequence training deadline exceeded")
        labels = matrix[bucket*BATCH:(bucket+1)*BATCH, :widths[bucket]]
        prefix = F.pad(labels[:, :-1], (1, 0), value=START)
        optimizer.zero_grad(set_to_none=True)
        states, _ = model(prefix)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model.prediction(states)
        nll = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                              ignore_index=PAD, reduction="sum")
        count = (labels != PAD).sum()
        (nll / count).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        total += nll.detach()
        tokens = tokens + count
    return float(total / tokens)


def train(directory):
    directory.mkdir(exist_ok=False)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bf16 required for the fixed training recipe")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    texts = load_fragments()
    mapping = vocabulary(texts)
    size = int(mapping.max()) + 1
    matrix, widths = pack(texts, mapping)
    matrix = matrix.cuda()
    report = dict(manifest=MANIFEST_SHA256, fragments=len(texts),
                  tokens=sum(map(len, texts)), classes=size, batches=len(widths),
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(), loss={})
    print(json.dumps(report), flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Continuation(size).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=0.003, total_steps=len(widths)*EPOCHS, pct_start=0.08)
        losses = []
        deadline = time.monotonic() + 600
        for epoch in range(EPOCHS):
            losses.append(train_epoch(model, optimizer, schedule, matrix, widths, rng, deadline))
            print(seed, epoch+1, losses[-1], flush=True)
        report["loss"][seed] = losses
        with (directory / f"{seed}.pt").open("xb") as stream:
            torch.save(dict(state=model.cpu().state_dict(), mapping=mapping, seed=seed), stream)
    (directory / "complete.json").write_bytes(json.dumps(report, sort_keys=True).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    train(parser.parse_args().directory)
