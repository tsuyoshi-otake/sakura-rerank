"""One full pass per fixed seed at 100M observed characters."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from retention_data import sha, require
from sequence_model import Continuation, SEEDS, BATCH, train_epoch
from sakura_rerank.research_tiny import VOCAB_SIZE
from expanded_source import WIDTH

PRIOR = Path("data/generated/issue-33-boundary-lm-v1")
MANIFEST = Path("reports/issue-33-expanded-source-v1.json")


def fixed_map():
    previous = json.loads((PRIOR / "fits.json").read_bytes())
    report = json.loads(Path("reports/issue-33-boundary-lm-v1.json").read_bytes())
    require(sha(PRIOR / "fits.json") == report["fits_sha256"], "unbound prior")
    path = PRIOR / f"models/{SEEDS[0]}.pt"
    require(sha(path) == previous["fits"][str(SEEDS[0])]["model_sha"], "unexpected prior vocabulary")
    return torch.load(path, map_location="cpu", weights_only=True)["mapping"]


def pack(path, manifest, mapping):
    require(sha(path) == manifest["text_sha256"], "corpus hash mismatch")
    count = manifest["counts"]["windows"]
    lengths = np.zeros(count, dtype=np.int64)
    lookup = mapping.numpy()
    data = np.zeros((count, WIDTH), dtype=np.int16)
    # Build the same character hash table as character_ids, once per codepoint.
    codes = np.arange(0x110000, dtype=np.uint64)
    vocab = lookup[1 + (codes * 2654435761) % (VOCAB_SIZE-1)].astype(np.int16)
    with path.open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            text = line.rstrip("\n")
            require(16 <= len(text) <= WIDTH, "fragment length")
            lengths[i] = len(text)
            data[i, :len(text)] = vocab[np.frombuffer(text.encode("utf-32-le"), dtype="<u4")]
    require(lengths.min() >= 16 and lengths.sum() == manifest["tokens"], "incomplete text")
    order = np.argsort(lengths, kind="stable")
    widths = [int(lengths[order[min(i+BATCH, count)-1]]) for i in range(0, count, BATCH)]
    return torch.from_numpy(data[order]), widths


def run(directory):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    manifest = json.loads(MANIFEST.read_bytes())
    mapping = fixed_map()
    data, widths = pack(directory / "expanded.txt", manifest, mapping)
    matrix = data.to(device="cuda", dtype=torch.long)
    del data
    target = directory / "models"
    target.mkdir(exist_ok=False)
    report = dict(tokens=manifest["tokens"], fragments=len(matrix), manifest=sha(MANIFEST),
                  classes=int(mapping.max())+1, batches=len(widths), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), loss={})
    print(json.dumps(report), flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Continuation(report["classes"]).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=0.003, total_steps=len(widths), pct_start=0.08)
        start = time.monotonic()
        loss = train_epoch(model, optimizer, schedule, matrix, widths, rng, start+900)
        require(np.isfinite(loss), "nonfinite epoch")
        report["loss"][seed] = [loss]
        with (target / f"{seed}.pt").open("xb") as stream:
            torch.save(dict(state=model.cpu().state_dict(), mapping=mapping, seed=seed), stream)
        print(seed, loss, round(time.monotonic()-start, 1), flush=True)
    with (target / "complete.json").open("xb") as stream:
        stream.write(json.dumps(report, sort_keys=True).encode())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
