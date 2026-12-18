"""Score full candidate continuations with a common left state, then fit a linear readout."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from sequence_model import Continuation, UNKNOWN, START, SEEDS
from retention_data import require, sha, INPUT_NAMES, ordinary
import experiment as base
from scale_inputs import SIZES


def load_model(path, seed, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    require(saved["seed"] == seed, "incorrect model seed")
    mapping = saved["mapping"].to(device)
    model = Continuation(int(mapping.max())+1)
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), mapping


def token_statistics(model, state, options, lengths):
    # First character uses the state after the last confirmed character.
    # Each subsequent prediction has seen only its own candidate prefix.
    n, slots, width = options.shape
    width = max(1, int(lengths.max()))
    flat = options[:, :, :width].reshape(n*slots, width)
    valid = torch.arange(width, device=flat.device)[None, :] < lengths.reshape(-1, 1)
    repeated = state.repeat_interleave(slots, dim=0).unsqueeze(0)
    if width > 1:
        encoded, _ = model(flat[:, :-1], repeated)
        states = torch.cat((repeated.transpose(0, 1), encoded), dim=1)
    else:
        states = repeated.transpose(0, 1)
    logp = state.new_zeros(flat.shape)
    # Project only active positions. Bound the vocabulary matrix per pass.
    selected = states[valid]
    targets = flat[valid]
    chunks = []
    for offset in range(0, len(selected), 4096):
        logits = model.prediction(selected[offset:offset+4096])
        chunks.append(-F.cross_entropy(logits, targets[offset:offset+4096], reduction="none"))
    if chunks:
        logp[valid] = torch.cat(chunks)
    total = logp.sum(dim=1)
    count = lengths.flatten().clamp_min(1)
    return torch.stack((total, total/count, logp[:, 0], logp.min(dim=1).values), dim=1).view(n, slots, 4)


@torch.inference_mode()
def features(model, mapping, feed):
    arrays = dict(zip(INPUT_NAMES, feed, strict=True))
    context = mapping[arrays["context_ids"].long()]
    options = mapping[arrays["candidate_ids"].long()]
    lengths = arrays["candidate_lengths"]
    index = torch.arange(len(context), device=context.device)
    encoded, _ = model(F.pad(context, (1, 0), value=START))
    final = encoded[index, arrays["context_lengths"]]
    active = token_statistics(model, final, options, lengths)
    neutral = token_statistics(model, encoded[:, 0], options, lengths)
    unknown = (options == UNKNOWN).sum(dim=2, keepdim=True)
    current = arrays["features"]
    return torch.cat((current, active, active-neutral, unknown), dim=2)


def panel_features(model, mapping, feed):
    scores = []
    for start in range(0, len(feed[0]), 512):
        batch = [x[start:start+512].to(mapping.device) for x in feed]
        scores.append(features(model, mapping, batch).cpu())
    return torch.cat(scores)


def compressed_features(model, mapping, arrays):
    table = {k: torch.from_numpy(v).to(mapping.device) for k, v in arrays.items()}
    batches = []
    for i in range(0, len(table["gold"]), 512):
        index = table["word_index"][i:i+512]
        feed = [table[k][i:i+512] if k.startswith("context_") else table[k][index] for k in INPUT_NAMES]
        batches.append(features(model, mapping, feed))
    return torch.cat(batches), table["candidate_mask"][table["word_index"]], table["gold"]


def linear_fit(x, mask, labels):
    """One masked conditional logit per request. Scale without centering padding."""
    require(len(x) == len(labels) and mask.shape == x.shape[:2], "linear fit shape")
    require(torch.isfinite(x).all() and (labels >= 0).all() and (labels < mask.shape[1]).all()
            and mask.gather(1, labels[:, None]).all(), "invalid training target")
    diff = (x - x[:, :1]) * mask[:, :, None]
    rms = ((diff.square().sum(dim=(0, 1)) / mask.sum()).sqrt()).clamp_min(0.01)
    design = (diff/rms).flatten(0, 1)
    weights = torch.zeros(x.shape[2], device=x.device, requires_grad=True)
    solver = torch.optim.LBFGS([weights], lr=1., max_iter=60, line_search_fn="strong_wolfe")

    def step():
        solver.zero_grad()
        logits = (design @ weights).reshape(mask.shape).masked_fill(~mask, -torch.inf)
        loss = F.cross_entropy(logits, labels) + 0.0001 * weights.square().sum()
        loss.backward()
        return loss

    solver.step(step)
    require(torch.isfinite(weights).all(), "nonfinite readout")
    return (weights.detach()/rms).cpu().tolist()


def train(directory):
    torch.set_num_threads(2)
    log = json.loads((directory / "models/complete.json").read_bytes())
    require(set(log["loss"]) == set(map(str, SEEDS)), "missing language fit")
    source = json.loads((directory / "training.json").read_bytes())
    cache = directory / "train.npz"
    require(sha(cache) == source["cache_hash"], "training cache changed")
    with np.load(cache, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    require(len(arrays["gold"]) == max(SIZES), "wrong scale")
    ref, original_labels = ordinary(base.harness(), set())
    require(len(original_labels) == 12466, "historical training data changed")
    result = dict(language=log, scale=source, fits={})
    for seed in SEEDS:
        started = time.monotonic()
        path = directory / f"models/{seed}.pt"
        model, mapping = load_model(path, seed, "cuda")
        x, mask, labels = compressed_features(model, mapping, arrays)
        print(seed, "features ready", flush=True)
        fitted = {str(n): linear_fit(x[:n], mask[:n], labels[:n]) for n in SIZES}
        fitted["cost_only"] = linear_fit(x[:, :, :7], mask, labels)
        fitted["original"] = linear_fit(panel_features(model, mapping, ref), ref[-1], original_labels)
        result["fits"][str(seed)] = dict(weights=fitted, model_sha=sha(path))
        print(seed, "readouts complete", round(time.monotonic()-started, 2), flush=True)
        del x, mask, labels, model
    with (directory / "fits.json").open("xb") as stream:
        stream.write(json.dumps(result, sort_keys=True).encode())


if __name__ == "__main__":
    train(Path(sys.argv[1]))
