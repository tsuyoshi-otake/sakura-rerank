"""Build balanced, paired AI supervision. Never use these labels as independent evaluation."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
from retention_data import checked_groups, require, sha, reading_filter
from scale_inputs import BOUND
from teacher_pairs import key

HERE = Path(__file__).resolve().parent
SHARDS = dict(work=5, daily=5, office=5, chat=5, service=10, news=10, tech=10)


def expand(line, width):
    reading, target, frame, *values = line.split()
    require(frame.count("{}") == 1 and len(set(values)) == len(values) == width, "invalid template")
    for value in values:
        context = frame.replace("{}", value)
        require(0 < len(context) <= 64 and target not in context
                and not set(context).intersection("{}"), "invalid context")
        yield reading, context, target


def paired_rows(groups, excluded, folder=HERE/"teacher"):
    senses = list(dict.fromkeys((r, s) for r, _, s in groups["train"]))
    require(len(senses) == 40, "sense inventory")
    blocked = excluded.union(key(row) for group in groups.values() for row in group)
    buckets = defaultdict(list)
    frames = set()
    for shard, width in SHARDS.items():
        lines = (folder / (shard+".txt")).read_text(encoding="utf8").splitlines()
        require(len(lines) == 200, "shard size: "+shard)
        counts = Counter()
        for i, line in enumerate(lines, 1):
            try:
                template = tuple(line.split()[:3])
                require(template not in frames, "duplicate frame")
                frames.add(template)
                for row in expand(line, width):
                    r, _, s = row
                    digest = key(row)
                    require(digest not in blocked, "duplicate or exposed input")
                    blocked.add(digest)
                    counts[r, s] += 1
                    buckets[r, s].append(row)
            except ValueError as exc:
                raise ValueError(f"{shard}:{i} {exc}") from exc
        expected = senses if width == 10 else senses[:20] if shard in ("work", "daily") else senses[20:]
        require(counts == Counter({k: 50 for k in expected}), "shard balance: "+shard)
    rows = [buckets[k][i] for a, b in zip(senses[::2], senses[1::2])
            for i in range(250) for k in (a, b)]
    require(len(rows) == 10000 and len(frames) == 1400, "teacher size")
    return rows


def encoded_keys(contexts, readings):
    return {(tuple(c), tuple(r)) for c, r in zip(contexts, readings, strict=True)}


def replay_pool(directory, rows, groups, teacher):
    """Reject equal encoded inputs, including hash collisions. Exclude all probe readings from replay."""
    source = json.loads(Path("reports/issue-33-boundary-inputs-v1.json").read_bytes())
    path = directory/"train.npz"
    require(sha(path) == source["cache_hash"], "30万件 cache changed")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    words = arrays["word_index"]
    require(len(words) == 300000, "incorrect replay source")
    ids = arrays["reading_ids"]
    practiced = {r for r, _, _ in rows}
    overlap = ~reading_filter(ids, practiced)[words]
    seen = encoded_keys(arrays["context_ids"][overlap], ids[words[overlap]])
    keys = encoded_keys(teacher[0].numpy(), teacher[2].numpy())
    require(len(keys) == len(rows) and keys.isdisjoint(seen), "encoded input collision")
    omitted = practiced | {r for r, _, _ in groups["untrained"]}
    eligible = np.flatnonzero(reading_filter(ids, omitted)[words])
    require(len(omitted) == 38 and len(eligible) >= 20000, "invalid replay population")
    return arrays, eligible


def replay_batch(arrays, eligible, seed):
    rows = np.random.default_rng(seed).permutation(eligible)[:20000]
    words = arrays["word_index"][rows]
    feed = [torch.from_numpy(arrays[k][rows if k.startswith("context_") else words])
            for k in base.INPUT_NAMES]
    return feed, torch.from_numpy(arrays["gold"][rows])


def prepare(directory):
    path = directory/"history.json"
    require(sha(path) == BOUND[path.name], "input history changed")
    groups = checked_groups()
    rows = paired_rows(groups, set(json.loads(path.read_bytes())))
    native = base.snapshots(groups["prior"])
    feed, meta = base.tensors(rows, native)
    observed = meta["correct_mask"] & meta["candidate_mask"]
    require((observed.sum(axis=1) == 1).all(), "target missing")
    labels = torch.from_numpy(observed.argmax(axis=1))
    arrays, eligible = replay_pool(directory, rows, groups, feed)
    audit = dict(rows=len(rows), frames=1400, readings=20, counts={k: v*200 for k, v in SHARDS.items()},
                 independent_gold=False, sha256=base.canonical_json_hash(rows),
                 eligible_replay=len(eligible), historical_keys=396794, collisions=0)
    return groups, native, (feed, labels), arrays, eligible, audit
