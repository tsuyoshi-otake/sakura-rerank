"""Paired empty-context control using only the pilot's existing native snapshots."""
from collections import Counter
import json
from pathlib import Path
import sys

import onnxruntime as ort

from pilot import (CHALLENGE, HERE, MODEL, authenticate, canonical_json_hash,
                   character_ids, encode_snapshot, population, sha)


def check(directory):
    from sakura_rerank.data.contracts import canonical_json_bytes
    sys.path.insert(0, str(HERE.parent / "issue-31-quality"))
    try:
        from run_reference_probe import validate_result
    finally:
        sys.path.pop(0)
    identity = authenticate()
    reference = json.loads((HERE.parents[1] / "reports/issue-33-teacher-pilot-v1.json").read_bytes())
    rows = population()
    if (sha(directory / "rows.jsonl") != reference["rows_sha256"]
            or (directory / "rows.jsonl").read_bytes() != b"".join(canonical_json_bytes(r) + b"\n" for r in rows)):
        raise ValueError("pilot population changed")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    snapshots = {}
    for i, reading in enumerate(sorted({r["reading"] for r in rows})):
        request = dict(reading=reading, stable_id="pilot-" + canonical_json_hash(reading))
        folder = directory / "native" / f"request-{i:04d}"
        snapshots[reading], = validate_result(folder, canonical_json_bytes(request) + b"\n", identity)

    totals = {"pilot": Counter(), CHALLENGE: Counter()}
    for row in rows:
        group = CHALLENGE if row["genre"] == CHALLENGE else "pilot"
        snap = snapshots[row["reading"]]
        feed, _ = encode_snapshot(snap)
        candidates = snap["candidate_snapshots"]["production_top6"]["candidates"]
        surfaces = [c["surface"] for c in candidates]
        empty = predict(session, feed, surfaces)
        feed["context_ids"][0], feed["context_lengths"][0] = character_ids(row["left_context"], 64)
        raw, gated = predict(session, feed, surfaces)
        target = row["proposed_surface"]
        totals[group].update(baseline=int(target == surfaces[0]), gated=int(target == gated),
                             ungated=int(target == raw), empty_gated=int(target == empty[1]),
                             changed_by_context=int(empty[1] != gated),
                             ungated_changed_by_context=int(empty[0] != raw))
    for group, counts in totals.items():
        if any(counts[key] != reference["groups"][group][key] for key in ("baseline", "gated", "ungated")):
            raise ValueError("fixed pilot counts differ")
    return totals


def predict(session, feed, surfaces):
    import numpy as np
    scores = session.run(None, feed)[0][0, :len(surfaces)]
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite score")
    best = scores.argmax()
    return surfaces[best], surfaces[best] if scores[best] - scores[0] > 1.7 else surfaces[0]


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), ensure_ascii=False, indent=2))
