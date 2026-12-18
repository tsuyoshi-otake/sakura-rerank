"""Synthetic development probe only. Never reads training or independent Test rows."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

from sakura_rerank.data.contracts import canonical_json_bytes, canonical_json_hash
from sakura_rerank.data.reference_probe import authenticate_identity
from sakura_rerank.growth_metrics import observe
from sakura_rerank.research_tiny import character_ids
from sakura_rerank.source_model_inputs import encode_snapshot
from research.reference_execution import execute_requests, sha
from blind_review import packet

HERE = Path(__file__).resolve().parent
BINARY = Path("data/generated/issue-31-reference-exporter-v1/probe-exporter.exe")
DICTIONARY = Path("data/generated/issue-31-exporter-restoration-v1/system.dic")
MODEL = Path("data/generated/issue-29-distill-gate/student-fp32.onnx")
MODEL_HASH = "a58ebea1257cdc2507b02acb8b7e958181f05577fb629d7928eb1f02fe078686"
IDENTITY_HASH = "9193ee9d387d0431016347e881e2fb245833ea0d603b829e91494e3258d65877"
CHALLENGE = "同音難例"


def expand(lines):
    genre = None
    seen = set()
    rows = []
    for line in lines:
        if re.fullmatch(r"\[\w+\]", line):
            genre = line[1:-1]
            continue
        reading, target, frame, *slots = line.split()
        if (not genre or not re.fullmatch("[ぁ-ゖー]{1,32}", reading)
                or frame.count("{}") != 1 or len(slots) != 5 or len(target) > 32):
            raise ValueError("invalid synthetic frame")
        family = canonical_json_hash([genre, frame, reading, target])
        for slot in slots:
            context = frame.replace("{}", slot)
            key = (context, reading)
            if key in seen or len(context) > 64:
                raise ValueError("duplicate, conflicting or oversized input")
            seen.add(key)
            rows.append(dict(genre=genre, family=family, left_context=context, reading=reading,
                             proposed_surface=target, training_eligible=False, gold_eligible=False))
    return rows


def population():
    rows = expand((HERE / "frames.txt").read_text(encoding="utf8").splitlines())
    counts = Counter(row["genre"] for row in rows)
    if len(counts) != 11 or counts[CHALLENGE] != 100 or set(counts.values()) != {100}:
        raise ValueError("expected ten pilot groups plus a separate contrast set")
    return rows


def authenticate():
    if sha(MODEL) != MODEL_HASH:
        raise ValueError("unexpected model")
    return authenticate_identity(Path("manifests/reference-probe-identity-v1.json"),
                                 IDENTITY_HASH, BINARY, DICTIONARY)


def score(session, snapshot, row):
    import numpy as np
    if snapshot["reading"] != row["reading"]:
        raise ValueError("reading mismatch")
    feed, _ = encode_snapshot(snapshot)
    feed["context_ids"][0], feed["context_lengths"][0] = character_ids(row["left_context"], 64)
    scores = session.run(None, feed)[0]
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite model output")
    surfaces = [c["surface"] for c in snapshot["candidate_snapshots"]["training_top32"]["candidates"]]
    target = row["proposed_surface"]
    prefix = np.asarray([surfaces[:6] + [None] * (6 - len(surfaces[:6]))], dtype=object)
    feed.update(correct_mask=prefix == target, baseline_equivalent=prefix == surfaces[0])
    result = dict(measured=1, top32=int(target in surfaces), top6=int(target in surfaces[:6]),
                  baseline=int(target == surfaces[0]))
    for mode in ("ungated", "gated"):
        observation = observe(feed, scores, mode)
        result[mode] = int(observation["correct"][0])
        if mode == "gated":
            result["changed"] = int(observation["changed"][0])
            result["rescue"] = int(result[mode] > result["baseline"])
            result["harm"] = int(result[mode] < result["baseline"])
    return result


def run(directory):
    import onnxruntime as ort
    sys.path.insert(0, str(HERE.parent / "issue-31-quality"))
    try:
        from run_reference_probe import validate_result
    finally:
        sys.path.pop(0)
    rows = population()
    identity = authenticate()
    readings = sorted({row["reading"] for row in rows})
    ids = {r: "pilot-" + canonical_json_hash(r) for r in readings}
    requests = [dict(stable_id=ids[r], reading=r) for r in readings]
    directory.mkdir(exist_ok=False)
    (directory / "rows.jsonl").write_bytes(b"".join(canonical_json_bytes(r) + b"\n" for r in rows))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    receipt, records = execute_requests(requests, directory / "native", identity, BINARY,
                                        DICTIONARY, validate_result)
    (directory / "receipt.json").write_bytes(canonical_json_bytes(receipt))
    if receipt["stop_reason"] or receipt["not_attempted"]:
        raise RuntimeError("incomplete native run, see receipt.json")
    groups = defaultdict(Counter)
    packets = {"A": [], "B": []}
    for row in rows:
        genre = row["genre"]
        record = records.get(ids[row["reading"]])
        counts = score(session, record, row) if record else dict(rejected=1)
        if record:
            for arm, batch in packets.items():
                batch.append(packet(row, record, arm))
        groups[genre].update(counts, requested=1)
        if genre != CHALLENGE:
            groups["pilot"].update(counts, requested=1)
    review_hashes = {}
    for arm, batch in packets.items():
        output = directory / f"review-{arm}.jsonl"
        batch.sort(key=lambda item: item["item"])
        output.write_bytes(b"".join(canonical_json_bytes(item) + b"\n" for item in batch))
        review_hashes[arm] = sha(output)
    if authenticate() != identity:
        raise ValueError("runtime changed")
    pilot = [r for r in rows if r["genre"] != CHALLENGE]
    return dict(kind="synthetic_development_only", gold_eligible=False, training_eligible=False,
                model_sha256=MODEL_HASH, identity_sha256=IDENTITY_HASH, reviews=review_hashes,
                rows_sha256=sha(directory / "rows.jsonl"), requests=len(requests),
                measured_requests=len(records), pilot_readings=len({r["reading"] for r in pilot}),
                pilot_families=len({r["family"] for r in pilot}), groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = run(args.directory)
    (args.directory / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf8")
    print(report["groups"]["pilot"])
