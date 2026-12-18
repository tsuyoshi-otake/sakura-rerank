"""Join #41 train requests to authenticated, context-free #33 native snapshots."""
import hashlib
import json

from sakura_rerank.data.contracts import canonical_json_hash
from sakura_rerank.data.reference_probe import authenticate_identity, validate_probe_records

from literal_corpus import FRAGMENTS, MANIFEST, MANIFEST_SHA256, ROOT


CANDIDATES = ROOT / "data/generated/issue-33-data-growth-v2/candidates"
EXECUTION_SHA256 = "756fd99ad9e24977935ee7a4f48cc4a8732565fe1268731a4e53f543fe8e0ea3"


def _bound_bytes(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"lexicon artifact changed: {path.name}")
    return raw


def _train_requests():
    # Keep every admitted reading, including those on duplicate literal fragments.
    manifest = json.loads(_bound_bytes(MANIFEST, MANIFEST_SHA256))
    digest = hashlib.sha256()
    wanted = {}
    count = 0
    with FRAGMENTS.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if (row["population"] != "train" or row["corpus"] not in ("jawiki", "aozora")
                    or row["independent_gold_eligible"] is not False):
                raise ValueError("ineligible lexicon source")
            reading = row["reading"]
            request = row["candidate_request_id"]
            if (request != "growth-reading-" + canonical_json_hash(reading)
                    or wanted.setdefault(request, reading) != reading):
                raise ValueError("inconsistent reading identity")
            count += 1
    if (count != manifest["source_isolation"]["admitted_fragments"]
            or digest.hexdigest() != manifest["artifacts"][FRAGMENTS.name]):
        raise ValueError("altered training fragments")
    return wanted


def load_lexicon() -> dict[str, dict]:
    """Return encode_snapshot inputs only. Both lists contain the validated prefix."""
    wanted = _train_requests()
    execution = json.loads(_bound_bytes(CANDIDATES / "execution.json", EXECUTION_SHA256))
    if execution["status"] != "complete" or execution["counts"].get("failed_readings", 0):
        raise ValueError("incomplete native acquisition")
    identity = authenticate_identity(
        ROOT / "manifests/reference-probe-identity-v1.json", execution["identity_sha256"],
        ROOT / "data/generated/issue-31-reference-exporter-v1/probe-exporter.exe",
        ROOT / "data/generated/issue-31-exporter-restoration-v1/system.dic",
    )
    lexicon = {}
    seen = set()
    for index, batch in enumerate(execution["batches"]):
        directory = CANDIDATES / f"batch-{index:05d}"
        receipt = json.loads(_bound_bytes(directory / "execution.json", batch["execution_sha256"]))
        if batch["index"] != index or receipt["status"] != "complete" or receipt["exit_code"] != 0:
            raise ValueError("invalid native batch receipt")
        inputs = _bound_bytes(directory / "input.jsonl", receipt["input_sha256"])
        requests = [json.loads(line) for line in inputs.splitlines()]
        if len(requests) != receipt["request_count"]:
            raise ValueError("native request count differs")
        output = _bound_bytes(directory / "output.jsonl", receipt["output_sha256"])
        for snapshot in validate_probe_records(output, requests, identity):
            request = snapshot["stable_id"]
            if request in seen:
                raise ValueError("duplicate native request")
            seen.add(request)
            if request in wanted:
                reading = wanted[request]
                if snapshot["reading"] != reading or reading in lexicon:
                    raise ValueError("training reading and native snapshot differ")
                prefix = snapshot["candidate_snapshots"]["training_top32"]["candidates"][:6]
                lexicon[reading] = dict(reading=reading, candidate_snapshots={
                    "production_top6": {"candidates": prefix},
                    "training_top32": {"candidates": prefix},
                })
    if len(seen) != execution["counts"]["validated_readings"] or wanted.keys() - seen:
        raise ValueError("missing native snapshots")
    return lexicon
