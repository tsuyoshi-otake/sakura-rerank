"""Read the frozen #41 train-only fragments without opening any evaluation data."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests/language-pretraining-data-v1.json"
FRAGMENTS = ROOT / "data/generated/issue-41-language-pretraining-v1/lm-admitted-fragments.jsonl"
# reports/issue-41-language-data-verification-v1.json, data_manifest_sha256
MANIFEST_SHA256 = "843bfca44f155f264ae60e8b093d1a3e547dbaf66355ead82a75fd309947e473"


def load_fragments() -> list[str]:
    """Return literal left_context + target, deduplicated in #41 stable-ID order."""
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("unrecognized #41 training manifest")
    manifest = json.loads(raw)
    expected = manifest["source_isolation"]["admitted_fragments"]
    if (manifest["status"] != "ready" or manifest["final_test_used"] is not False
            or expected != 162502 or manifest["unique_fragments"] != 162291):
        raise ValueError("unexpected #41 training population")

    # Hash the same bytes we parse. Do not expose a partial corpus to the caller.
    digest = hashlib.sha256()
    by_id = {}
    with FRAGMENTS.open("rb") as source:
        for line in source:
            digest.update(line)
            row = json.loads(line)
            if (row["population"] != "train" or row["corpus"] not in ("jawiki", "aozora")
                    or row["independent_gold_eligible"] is not False):
                raise ValueError("ineligible #41 training source")
            identity = row["stable_id"]
            text = row["left_context"] + row["target"]
            if identity in by_id or not 9 <= len(text) <= 128 or len(by_id) >= expected:
                raise ValueError("invalid #41 fragment or duplicate identity")
            by_id[identity] = text
    if len(by_id) != expected or digest.hexdigest() != manifest["artifacts"][FRAGMENTS.name]:
        raise ValueError("incomplete or altered #41 training artifact")

    unique = dict.fromkeys(by_id[k] for k in sorted(by_id))
    if len(unique) != manifest["unique_fragments"]:
        raise ValueError("unexpected #41 distinct fragment count")
    return list(unique)
