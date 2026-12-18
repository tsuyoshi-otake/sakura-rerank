"""Keep proposals and native ordering out of both review packets."""
import argparse
from collections import Counter
import json
from pathlib import Path

from sakura_rerank.data.contracts import canonical_json_hash


def packet(row, snapshot, arm):
    if arm not in ("A", "B") or row["reading"] != snapshot["reading"]:
        raise ValueError("invalid review input")
    key = [row["left_context"], row["reading"]]
    candidates = snapshot["candidate_snapshots"]["production_top6"]["candidates"]
    options = sorted({c["surface"] for c in candidates},
                     key=lambda s: canonical_json_hash([key, s]), reverse=arm == "B")
    if not options:
        raise ValueError("empty review candidates")
    return dict(item=canonical_json_hash([arm, key, options]), left_context=key[0],
                reading=key[1], options=options)


def review_decisions(packets, answers):
    """Return accepted sets or explicit abstentions. Reject incomplete batches."""
    expected = {p["item"]: p["options"] for p in packets}
    if not expected or len(expected) != len(packets):
        raise ValueError("invalid packet population")
    results = {}
    for answer in answers:
        if set(answer) != {"item", "decision", "accept"}:
            raise ValueError("invalid review fields")
        item, decision, accepted = answer["item"], answer["decision"], answer["accept"]
        if item not in expected or item in results:
            raise ValueError("unknown or repeated review")
        if (not isinstance(accepted, list) or not all(isinstance(x, str) for x in accepted)
                or len(set(accepted)) != len(accepted) or not set(accepted) <= set(expected[item])
                or decision not in ("accept", "ambiguous", "missing", "invalid")
                or bool(accepted) != (decision == "accept")):
            raise ValueError("invalid review decision")
        results[item] = (decision, frozenset(accepted))
    if results.keys() != expected.keys():
        raise ValueError("missing decisions")
    return results


def compare(rows, answers_a, answers_b):
    """Pair by exact input, never by the shuffled line numbers."""
    decisions = []
    for arm, answers in (("A", answers_a), ("B", answers_b)):
        packets = rows[arm]
        checked = review_decisions(packets, answers)
        by_key = {}
        for entry in packets:
            key = [entry["left_context"], entry["reading"]]
            options = entry["options"]
            if entry["item"] != canonical_json_hash([arm, key, options]) or tuple(key) in by_key:
                raise ValueError("review packet identity mismatch")
            by_key[tuple(key)] = (options, checked[entry["item"]])
        decisions.append(by_key)
    left, right = decisions
    if left.keys() != right.keys():
        raise ValueError("different review populations")
    counts = Counter()
    for key, (options, result) in left.items():
        reversed_options, other = right[key]
        if options != reversed_options[::-1]:
            raise ValueError("different candidate sets or order")
        counts[result[0] if result == other else "disagree"] += 1
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("answers_a", type=Path)
    parser.add_argument("answers_b", type=Path)
    args = parser.parse_args()

    def read(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    batches = {arm: read(args.directory / f"review-{arm}.jsonl") for arm in ("A", "B")}
    print(json.dumps(compare(batches, read(args.answers_a), read(args.answers_b))))
