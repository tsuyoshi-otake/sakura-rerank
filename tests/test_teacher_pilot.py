import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/issue-33-teacher-pilot"))
try:
    import pilot
    from blind_review import compare, packet, review_decisions
finally:
    sys.path.pop(0)


def snapshot():
    candidates = [dict(surface=s, local_cost=1000 + 100*i, source_category="system_dictionary",
                       segments=[dict(source_category="system_dictionary")])
                  for i, s in enumerate(["橋", "箸", "端"])]
    return dict(reading="はし", candidate_snapshots={
        name: dict(candidates=candidates) for name in ("production_top6", "training_top32")})


class TeacherPilotTests(unittest.TestCase):
    row = dict(left_context="食事用の", reading="はし", proposed_surface="箸")

    @unittest.skipUnless((pilot.HERE / "frames.txt").exists(), "requires local pilot frames")
    def test_population(self):
        rows = pilot.population()
        self.assertEqual(len(rows), 1100)
        self.assertEqual(len({r["family"] for r in rows}), 220)
        self.assertFalse(any(r["training_eligible"] or r["gold_eligible"] for r in rows))

    def test_conflict_even_across_genres(self):
        with self.assertRaises(ValueError):
            pilot.expand(["[一]", "はし 箸 {}の 一 二 三 四 五", "[二]", "はし 橋 {}の 一 六 七 八 九"])

    def test_no_answer_or_native_order_dependency(self):
        a = packet(self.row, snapshot(), "A")
        other = snapshot()
        other["candidate_snapshots"]["production_top6"]["candidates"].reverse()
        self.assertEqual(a, packet(dict(self.row, proposed_surface="端"), other, "A"))
        b = packet(self.row, snapshot(), "B")
        self.assertEqual(a["options"], b["options"][::-1])
        self.assertNotEqual(a["item"], b["item"])
        self.assertEqual(set(a), {"item", "reading", "left_context", "options"})

    def test_review_contract(self):
        p = packet(self.row, snapshot(), "A")
        answer = dict(item=p["item"], decision="accept", accept=["橋", "箸"])
        self.assertEqual(review_decisions([p], [answer])[p["item"]][1], {"橋", "箸"})
        for decision in ("ambiguous", "invalid", "missing"):
            review_decisions([p], [dict(answer, decision=decision, accept=[])])
        for invalid in ([], [answer, answer], [dict(answer, accept=[])],
                        [dict(answer, accept=["外"])], [dict(answer, decision="ambiguous")]):
            with self.assertRaises(ValueError):
                review_decisions([p], invalid)

    def test_pair_by_input_and_reject_tampering(self):
        rows = {arm: [packet(dict(self.row, left_context=c), snapshot(), arm)
                      for c in ("食事用の", "川の")] for arm in ("A", "B")}
        a, b = [[dict(item=p["item"], decision="accept", accept=[s])
                 for p, s in zip(rows[arm], ("箸", "橋"))] for arm in ("A", "B")]
        rows["B"].reverse()
        self.assertEqual(compare(rows, a, b), {"accept": 2})
        b[0]["accept"] = ["橋"]
        self.assertEqual(compare(rows, a, b), {"accept": 1, "disagree": 1})
        rows["B"][0]["options"].reverse()
        with self.assertRaises(ValueError):
            compare(rows, a, b)

    def test_gate_preserves_local_order_and_masks_padding(self):
        class Session:
            def run(self, outputs, feed):
                self.context_length = feed["context_lengths"][0]
                return [np.array([[0., self.margin, -1., 99., 99., 99.]])]
        session = Session()
        session.margin = 1.7
        counts = pilot.score(session, snapshot(), self.row)
        self.assertEqual(session.context_length, 4)
        self.assertEqual((counts["ungated"], counts["gated"]), (1, 0))
        session.margin = 1.8
        self.assertEqual(pilot.score(session, snapshot(), self.row)["rescue"], 1)
        self.assertEqual(pilot.score(session, snapshot(), dict(self.row, proposed_surface="橋"))["harm"], 1)
        session.margin = float("nan")
        with self.assertRaises(ValueError):
            pilot.score(session, snapshot(), self.row)
