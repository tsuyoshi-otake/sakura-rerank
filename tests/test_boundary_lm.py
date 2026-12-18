import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1] / "research"
if importlib.util.find_spec("torch"):
    import torch
    from torch.nn import functional as F
    paths = sys.path[:]
    try:
        sys.path[:0] = [str(RESEARCH / name) for name in
                        ("issue-33-boundary-lm", "issue-33-retention", "issue-33-context-teacher",
                         "issue-33-teacher-pilot")]
        import boundary_eval as evaluation
        import continuation_rank as rank
        import sequence_model as seq
        import scale_inputs as source
        import safety_probe as protection
        from ruby_extents import _relative_spans
    finally:
        sys.path[:] = paths
else:
    torch = None


@unittest.skipUnless(torch, "needs research environment")
class BoundaryLM(unittest.TestCase):
    def test_rare_character_is_not_padding(self):
        mapping = seq.vocabulary(["あい", "ああああ"])
        a, b, pad = seq.character_ids("あい", 3)[0]
        self.assertEqual(mapping[[a, b, pad]].tolist(), [3, seq.UNKNOWN, seq.PAD])

    def test_distinct_sequences_have_independent_padding(self):
        texts = ["いあ", "あああああ", "あ"]
        matrix, widths = seq.pack(texts, seq.vocabulary(texts))
        self.assertEqual(widths, [5])
        self.assertEqual(matrix[0].tolist(), [3, 0, 0, 0, 0])
        self.assertEqual(matrix[1].tolist(), [1, 3, 0, 0, 0])

    def test_batched_continuation_equals_scalar_teacher_forcing(self):
        model = seq.Continuation(10).eval()
        ctx = torch.tensor([[2, 4], [2, 5]])
        candidates = torch.tensor([[[3, 4, 0], [5, 0, 0]], [[6, 7, 8], [0, 0, 0]]])
        lengths = torch.tensor([[2, 1], [3, 0]])
        with torch.inference_mode():
            states = model(ctx)[0][:, -1]
            measured = rank.token_statistics(model, states, candidates, lengths)
            for i, j in ((0, 0), (0, 1), (1, 0)):
                values = []
                for k in range(int(lengths[i, j])):
                    prefix = torch.cat([ctx[i], candidates[i, j, :k]])[None, :]
                    feature = model(prefix)[0][0, -1]
                    values.append(F.log_softmax(model.prediction(feature), 0)[candidates[i, j, k]])
                p = torch.stack(values)
                expected = torch.stack((p.sum(), p.mean(), p[0], p.min()))
                torch.testing.assert_close(measured[i, j], expected)
            self.assertEqual(measured[1, 1].abs().sum().item(), 0)

    def test_empty_context_means_zero_conditional_gain(self):
        model = seq.Continuation(10).eval()
        feed = [torch.zeros((1, 5), dtype=torch.long), torch.zeros(1, dtype=torch.long),
                None, None, torch.tensor([[[4], [5]]]), torch.tensor([[1, 1]]),
                torch.zeros(1, 2, 7), torch.ones(1, 2, dtype=torch.bool)]
        output = rank.features(model, torch.arange(10), feed)
        self.assertEqual(output[:, :, 11:15].abs().sum().item(), 0)

    def test_linear_readout_ignores_padding(self):
        features = torch.tensor([[[1.], [2.], [800.]], [[5.], [3.], [700.]]])
        mask = torch.tensor([[True, True, False]] * 2)
        self.assertGreater(rank.linear_fit(features, mask, torch.tensor([1, 0]))[0], 0)
        with self.assertRaises(ValueError):
            rank.linear_fit(features, mask, torch.tensor([2, 0]))

    def test_ruby_requires_exact_extent_and_reading(self):
        self.assertTrue(source.witnesses([], 1, 2, "あ"))
        self.assertTrue(source.witnesses([(1, 2, "あ")], 1, 2, "あ"))
        for span in [(1, 3, "あ"), (1, 2, "い"), (1, 2, None), (0, 2, "あ")]:
            self.assertFalse(source.witnesses([span], 1, 2, "あ"))

    def test_clipped_ruby_cannot_become_a_new_label(self):
        paragraph = dict(flags=dict(orphan_marker=False), spans=[
            dict(start=3, end=6, reading="アイウ", kind="explicit")])
        self.assertEqual(_relative_spans(paragraph, 1, 6), [(2, 5, "あいう")])
        self.assertEqual(_relative_spans(paragraph, 4, 6), [(0, 2, None)])
        paragraph["flags"]["orphan_marker"] = True
        self.assertEqual(_relative_spans(paragraph, 2, 7), [(0, 5, None)])

    def test_candidate_absence_in_denominator(self):
        mask = np.ones((3, 6), dtype=bool)
        same = np.zeros_like(mask)
        same[:, 0] = True
        correct = np.zeros_like(mask)
        correct[0, 0] = correct[1, 1] = True
        meta = dict(correct_mask=correct, baseline_equivalent=same, candidate_mask=mask)
        self.assertEqual(evaluation.diagnose(meta, np.zeros((3, 6))),
                         dict(rows=3, converter=1, oracle6=2, missing=1, opportunities=1, unresolved=1))

    def test_positive_aggregate_does_not_override_regression(self):
        def panel():
            return dict(reference=dict(correct=10, harm=1),
                        seeds={"s": {"300000": dict(correct=12, harm=1)}})
        rows = {k: panel() for k in evaluation.PRIMARY}
        self.assertEqual(evaluation.decide(rows, "s")["failures"], [])
        rows["growth"]["seeds"]["s"]["300000"]["harm"] += 1
        self.assertEqual(evaluation.decide(rows, "s")["failures"], ["growth_harm"])

    def test_threshold_rejects_tied_boundary_and_preserves_floor(self):
        scores = np.zeros((1000, 6))
        scores[:3, 1] = [8, 7, 7]
        mask = np.ones_like(scores, dtype=bool)
        mask[:, -1] = False
        scores[:, -1] = 500
        labels = np.zeros(len(scores), dtype=int)
        rule = protection.threshold(scores, mask, labels)
        self.assertEqual((rule["cutoff"], rule["limit"], rule["observed"]), (7, 1, 1))
        self.assertEqual(protection.predict(scores, mask, 7).tolist(), [1] + [0]*999)
        scores[:, 1] = 1
        self.assertEqual(protection.threshold(scores, mask, labels)["cutoff"], 1.7)

    def test_no_safety_denominator_and_nonfinite_scores_fail(self):
        scores = np.zeros((2, 6))
        mask = np.ones_like(scores, dtype=bool)
        with self.assertRaises(ValueError):
            protection.threshold(scores, mask, np.ones(2))
        with self.assertRaises(ValueError):
            protection.predict(scores, mask, 1.6)
        scores[0, 3] = np.nan
        with self.assertRaises(ValueError):
            protection.predict(scores, mask, 3)
