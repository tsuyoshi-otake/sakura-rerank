import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1] / "research"
if importlib.util.find_spec("torch"):
    import torch
    original_path = sys.path[:]
    try:
        sys.path[:0] = [str(RESEARCH / name) for name in
                        ("issue-33-retention", "issue-33-context-teacher", "issue-33-teacher-pilot")]
        import retention_data as data
        import retention_eval as evaluation
        import retention_fit as fit
        import protected_context as protected
    finally:
        sys.path[:] = original_path
else:
    torch = None


@unittest.skipUnless(torch, "PyTorch research environment required")
class RetentionTests(unittest.TestCase):
    @unittest.skipUnless((RESEARCH / "issue-33-retention/familiar.txt").exists(), "requires local paired inputs")
    def test_frozen_reading_splits(self):
        groups = data.checked_groups()
        train = {r for r, _, _ in groups["train"]}
        seen = {r for r, _, _ in groups["familiar"]}
        other = {r for r, _, _ in groups["untrained"]}
        self.assertEqual(seen, train)
        self.assertFalse(seen & other)
        self.assertEqual((len(seen), len(other)), (20, 18))
        self.assertEqual(json.loads(data.AUDIT.read_bytes())["groups"]["prior"]["rows"], 1100)

    def test_no_reused_input_or_target_in_context(self):
        train = [("はし", "川の", "橋")]
        for row in [("はし", "川の", "橋"), ("はし", "橋の", "橋"), ("はし", "湖の", "箸")]:
            with self.assertRaises(ValueError):
                data.check_pairs([row], [], [], train, [])
        with self.assertRaisesRegex(ValueError, "overlap"):
            data.check_pairs([("はし", "湖の", "橋")], [("はし", "食卓の", "箸")], [], train, [])

    def test_encoded_exclusions_match_full_word_only(self):
        ids = np.array([data.character_ids(r, 32)[0] for r in ("かう", "かうんた", "あう")])
        np.testing.assert_array_equal(data.reading_filter(ids, {"かう"}), [False, True, True])

    def test_replay_has_no_duplicate_indices(self):
        a = fit.replay_indices(5000, 37)
        self.assertEqual(tuple(a.shape), (120, 40))
        self.assertEqual(len(torch.unique(a)), 4800)
        self.assertTrue(torch.equal(a, fit.replay_indices(5000, 37)))
        self.assertFalse(torch.equal(a, fit.replay_indices(5000, 38)))
        with self.assertRaises(ValueError):
            fit.replay_indices(4799, 37)

    def test_distillation_masks_padding_and_detaches_teacher(self):
        student = torch.tensor([[1., 2., 4000.], [3., -5., 5000.]], requires_grad=True)
        teacher = torch.tensor([[2., 1., -5000.], [6., 130., -4000.]], requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        loss = fit.distill(student, teacher, mask)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(loss.item(), 0)
        self.assertLess(student.grad[0, 0].item(), 0)
        self.assertEqual(student.grad[0, 2].item(), 0)
        self.assertEqual(student.grad[1].abs().sum().item(), 0)
        self.assertAlmostEqual(fit.distill(student, student, mask).item(), 0, places=5)
        with self.assertRaises(ValueError):
            fit.distill(student, teacher, torch.zeros_like(mask))

    def test_route_uses_reference_outside_scope(self):
        reference = np.arange(18).reshape(3, 6)
        student = reference + 11
        scope = np.array([True, False, True])
        limited = evaluation.route(reference, student, scope)
        np.testing.assert_equal(limited[1], reference[1])
        np.testing.assert_equal(limited[scope], student[scope])
        with self.assertRaises(ValueError):
            evaluation.route(reference, student, scope[:, None])

    def test_same_total_can_hide_both_gains_and_losses(self):
        scores = np.zeros((2, 6))
        scores[:, 1] = 2
        base = np.zeros_like(scores, dtype=bool)
        base[:, 0] = True
        correct = base.copy()
        correct[1, :2] = [False, True]
        meta = dict(candidate_mask=np.ones_like(base), correct_mask=correct, baseline_equivalent=base)
        counts = evaluation.compare(meta, np.zeros_like(scores), scores, True)
        for field in ("harm", "rescue", "gained", "lost"):
            self.assertEqual(counts[field], 1)
        self.assertEqual(counts["both"], 0)

    def test_screen_blocks_regressions_even_if_accuracy_rises(self):
        def result(count, both):
            return dict(correct=count, both=both, harm=1, swapped_both=0, empty_both=0)
        panels = {label: {"scores": {"reference": result(10, 1), "arm": result(12, 2)}}
                  for label in ("familiar", "untrained", "prior", "growth")}
        self.assertEqual(evaluation.failures(panels, "arm"), [])
        panels["growth"]["scores"]["arm"]["harm"] += 1
        panels["familiar"]["scores"]["arm"]["swapped_both"] = 2
        panels["untrained"]["scores"]["arm"]["both"] = 0
        self.assertEqual(set(evaluation.failures(panels, "arm")),
                         {"growth_harm", "missing_context_gain", "untrained_pairs_lower"})

    def test_protection_requires_both_margins_and_the_trained_pair(self):
        ref = np.zeros((7, 6))
        student = np.zeros_like(ref)
        empty = np.zeros_like(ref)
        active = np.zeros_like(ref, dtype=bool)
        active[:, :3] = True
        allowed = active.copy()
        student[:, 1] = 2
        student[:, 5] = 900  # padded score
        ref[1, 2] = 2.1
        student[2, 1] = 1.7
        empty[3, 1] = 0.3
        allowed[4, 0] = False
        allowed[5, 1] = False
        active[6] = False
        result = protected.protect(ref, student, empty, active, allowed)
        np.testing.assert_array_equal(result[0], student[0])
        np.testing.assert_array_equal(result[1:], ref[1:])

    def test_reference_protection_respects_float32_gate_boundary(self):
        mask = np.ones((1, 6), dtype=bool)
        ref = np.zeros((1, 6), dtype=np.float32)
        ref[0, 1] = np.float32(1.7)
        alternative = np.zeros_like(ref)
        alternative[0, 2] = 3
        self.assertGreater(float(ref[0, 1]), 1.7)
        result = protected.protect(ref, alternative, np.zeros_like(ref), mask, mask)
        np.testing.assert_array_equal(result, ref)

    def test_changed_candidate_order_falls_back(self):
        arrays = dict(candidate_mask=np.array([[True, True, False, False, False, False]]),
                      candidate_ids=np.arange(12).reshape(1, 6, 2),
                      candidate_lengths=np.array([[1, 1, 0, 0, 0, 0]]))
        feed = [torch.from_numpy(arrays[k].copy()) if k in arrays else None for k in data.INPUT_NAMES]
        pairs = [("はし", "食事の", "箸"), ("はし", "河川の", "橋")]
        native = {"はし": (arrays, ["橋", "箸"])}
        self.assertEqual(protected.target_slots(pairs, native, ["はし"], feed).sum(), 2)
        feed[data.INPUT_NAMES.index("candidate_ids")][0, :2] = torch.tensor([[2, 3], [0, 1]])
        self.assertFalse(protected.target_slots(pairs, native, ["はし"], feed).any())
