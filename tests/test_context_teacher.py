import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research/issue-33-context-teacher"
sys.path[:0] = [str(HERE), str(ROOT / "research/issue-33-teacher-pilot")]
try:
    import teacher_pairs
    if importlib.util.find_spec("torch") is not None:
        import experiment as study
        import torch
    else:
        study = None
finally:
    del sys.path[:2]


class TeacherPairs(unittest.TestCase):
    @unittest.skipUnless((HERE / "train.txt").exists(), "requires local contrast inputs")
    def test_frozen_inputs(self):
        previous, train, dev = teacher_pairs.cohorts()
        audit = json.loads((HERE / "audit.json").read_bytes())
        self.assertEqual([len(previous), len(train), len(dev)], [1100, 400, 120])
        for name, rows in (("train", train), ("dev", dev)):
            self.assertEqual(audit[name + "_sha"], teacher_pairs.canonical_json_hash(rows))
            self.assertEqual(audit[name + "_hits"], 0)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a[0], b[0])
                self.assertNotEqual(a[1], b[1])
                self.assertNotEqual(a[2], b[2])

    def test_pair_order(self):
        rows = teacher_pairs.parse(["はし 箸 料理の 食事の", "はし 橋 鉄の 木の"], 2)
        self.assertEqual([c for _, c, _ in rows], ["料理の", "鉄の", "食事の", "木の"])

    def test_broken_pairs(self):
        for lines in ([], ["a b c"], ["a b c", "d e f"], ["a b c", "a b d"],
                      ["a b c", "a d e"] * 2, ["a b c", "a d e f"]):
            with self.assertRaises(ValueError):
                teacher_pairs.parse(lines, 1)


@unittest.skipIf(study is None, "PyTorch required")
class ContextControl(unittest.TestCase):
    def test_swaps_in_pairs_only(self):
        feed = [torch.arange(4), torch.arange(4) + 5, torch.arange(4) + 10]
        swapped = study.contexts(feed, "swapped")
        self.assertEqual(swapped[0].tolist(), [1, 0, 3, 2])
        self.assertEqual(swapped[1].tolist(), [6, 5, 8, 7])
        self.assertIs(swapped[2], feed[2])
        self.assertEqual(study.contexts(feed, "empty")[1].tolist(), [0] * 4)
        self.assertEqual(feed[1].tolist(), [5, 6, 7, 8])
        with self.assertRaises(ValueError):
            study.contexts([torch.arange(3)], "swapped")

    def test_pair_metric_and_gate(self):
        mask = np.zeros((4, 6), bool)
        mask[:, :2] = True
        base = np.zeros_like(mask)
        base[:, 0] = True
        correct = base.copy()
        correct[1::2, :2] = [False, True]
        meta = dict(candidate_mask=mask, correct_mask=correct, baseline_equivalent=base)
        scores = np.zeros((4, 6))
        scores[:, 1] = [0, 2, 0, 1.5]
        scores[:, 2] = 100
        measured = study.metrics(meta, scores, "gated", True)
        self.assertEqual((measured["both"], measured["correct"], measured["rescue"]), (1, 3, 1))
        self.assertEqual(study.metrics(meta, scores, "ungated", True)["both"], 2)
        scores[2, 1] = 2
        rows = [(key, "", "") for key in ("a", "a", "b", "b")]
        detail = study.breakdown(rows, {"a"}, meta, scores)
        self.assertEqual(detail["groups"]["trained"]["rescue"], 1)
        self.assertEqual(detail["groups"]["other"]["harm"], 1)
        self.assertEqual(detail["harm_by_reading"], {"b": 1})
        scores[0, 0] = np.nan
        with self.assertRaises(ValueError):
            study.metrics(meta, scores, "gated", True)

    def test_unknown_target_never_becomes_training_label(self):
        with self.assertRaises(ValueError):
            study.tensors([("はし", "川の", "橋")], {"はし": ({}, ["端"])})
