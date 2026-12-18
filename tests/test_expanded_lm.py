import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1] / "research"
if importlib.util.find_spec("torch"):
    import torch
    paths = sys.path[:]
    try:
        sys.path[:0] = [str(RESEARCH / name) for name in
                        ("issue-33-expanded", "issue-33-boundary-lm", "issue-33-retention",
                         "issue-33-context-teacher", "issue-33-teacher-pilot")]
        import continuation_rank as rank
        import cpu_compare
        import expanded_source
        import expanded_train
        import fast_inference
        import pair_consensus
        import selective
        import sequence_model as seq
        import teacher_data
        import teacher_fit
        from retention_data import sha
        from teacher_pairs import parse
    finally:
        sys.path[:] = paths
else:
    torch = None


@unittest.skipUnless(torch, "needs research environment")
class ExpandedStudy(unittest.TestCase):
    def test_article_exclusion_and_fragment_boundaries(self):
        ids = [str(i) for i in range(1, 100)]
        allowed = [k for k in ids if expanded_source.allowed(k, set())]
        self.assertTrue(0 < len(allowed) < len(ids))
        self.assertFalse(expanded_source.allowed(allowed[0], {"jawiki-page-"+allowed[0]}))
        self.assertFalse(expanded_source.allowed("invalid", set()))
        for text in ("短文", "a"*200):
            self.assertEqual(list(expanded_source.windows(text)), [])
        text = "近くの公園で子どもたちが走っている。" * 6
        self.assertEqual(list(expanded_source.windows(text)), [text[:96]])

    def test_vectorized_text_packing_matches_single_codepoint_hash(self):
        texts = ["日本語の文字列を含む文章と補助漢字𠮷の事例" * 2, "確定した文章と入力中の変換候補を比べる"]
        table = seq.vocabulary(texts * 5)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"text"
            path.write_bytes(("\n".join(texts)+"\n").encode())
            manifest = dict(tokens=sum(map(len, texts)), text_sha256=sha(path), counts={"windows": 2})
            data, widths = expanded_train.pack(path, manifest, table)
            expected, lengths = seq.pack(texts, table)
            self.assertEqual(widths, lengths)
            self.assertTrue(torch.equal(data[:, :widths[0]], expected))
            self.assertFalse(data[:, widths[0]:].any())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                expanded_train.pack(path, manifest, table)

    def test_replacement_requires_every_panel_parity_and_latency(self):
        names = cpu_compare.PRIMARY
        previous = {"panels": {n: {"seeds": {"a": {"300000": dict(correct=5, harm=1)}}} for n in names}}
        results = {n: {"a": dict(outcome=dict(correct=5, harm=1), rank_mismatches=0)} for n in names}
        benches = {"a": dict(p95_ms=1., rank_mismatches=0)}
        def check():
            return cpu_compare.screen(results, benches, previous)

        self.assertEqual(check(), [["a", "no_net_gain"]])
        results["growth"]["a"]["outcome"]["correct"] += 5
        self.assertEqual(check(), [])
        results["kwdlc40"]["a"]["outcome"]["harm"] += 1
        results["kwdlc33"]["a"]["outcome"]["correct"] -= 1
        results["growth"]["a"]["rank_mismatches"] = 1
        benches["a"]["p95_ms"] += 0.01
        self.assertCountEqual(check(), [["a", k] for k in ("p95", "parity", "kwdlc33", "kwdlc40")])

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"),
                         "needs optional ONNX tools")
    def test_cpu_export_equivalence_for_boundary_lengths(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.onnx"
            model, mapping = seq.Continuation(12).eval(), torch.arange(12)
            weights = torch.linspace(-0.4, 0.6, 16)
            fast_inference.build(model, mapping, weights, path)
            predictor = fast_inference.Predictor(path)
            for n, sizes in [(0, [1, 0, 0, 0, 0, 0]), (64, [1, 2, 16, 32, 0, 8])]:
                lengths = torch.tensor([sizes])
                context = torch.arange(64)[None, :] % 9 + 3
                options = torch.arange(192).reshape(1, 6, 32) % 11 + 1
                options[torch.arange(32)[None, None, :] >= lengths[:, :, None]] = 0
                feed = [context, torch.tensor([n]), None, None, options, lengths,
                        torch.rand(1, 6, 7), lengths > 0]
                expected = rank.features(model, mapping, feed) @ weights
                np.testing.assert_allclose(predictor.scores(feed), expected.numpy(), rtol=1e-5, atol=2e-5)
            feed[5][0, 1] = 33
            with self.assertRaises(ValueError):
                predictor.scores(feed)
            with self.assertRaises(FileExistsError):
                fast_inference.build(model, mapping, weights, path)

    def test_paired_epochs_never_split_or_repeat_contrasts(self):
        for count in (400, 10000):
            steps = list(teacher_fit.batches(count, 43))
            self.assertEqual(len(steps), 200)
            pairs = torch.stack(steps).reshape(-1, count).numpy()
            np.testing.assert_array_equal(pairs[:, ::2] + 1, pairs[:, 1::2])
            self.assertTrue((np.sort(pairs, axis=1) == np.arange(count)).all())
        with self.assertRaises(ValueError):
            list(teacher_fit.batches(20, 43))

    def test_selective_confirmation_only_runs_for_suppressed_proposals(self):
        class Scores:
            def __init__(self, scores):
                self.values, self.calls = np.array([scores], dtype=float), 0

            def scores(self, request):
                self.calls += 1
                return self.values

        mask = np.array([True, True, True, False, False, False])
        second = Scores([0, 4, 1, 100, 0, 0])

        def decide(margin, bound):
            first = Scores([0, margin, -1, 9, 0, 0])
            prior, _, extra = selective.select(first, second, None, mask, 3.)
            return selective.final_position(prior, extra, bound)

        self.assertEqual(decide(1.7, 2.), 0)
        self.assertEqual(decide(3.01, 5.), 1)
        self.assertEqual(second.calls, 0)
        self.assertEqual(decide(3., 4.), 0)
        self.assertEqual(decide(2., 3.99), 1)
        second.values[0, 2] = 6.
        self.assertEqual(decide(2., 3.), 0)
        self.assertEqual(second.calls, 3)

    def test_invalid_teacher_examples_fail_closed(self):
        for row in ("はし 橋 {}の橋 川 山", "はし 橋 {}の上 川 川", "はし 橋 横の 川 山",
                    "はし 橋 {}の上 川", "はし 橋 {}の上 川 "+"山"*65):
            with self.assertRaises(ValueError):
                list(teacher_data.expand(row, 2))

    def test_consensus_preserves_old_overrides_and_requires_unanimity(self):
        prior = np.array([0, 3, 0, 0, 0])
        votes = np.array([[1, 2, 1, 2, 0], [1, 2, 0, 2, 0], [1, 2, 1, 3, 0]])
        np.testing.assert_array_equal(pair_consensus.combine(prior, votes), [1, 3, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "three votes"):
            pair_consensus.combine(prior, votes[:2])

    @unittest.skipUnless((RESEARCH / "issue-33-expanded/teacher").exists(), "requires local teacher frames")
    def test_teacher_counts_balance_and_history_exclusion(self):
        path = RESEARCH/"issue-33-context-teacher/train.txt"
        groups = {"train": parse(path.read_text(encoding="utf8").splitlines(), 10)}
        rows = teacher_data.paired_rows(groups, set())
        self.assertEqual(len(rows), 10000)
        self.assertEqual(len({teacher_data.key(row) for row in rows}), 10000)
        for left, right in zip(rows[::2], rows[1::2]):
            self.assertEqual(left[0], right[0])
            self.assertNotEqual(left[2], right[2])
        with self.assertRaisesRegex(ValueError, "exposed"):
            teacher_data.paired_rows(groups, {teacher_data.key(rows[0])})
