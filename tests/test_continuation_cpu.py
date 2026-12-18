import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from sakura_rerank.continuation_cpu import ContinuationCPU, Decision


def request():
    ids = np.zeros((1, 6, 32), dtype=np.int64)
    ids[0, :3, 0] = [1, 2, 3]
    sizes = np.array([[1, 1, 1, 0, 0, 0]], dtype=np.int64)
    return dict(context_ids=np.zeros((1, 64), dtype=np.int64), context_lengths=np.array([0], dtype=np.int64),
                candidate_ids=ids, candidate_lengths=sizes, candidate_mask=sizes != 0,
                features=np.zeros((1, 6, 7), dtype=np.float32))


class ContinuationRuntime(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name)/"cpu.onnx"
        self.report = Path(folder.name)/"report.json"
        self.bind(b"fixture")
        mock = patch("sakura_rerank.continuation_cpu.cpu_session")
        self.loader = mock.start()
        self.addCleanup(mock.stop)
        self.session = self.loader.return_value
        self.ranker = self.load()

    def bind(self, blob, cutoff=2.0):
        self.model.write_bytes(blob)
        self.report.write_text(json.dumps(dict(research_only=True,
                                               onnx={"42": hashlib.sha256(blob).hexdigest()},
                                               rules={"42": {"cutoff": cutoff}})), encoding="utf8")

    def load(self):
        return ContinuationCPU(self.model, self.report, 42)

    def test_gap_is_strict_and_masks_padding(self):
        logits = np.array([[0., 2., 2., 50., 100., 1000.]], dtype=np.float32)
        self.session.run.return_value = [logits]
        self.assertEqual(self.ranker.select(request(), eligible=True), Decision(0, "kept"))
        logits[0, 1:3] = 2.01
        self.assertEqual(self.ranker.select(request(), eligible=True), Decision(1, "override"))
        self.loader.assert_called_once_with(b"fixture")

    def test_unavailable_or_unbound_never_runs(self):
        self.model.write_bytes(b"changed")
        self.assertEqual(self.load().select(request(), eligible=True), Decision(0, "model_mismatch"))
        for cutoff in (1.69, True, float("nan"), float("inf")):
            self.bind(b"fixture", cutoff)
            self.assertEqual(self.load().select(request(), eligible=True), Decision(0, "unavailable"))
        self.model.unlink()
        self.report.unlink()
        self.assertEqual(self.load().select(request(), eligible=True), Decision(0, "unavailable"))
        self.loader.assert_called_once()
        self.session.run.assert_not_called()

    def test_protected_and_singleton_never_run(self):
        self.assertEqual(self.ranker.select(None, eligible=False), Decision(0, "protected"))
        feed = request()
        for key in ("candidate_mask", "candidate_ids", "candidate_lengths"):
            feed[key][0, 1:] = 0
        self.assertEqual(self.ranker.select(feed, eligible=True), Decision(0, "singleton"))
        self.session.run.assert_not_called()

    def test_malformed_requests_preserve_local_order(self):
        for name, pos, value in (("candidate_mask", (0, 0), False), ("candidate_mask", (0, 1), False),
                                 ("candidate_ids", (0, 0, 0), -1), ("candidate_ids", (0, 1, 0), 13312),
                                 ("candidate_lengths", (0, 0), 33), ("candidate_ids", (0, 0, 3), 7),
                                 ("context_ids", (0, 3), 2), ("context_lengths", (0,), 65),
                                 ("features", (0, 0, 0), np.nan), ("features", (0, 5, 0), 1.)):
            feed = request()
            feed[name][pos] = value
            self.assertEqual(self.ranker.select(feed, eligible=True), Decision(0, "invalid_input"))
        for feed in ({}, None, dict(request(), context_ids=np.zeros(64, dtype=np.int64))):
            self.assertEqual(self.ranker.select(feed, eligible=True), Decision(0, "invalid_input"))
        self.session.run.assert_not_called()

    def test_runtime_failure_and_nonfinite_output(self):
        for logits in (np.full((1, 6), np.nan, dtype=np.float32), np.ones((6,), dtype=np.float32)):
            self.session.run.return_value = [logits]
            self.assertEqual(self.ranker.select(request(), eligible=True), Decision(0, "invalid_output"))
        self.session.run.side_effect = RuntimeError("provider details")
        self.assertEqual(self.ranker.select(request(), eligible=True), Decision(0, "inference_failed"))


@unittest.skipUnless(importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"),
                     "needs optional ONNX tools")
class StandaloneCPU(unittest.TestCase):
    def test_local_onnx_without_training_or_private_data(self):
        from onnx import TensorProto, helper
        info = helper.make_tensor_value_info
        inputs = [info("context", TensorProto.INT64, ["n"]), info("candidates", TensorProto.INT64, [6, 32]),
                  info("lengths", TensorProto.INT64, [6]), info("local", TensorProto.FLOAT, [6, 7])]
        graph = helper.make_graph(
            [helper.make_node("Gather", ["local", "index"], ["first"], axis=1),
             helper.make_node("Transpose", ["first"], ["scores"])], "test_cpu", inputs,
            [info("scores", TensorProto.FLOAT, [1, 6])], [helper.make_tensor("index", TensorProto.INT64, [1], [0])])
        blob = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString()
        with TemporaryDirectory() as folder:
            model, report = Path(folder)/"example.onnx", Path(folder)/"report.json"
            model.write_bytes(blob)
            report.write_text(json.dumps(dict(research_only=True, onnx={"1": hashlib.sha256(blob).hexdigest()},
                                              rules={"1": {"cutoff": 2.}})), encoding="utf8")
            ranker = ContinuationCPU(model, report, 1)
            self.assertEqual(ranker.status, "ready")
            feed = request()
            feed["features"][0, 2, 0] = 3.
            self.assertEqual(ranker.select(feed, eligible=True), Decision(2, "override"))
