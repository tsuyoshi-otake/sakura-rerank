"""Single-request research inference on caller-owned, preencoded candidate lists.

Use only a trusted report/model pair. No model, request data or cache is bundled.
The caller controls eligibility and session freshness. Slot 0 preserves local order.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .research_tiny import TOP_K, VOCAB_SIZE


class Decision(NamedTuple):
    slot: int
    reason: str


def cpu_session(source):
    """Shared by the exporter comparison and standalone CPU inference."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])


def _array(value, shape, dtype):
    return isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype


def _inputs(feed):
    ids, size = feed["context_ids"], feed["context_lengths"]
    options, lengths = feed["candidate_ids"], feed["candidate_lengths"]
    local, mask = feed["features"], feed["candidate_mask"]
    if not (_array(ids, (1, 64), np.int64) and _array(size, (1,), np.int64)
            and _array(options, (1, TOP_K, 32), np.int64)
            and _array(lengths, (1, TOP_K), np.int64)
            and _array(local, (1, TOP_K, 7), np.float32)
            and _array(mask, (1, TOP_K), np.bool_)):
        raise ValueError
    n = int(size[0])
    count = int(mask.sum())
    if not (0 <= n <= 64 and count and mask[0, :count].all() and np.isfinite(local).all()
            and (lengths[0, :count] > 0).all() and (lengths[0, :count] <= 32).all()
            and not lengths[0, count:].any() and not local[0, count:].any()):
        raise ValueError
    active = np.arange(32) < lengths[0, :, None]
    if (ids.min() < 0 or ids.max() >= VOCAB_SIZE or options.min() < 0 or options.max() >= VOCAB_SIZE
            or not np.array_equal(options[0] != 0, active) or not ids[0, :n].all() or ids[0, n:].any()):
        raise ValueError
    return count, {"context": ids[0, :n], "candidates": options[0],
                   "lengths": lengths[0], "local": local[0]}


class ContinuationCPU:
    """Load once per model. Use the cutoff recorded for that exact export."""

    def __init__(self, model_path, report_path, seed):
        self._session = None
        self.status = "unavailable"
        try:
            report = json.loads(Path(report_path).read_bytes())
            key = str(seed)
            digest = report["onnx"][key]
            cutoff = report["rules"][key]["cutoff"]
            if (report["research_only"] is not True or type(cutoff) not in (float, int)
                    or not math.isfinite(cutoff) or cutoff < 1.7):
                raise ValueError
            with Path(model_path).open("rb") as stream:
                blob = stream.read(16 * 1024 * 1024 + 1)
            if len(blob) > 16 * 1024 * 1024 or sha256(blob).hexdigest() != digest:
                self.status = "model_mismatch"
                return
            # Load the verified bytes, avoiding a second read of a replaceable file.
            self._session = cpu_session(blob)
            self._cutoff = cutoff
        except Exception:
            # Optional runtime, malformed manifest, unreadable model or ORT rejection.
            # No provider error or raw input is copied into a response.
            return
        self.status = "ready"

    def select(self, feed, *, eligible: bool) -> Decision:
        """Select a zero-based slot. An explicit opt-in is required per request."""
        if eligible is not True:
            return Decision(0, "protected")
        if self._session is None:
            return Decision(0, self.status)
        try:
            count, inputs = _inputs(feed)
        except (IndexError, KeyError, TypeError, ValueError):
            return Decision(0, "invalid_input")
        if count == 1:
            return Decision(0, "singleton")
        try:
            scores, = self._session.run(["scores"], inputs)
        except Exception:
            return Decision(0, "inference_failed")
        if not _array(scores, (1, TOP_K), np.float32) or not np.isfinite(scores).all():
            return Decision(0, "invalid_output")
        index = int(scores[0, :count].argmax())
        with np.errstate(over="ignore"):
            gap = scores[0, index] - scores[0, 0]
        if not np.isfinite(gap):
            return Decision(0, "invalid_output")
        if gap > self._cutoff:
            return Decision(index, "override")
        return Decision(0, "kept")
