# Research preview 5 · CPU continuation ranking

Run the standalone graph test from the repository root in a Python environment
with NumPy, ONNX and ONNX Runtime. [Pinned research versions](../issue-33-data-growth/env/pyproject.toml)
are NumPy 2.3.5, ONNX 1.19.1 and ONNX Runtime 1.23.2 on Python 3.13.
The test constructs a temporary graph and checks a real CPU request. It does
not require PyTorch, CUDA, a dataset, a download or a trained checkpoint.

```powershell
$env:PYTHONPATH = "src;."
python -B -m unittest discover -s tests -p test_continuation_cpu.py -v
```

## Use a trusted local export

[ContinuationCPU](../../src/sakura_rerank/continuation_cpu.py) consumes an ONNX
model and the matching report from [cpu_compare.py](cpu_compare.py). Use only
trusted local files. A digest links two artifacts. It does not authenticate
the origin of the report. A different training run needs its own report.
The source archive contains aggregate results and code. It excludes training
inputs, template files, private snapshots, model weights and model exports.
Four full-data tests require the local template files. Two additional integration
tests require the local v4 audit evidence and the sibling Sakura Input history.
Archive-only runs explicitly skip these six checks. Keep private inputs local.

```python
from sakura_rerank.continuation_cpu import ContinuationCPU

ranker = ContinuationCPU(
    "data/generated/issue-33-expanded-v1/new-cpu/20260814.onnx",
    "reports/issue-33-expanded-protection-v1.json",
    seed=20260814,
)
# A missing model leaves ranker.status == "unavailable".
# Pass one preencoded, authenticated request and explicit eligibility.
def select_slot(feed, eligible):
    return ranker.select(feed, eligible=eligible).slot
```

Load once, outside the conversion path. The research caller owns eligibility,
request freshness and local priority. Supply only same-session left context
committed by Sakura Input. Never read host-document text or right context.
Use the arrays from [model_feed](../../src/sakura_rerank/source_model_inputs.py)
with feature width 7. The graph uses the valid prefix of up to 64 context
IDs, six padded 32-ID candidates, their lengths and FP32 local features.
The active mask is a contiguous prefix of the original order. No request is
logged or cached. An override requires a score gap strictly above the bound
cutoff. A nonzero slot selects that candidate. Slot zero preserves the original
order. Inspect `Decision.reason` to distinguish ordinary decisions from fallback.

## Verification and limits

- Verify: Run the standalone test above. Expect: six tests pass with the pinned
  CPU environment, covering model binding, malformed and protected requests,
  masking, ties, failed execution, nonfinite scores and a real ONNX graph.
- Verify: With the [local study prerequisites](README.md#再現検証), run
  `python -B research/issue-33-expanded/runtime_check.py data/generated/issue-33-expanded-v1/new-cpu "$HOME/tmp/continuation-replay.json"`
  using a fresh output path. Expect: 7,356 requests per seed across six panels,
  zero differences in selected slots and zero unexpected fallbacks.
- [Measured results](../../reports/issue-33-continuation-cpu-v1.json) include
  input checks, scoring and selection on one CPU thread. After 100 warmup calls,
  p95 was 0.80–0.87 ms and p99 was 1.03–1.12 ms over 10,000 calls per seed.
  This excludes native candidate generation, encoding, model loading and IPC.

The [full study](README.md) reports both gains and group regressions.
These are previously observed research panels. The historical 90.72% result
is on a different population. This preview does not change the model in
Sakura Input. Independent quality, both 0.25% harm limits and native
integration requirements remain open. See [#1](https://github.com/tsuyoshi-otake/sakura-rerank/issues/1)
and [#33](https://github.com/tsuyoshi-otake/sakura-rerank/issues/33).
