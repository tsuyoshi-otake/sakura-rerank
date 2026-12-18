"""FP32 ONNX export and single-request inference for the continuation ranker.

build(model, mapping, weights, path) writes a new local ONNX file. Predictor(path)
accepts the eight CPU tensors used by safety_probe, with batch size one. Its
scores(feed) returns [1,6] float32 logits. The caller still owns masking and
the strict safety decision. No context, candidate or neutral score is cached.
"""
from pathlib import Path

import numpy as np

from sakura_rerank.continuation_cpu import cpu_session
from sequence_model import START, UNKNOWN


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _gates(value):
    # torch stores reset/update/new, ONNX expects update/reset/new.
    reset, update, new = np.split(_array(value), 3, axis=0)
    return np.concatenate((update, reset, new), axis=0)


def build(model, mapping, weights, path):
    """Export the two causal scoring paths and the trained linear readout."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, initializers = [], []

    def const(name, value, dtype=np.int64):
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(kind, *inputs, outputs=1, **attrs):
        name = f"{kind}_{len(nodes)}"
        names = [f"{name}_{i}" for i in range(outputs)]
        nodes.append(helper.make_node(kind, inputs, names, name=name, **attrs))
        return names[0] if outputs == 1 else names

    gru = model.encoder
    hidden = gru.hidden_size
    lookup = _array(mapping)
    readout = _array(weights)
    vocab = model.embedding.num_embeddings
    if (gru.num_layers != 1 or gru.bidirectional or readout.shape != (16,)
            or not np.isfinite(readout).all() or lookup.ndim != 1 or lookup[0] != 0
            or lookup.min() < 0 or lookup.max() >= vocab):
        raise ValueError("invalid continuation model or readout")
    tokens = const("token_map", lookup)
    embedding = const("embedding", _array(model.embedding.weight), np.float32)
    w = const("W", _gates(gru.weight_ih_l0)[None], np.float32)
    r = const("R", _gates(gru.weight_hh_l0)[None], np.float32)
    biases = np.concatenate((_gates(gru.bias_ih_l0), _gates(gru.bias_hh_l0)))
    b = const("B", biases[None], np.float32)
    projection = const("projection", _array(model.prediction.weight), np.float32)
    bias = const("projection_bias", _array(model.prediction.bias), np.float32)
    zero, one = const("zero", 0), const("one", 1)
    axis1, axis2 = (const(f"axis{i}", [i]) for i in (1, 2))
    flat = const("flat", [-1])

    # The first state after START is exactly the empty-context state. Reuse
    # it instead of running another context GRU. The last state is the real one.
    context = op("Gather", tokens, "context")
    start = op("Concat", const("start", [START]), context, axis=0)
    x = op("Unsqueeze", op("Gather", embedding, start), axis1)
    history, last = op("GRU", x, w, r, b, outputs=2, hidden_size=hidden, linear_before_reset=1)
    initial = op("Concat", last, op("Gather", history, zero), axis=1)  # [1,2,H]
    branches = op("Gather", initial, const("branches", [0]*6 + [1]*6), axis=1)

    # One joint recurrent pass for all six surfaces, with and without left
    # context. Skip the last character: it cannot predict any scored token.
    surface = op("Gather", tokens, "candidates")
    longest = op("ReduceMax", "lengths", keepdims=0)
    steps = op("Max", one, op("Sub", longest, one))
    columns = op("Range", zero, steps, one)
    prefix = op("Transpose", op("Gather", surface, columns, axis=1), perm=[1, 0])
    vectors = op("Gather", embedding, prefix)
    both = op("Concat", vectors, vectors, axis=1)
    sequence = op("GRU", both, w, r, b, "", branches, hidden_size=hidden, linear_before_reset=1)
    by_time = op("Reshape", sequence, const("time_shape", [-1, 2, 6, hidden]))
    by_slot = op("Transpose", by_time, perm=[0, 2, 1, 3])
    pairs = op("Reshape", by_slot, const("pair_shape", [-1, 2, hidden]))
    states = op("Concat", initial, pairs, axis=0)

    # Row 0 is shared by all six first characters. The following rows are
    # ordered by position then slot. Only active rows pay for vocabulary logits.
    valid = op("Less", const("positions", np.arange(32)[:, None]), "lengths")
    later = op("Gather", valid, const("later", np.arange(1, 32)))
    active = op("Concat", const("leading", [True], np.bool_), op("Reshape", later, flat), axis=0)
    indices = op("Reshape", op("NonZero", active), flat)
    compact = op("Gather", states, indices)
    matrix = op("Reshape", compact, const("matrix_shape", [-1, hidden]))
    logits = op("Gemm", matrix, projection, bias, transB=1)
    logp = op("Reshape", op("LogSoftmax", logits, axis=1), flat)

    ranks = op("Sub", op("CumSum", op("Cast", active, to=TensorProto.INT64), zero), one)
    offsets = np.zeros((6, 32), dtype=np.int64)
    offsets[:, 1:] = np.arange(1, 1 + 31*6).reshape(31, 6).T
    rows = op("Gather", ranks, const("offsets", offsets))
    token_index = op("Add", op("Mul", rows, const("stride", 2*vocab)), surface)
    indices = op("Add", token_index, const("sides", np.array([0, vocab])[:, None, None]))
    selected = op("Gather", logp, indices)
    observed = op("Where", op("Transpose", valid, perm=[1, 0]), selected,
                  const("pad", 0., np.float32))

    # Preserve the original [total, average, first, minimum] feature order.
    total = op("ReduceSum", observed, axis2, keepdims=0)
    count = op("Cast", op("Max", "lengths", one), to=TensorProto.FLOAT)
    values = (total, op("Div", total, count), op("Gather", observed, zero, axis=2),
              op("ReduceMin", observed, axes=[2], keepdims=0))
    stats = op("Concat", *(op("Unsqueeze", v, axis2) for v in values), axis=2)
    current = op("Gather", stats, zero)
    delta = op("Sub", current, op("Gather", stats, one))
    unknown = op("Equal", surface, const("unknown", UNKNOWN))
    rare = op("ReduceSum", op("Cast", unknown, to=TensorProto.FLOAT), axis1, keepdims=1)
    features = op("Concat", "local", current, delta, rare, axis=1)
    result = op("MatMul", features, const("readout", readout[:, None], np.float32))
    nodes.append(helper.make_node("Transpose", [result], ["scores"], perm=[1, 0]))

    info = helper.make_tensor_value_info
    inputs = [info("context", TensorProto.INT64, ["confirmed_chars"]),
              info("candidates", TensorProto.INT64, [6, 32]),
              info("lengths", TensorProto.INT64, [6]),
              info("local", TensorProto.FLOAT, [6, 7])]
    graph = helper.make_graph(nodes, "continuation_fp32", inputs,
                              [info("scores", TensorProto.FLOAT, [1, 6])], initializers)
    network = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(network)
    with Path(path).open("xb") as stream:
        stream.write(network.SerializeToString())


class Predictor:
    """One CPU thread. Input validation assumes the upstream tensor contract."""

    def __init__(self, path):
        self.session = cpu_session(str(path))

    def scores(self, feed):
        context, count, _, _, candidates, lengths, local, _ = feed
        n = int(count.item())
        if context.shape != (1, 64) or not 0 <= n <= 64:
            raise ValueError("invalid single-request context")
        size = lengths.numpy()[0]
        if size.min() < 0 or size.max() > 32:
            raise ValueError("invalid candidate extent")
        values = {"context": context.numpy()[0, :n], "candidates": candidates.numpy()[0],
                  "lengths": size, "local": local.numpy()[0]}
        return self.session.run(None, values)[0]
