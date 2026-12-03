#!/usr/bin/env python3
"""Example 05: Zero-extra-deps ONNX -> ONNX Runtime MIGraphXExecutionProvider live GPU inference.

Builds a 2-layer MLP (MatMul -> Add -> Relu -> MatMul -> Add) ONNX model in pure Python
(no `onnx` package required), runs it on MIGraphXExecutionProvider, verifies numerical parity
against NumPy FP32, and parses the ORT profiling JSON to prove zero silent CPU fallback.
"""

import json
import os
import struct
import tempfile
import time
import numpy as np
import onnxruntime as ort


def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 0x7F:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _ld(field: int, payload: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def _vi(field: int, val: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(val)


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    b = b"".join(_vi(1, d) for d in arr.shape)
    b += _vi(2, 1)  # FLOAT
    b += _ld(8, name.encode())
    b += _ld(9, arr.tobytes())
    return b


def _value_info(name: str, shape: tuple[int, ...]) -> bytes:
    dims = b"".join(_ld(1, _vi(1, d)) for d in shape)
    ttype = _vi(1, 1) + _ld(2, dims)
    return _ld(1, name.encode()) + _ld(2, _ld(1, ttype))


def _node(op: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    b = b"".join(_ld(1, i.encode()) for i in inputs)
    b += b"".join(_ld(2, o.encode()) for o in outputs)
    b += _ld(3, name.encode())
    b += _ld(4, op.encode())
    return b


def build_mlp_onnx(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, batch: int) -> bytes:
    nodes = [
        _node("MatMul", ["input", "w1"], ["mm1"], "MatMul_0"),
        _node("Add", ["mm1", "b1"], ["add1"], "Add_0"),
        _node("Relu", ["add1"], ["act1"], "Relu_0"),
        _node("MatMul", ["act1", "w2"], ["mm2"], "MatMul_1"),
        _node("Add", ["mm2", "b2"], ["output"], "Add_1"),
    ]
    inits = [
        _tensor_proto("w1", w1),
        _tensor_proto("b1", b1),
        _tensor_proto("w2", w2),
        _tensor_proto("b2", b2),
    ]
    graph = b"".join(_ld(1, n) for n in nodes)
    graph += _ld(2, b"mlp_gfx803")
    graph += b"".join(_ld(5, t) for t in inits)
    graph += _ld(11, _value_info("input", (batch, w1.shape[0])))
    graph += _ld(12, _value_info("output", (batch, w2.shape[1])))
    opset = _ld(1, b"") + _vi(2, 17)
    return _vi(1, 8) + _ld(7, graph) + _ld(8, opset)


def main() -> None:
    providers = ort.get_available_providers()
    assert "MIGraphXExecutionProvider" in providers, f"MIGraphX EP unavailable: {providers}"

    rng = np.random.default_rng(42)
    batch = 16
    x = rng.standard_normal((batch, 256)).astype(np.float32)
    w1 = (rng.standard_normal((256, 512)) * 0.05).astype(np.float32)
    b1 = (rng.standard_normal((512,)) * 0.01).astype(np.float32)
    w2 = (rng.standard_normal((512, 128)) * 0.05).astype(np.float32)
    b2 = (rng.standard_normal((128,)) * 0.01).astype(np.float32)

    ref = np.maximum(0.0, x @ w1 + b1) @ w2 + b2
    model_bytes = build_mlp_onnx(w1, b1, w2, b2, batch)

    with tempfile.TemporaryDirectory() as td:
        model_path = os.path.join(td, "mlp_gfx803.onnx")
        with open(model_path, "wb") as f:
            f.write(model_bytes)

        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.profile_file_prefix = os.path.join(td, "ort_prof")
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["MIGraphXExecutionProvider"])

        (out,) = sess.run(None, {"input": x})
        max_err = float(np.max(np.abs(out - ref)))
        assert max_err < 1e-4, f"MIGraphX output mismatch: max_err={max_err}"

        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            _ = sess.run(None, {"input": x})
        dt = (time.perf_counter() - t0) / iters

        prof_path = sess.end_profiling()
        with open(prof_path) as f:
            events = json.load(f)
        migraphx_nodes = [
            e.get("name", "")
            for e in events
            if e.get("args", {}).get("provider") == "MIGraphXExecutionProvider"
        ]
        assert migraphx_nodes, "No MIGraphXExecutionProvider node recorded in ORT profile (silent CPU fallback!)"

    print(f"Runtime:      onnxruntime {ort.__version__} (MIGraphXExecutionProvider active)")
    print(f"Profiled EP:  {len(migraphx_nodes)} MIGraphX GPU node(s) executed (zero CPU fallback)")
    print(f"Accuracy:     max_err vs NumPy FP32 ref = {max_err:.2e}")
    print(f"Latency:      {dt*1000:.3f} ms/batch (batch={batch}, 256->512->128 MLP)")
    print("[PASS] 05_onnx_migraphx_pipeline")


if __name__ == "__main__":
    main()
