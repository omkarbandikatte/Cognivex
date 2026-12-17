"""Export the vision CNN to ONNX and benchmark ONNX Runtime against eager PyTorch.

ONNX is a framework-neutral graph format: export once, then serve with ONNX Runtime (CPU,
CUDA, CoreML, TensorRT providers) without PyTorch in the serving image. The runtime fuses
operators (Conv+ReLU), plans memory once and skips Python dispatch per layer.
"""

import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from cognivex_api.modules.vision.models import SmallCNN
from cognivex_api.modules.vision.synth import SIZE
from cognivex_ml.mlops import latency_summary


def export(artefact: dict[str, Any]) -> bytes:
    model = SmallCNN()
    model.load_state_dict(artefact["cnn_state"])
    model.eval()
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = Path(d) / "model.onnx"
        torch.onnx.export(
            model,
            (torch.zeros(1, 1, SIZE, SIZE),),
            str(path),
            input_names=["image"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch", max=1024)}},
            dynamo=True,
            verbose=False,
            external_data=False,  # weights inside the .onnx file: loadable from bytes
        )
        return path.read_bytes()


def benchmark(
    artefact: dict[str, Any], onnx_bytes: bytes, repeats: int = 200, seed: int = 0
) -> dict[str, Any]:
    model = SmallCNN()
    model.load_state_dict(artefact["cnn_state"])
    model.eval()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # compare like with like: one thread each
    sess = ort.InferenceSession(onnx_bytes, opts, providers=["CPUExecutionProvider"])
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"onnx_bytes": len(onnx_bytes)}
    for batch in (1, 32):
        x = rng.standard_normal((batch, 1, SIZE, SIZE)).astype(np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        got = sess.run(None, {"image": x})[0]
        t_torch, t_ort = [], []
        for _ in range(repeats):
            t = time.perf_counter()
            with torch.no_grad():
                model(torch.from_numpy(x))
            t_torch.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            sess.run(None, {"image": x})
            t_ort.append((time.perf_counter() - t) * 1000)
        out[f"batch_{batch}"] = {
            "max_abs_diff": float(np.abs(got - ref).max()),
            "same_argmax": bool((got.argmax(1) == ref.argmax(1)).all()),
            "torch": latency_summary(np.array(t_torch)),
            "onnxruntime": latency_summary(np.array(t_ort)),
        }
        out[f"batch_{batch}"]["speedup_p50"] = round(
            out[f"batch_{batch}"]["torch"]["p50_ms"]
            / out[f"batch_{batch}"]["onnxruntime"]["p50_ms"],
            2,
        )
    return out
