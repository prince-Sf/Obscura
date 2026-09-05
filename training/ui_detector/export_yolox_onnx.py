"""Export and validate a pinned YOLOX-Nano checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _build_model(classes: list[str], image_size: int, checkpoint_path: Path):
    import torch
    from yolox.exp import get_exp

    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = len(classes)
    exp.input_size = (image_size, image_size)
    exp.test_size = (image_size, image_size)
    model = exp.get_model()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    current = model.state_dict()
    compatible = {key: value for key, value in state.items() if key in current and tuple(value.shape) == tuple(current[key].shape)}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return model, {"checkpointKeys": len(state), "compatibleKeys": len(compatible), "missingKeys": len(missing), "unexpectedKeys": len(unexpected)}


def export_yolox_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    classes: list[str],
    image_size: int,
    onnx_opset: int = 11,
    model_version: str = "yolox-0.3.0-screenparse-sanity-1",
    nms_threshold: float = 0.65,
) -> dict[str, Any]:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    model, load_info = _build_model(classes, image_size, checkpoint_path)
    model.eval()
    model.head.decode_in_inference = True
    model = replace_module(model, nn.SiLU, SiLU)
    dummy = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32)
    with torch.no_grad():
        torch_output = model(dummy).detach().cpu().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["images"],
        output_names=["output"],
        opset_version=onnx_opset,
        dynamic_axes=None,
        dynamo=False,
    )
    graph = onnx.load(output_path)
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_output = session.run(None, {input_name: dummy.numpy()})[0]
    max_abs_difference = float(np.max(np.abs(torch_output - onnx_output)))
    output_path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "model": "yolox-nano-screenparse",
                "modelVersion": model_version,
                "upstream": "Megvii-BaseDetection/YOLOX v0.3.0",
                "license": "Apache-2.0 upstream",
                "format": "ONNX",
                "input": {"name": input_name, "shape": [1, 3, image_size, image_size], "dtype": "float32"},
                "output": {"name": session.get_outputs()[0].name, "shape": list(onnx_output.shape), "dtype": "float32"},
                "classes": classes,
                "preprocessing": "Read RGB screenshot, resize with top-left letterbox to 416x416, pad with 114, convert RGB to BGR, retain float32 pixel range 0..255.",
                "postprocessing": f"Decode [cx,cy,w,h,obj,class...] in input pixels; score=obj*class probability; class-wise greedy NMS at IoU {nms_threshold:g}; remove top-left letterbox scaling before viewport mapping.",
                "parameterCount": sum(parameter.numel() for parameter in model.parameters()),
                "modelSizeBytes": output_path.stat().st_size,
                "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                "loadInfo": load_info,
                "validation": {
                    "onnxChecker": "passed",
                    "onnxRuntimeCpu": "passed",
                    "maxAbsoluteDifferenceAgainstPyTorch": max_abs_difference,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return json.loads(output_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
