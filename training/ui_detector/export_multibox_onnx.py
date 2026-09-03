from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .common import write_json
from .multibox import load_multibox_model


def export_multibox_onnx(model_path: Path, output_path: Path) -> Path:
    model = load_multibox_model(model_path)
    hidden_weights = np.asarray(model["hiddenWeights"], dtype=np.float32)
    hidden_bias = np.asarray(model["hiddenBias"], dtype=np.float32)
    weights = np.asarray(model["weights"], dtype=np.float32)
    bias = np.asarray(model["bias"], dtype=np.float32)
    input_info = helper.make_tensor_value_info("features", TensorProto.FLOAT, list(model["inputShape"]))
    output_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, list(model["outputShape"]))
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["features", "hiddenWeights"], ["hiddenProjected"]),
            helper.make_node("Add", ["hiddenProjected", "hiddenBias"], ["hiddenPreActivation"]),
            helper.make_node("Relu", ["hiddenPreActivation"], ["hidden"]),
            helper.make_node("MatMul", ["hidden", "outputWeights"], ["outputProjected"]),
            helper.make_node("Add", ["outputProjected", "bias"], ["logits"]),
        ],
        "obscura-shared-grid-multibox-sanity",
        [input_info],
        [output_info],
        initializer=[
            numpy_helper.from_array(hidden_weights, name="hiddenWeights"),
            numpy_helper.from_array(hidden_bias, name="hiddenBias"),
            numpy_helper.from_array(weights, name="outputWeights"),
            numpy_helper.from_array(bias, name="bias"),
        ],
    )
    onnx_model = helper.make_model(
        graph,
        producer_name="obscura-training",
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    onnx.checker.check_model(onnx_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, output_path)
    write_json(
        output_path.with_suffix(".metadata.json"),
        {
            "model": model["model"],
            "modelVersion": model["modelVersion"],
            "format": "ONNX",
            "architecture": model["architecture"],
            "input": {"name": "features", "shape": model["inputShape"], "dtype": "float32"},
            "output": {"name": "logits", "shape": model["outputShape"], "dtype": "float32"},
            "slotsPerCell": model["slotsPerCell"],
            "classes": model["classes"],
            "preprocessing": "Resize screenshot to 128x128 RGB with bilinear interpolation; divide by 255; split into 8x8 cells; average each cell into 4x4 RGB blocks; flatten RGB channels in row-major block order.",
            "postprocessing": "Decode three prediction slots per cell; sigmoid objectness/box fields; softmax class logits; score = objectness * class probability; clip boxes; class-wise NMS at IoU 0.5.",
            "parameterCount": int(hidden_weights.size + hidden_bias.size + weights.size + bias.size),
            "modelSizeBytes": output_path.stat().st_size,
        },
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export_multibox_onnx(args.model.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
