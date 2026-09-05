"""Run the bounded real ScreenParse YOLOX-Nano sanity experiment."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.ui_detector.common import load_config, read_json
from training.ui_detector.export_yolox_onnx import export_yolox_checkpoint
from training.ui_detector.yolox_pipeline import (
    ScreenParseYoloXDataset,
    build_class_aware_sampler,
    collate_yolox,
    decode_yolox_output,
    evaluate_predictions,
    save_qualitative_image,
    write_sanity_manifest,
)


def _load_checkpoint(model, checkpoint_path: Path) -> dict[str, int]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    current = model.state_dict()
    compatible = {key: value for key, value in state.items() if key in current and tuple(value.shape) == tuple(current[key].shape)}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return {"checkpointKeys": len(state), "compatibleKeys": len(compatible), "missingKeys": len(missing), "unexpectedKeys": len(unexpected)}


def _make_model(classes: list[str], image_size: int):
    from yolox.exp import get_exp

    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = len(classes)
    exp.input_size = (image_size, image_size)
    exp.test_size = (image_size, image_size)
    model = exp.get_model()
    return model, exp


def _evaluate_model(model, dataset, classes: list[str], config: dict, torch_module) -> tuple[dict, list[list[dict]], list[dict]]:
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_yolox,
    )
    predictions: list[list[dict]] = []
    targets: list = []
    records: list[dict] = []
    with torch_module.no_grad():
        for images, labels, batch_records in loader:
            output = model(images).detach().cpu().numpy()
            predictions.extend(
                decode_yolox_output(
                    output,
                    classes,
                    float(config["confidence_threshold"]),
                    float(config["nms_threshold"]),
                    int(config["image_size"]),
                )
            )
            targets.extend(labels.numpy())
            records.extend(batch_records)
    return evaluate_predictions(predictions, targets, classes, 0.5), predictions, records


def run(args: argparse.Namespace) -> dict:
    import torch
    from torch.utils.data import DataLoader

    config = load_config(args.config)
    seed = int(config.get("seed", 7))
    torch.manual_seed(seed)
    classes = [str(value) for value in read_json(ROOT / "training" / "taxonomy.json")["classes"]]
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": int(args.train_images), "val": int(args.val_images), "test": int(args.test_images)}
    subset_manifest = write_sanity_manifest(args.manifest.resolve(), output_dir / "subset_manifest.json", classes, counts)
    datasets = {
        split: ScreenParseYoloXDataset(subset_manifest, split, classes, int(config["image_size"]))
        for split in ("train", "val", "test")
    }
    model, _exp = _make_model(classes, int(config["image_size"]))
    initial_checkpoint = args.pretrained.resolve() if args.pretrained else None
    load_info = None
    if initial_checkpoint and initial_checkpoint.exists():
        load_info = _load_checkpoint(model, initial_checkpoint)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config["learning_rate"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config["weight_decay"]),
    )
    train_sampler = None
    sampling_stats: dict = {"strategy": "uniform shuffle", "seed": seed}
    sampling_mode = str(config.get("class_sampling", "none"))
    if sampling_mode == "inverse_sqrt_record":
        train_sampler, sampling_stats = build_class_aware_sampler(
            datasets["train"],
            int(config.get("class_sampling_seed", seed)),
            float(config.get("class_sampling_cap", 3.0)),
        )
    elif sampling_mode != "none":
        raise ValueError(f"Unsupported class_sampling mode: {sampling_mode}")
    train_loader = DataLoader(
        datasets["train"],
        batch_size=int(config["batch_size"]),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=0,
        collate_fn=collate_yolox,
    )
    history: list[dict] = []
    best_metric = (-1.0, -1.0)
    best_checkpoint = output_dir / "checkpoints" / "best.pth"
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        epoch_started = time.perf_counter()
        losses: list[float] = []
        for images, labels, _records in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss_values = model(images, labels)
            loss = loss_values["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite YOLOX loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation, _predictions, _records = _evaluate_model(model, datasets["val"], classes, config, torch)
        checkpoint = output_dir / "checkpoints" / f"epoch-{epoch:03d}.pth"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "validation": validation, "config": config}, checkpoint)
        metric = (float(validation["map50"]), float(validation["f1"]))
        if metric > best_metric:
            best_metric = metric
            shutil.copyfile(checkpoint, best_checkpoint)
        history.append({
            "epoch": epoch,
            "loss": float(sum(losses) / max(1, len(losses))),
            "validation": validation,
            "durationSeconds": time.perf_counter() - epoch_started,
        })
        print(json.dumps({"epoch": epoch, "loss": history[-1]["loss"], "valF1": validation["f1"], "valAP50": validation["map50"]}))

    _load_checkpoint(model, best_checkpoint)
    final_metrics: dict[str, dict] = {}
    qualitative_paths: list[str] = []
    for split in ("train", "val", "test"):
        metrics, predictions, records = _evaluate_model(model, datasets[split], classes, config, torch)
        final_metrics[split] = metrics
        if split == "test":
            for index, (record, image_predictions) in enumerate(zip(records[: int(config["qualitative_images"])], predictions[: int(config["qualitative_images"])])):
                path = output_dir / "qualitative" / f"{index + 1:02d}-{str(record.get('domain', 'screen'))}.png"
                save_qualitative_image(record, image_predictions, datasets["test"].image_root, path, int(config["image_size"]))
                qualitative_paths.append(str(path))

    onnx_path = output_dir / "onnx" / "obscura_yolox_nano_screenparse.onnx"
    onnx_validation = export_yolox_checkpoint(
        best_checkpoint,
        onnx_path,
        classes,
        int(config["image_size"]),
        model_version=str(config.get("model_version", "yolox-0.3.0-screenparse-sanity-1")),
        nms_threshold=float(config["nms_threshold"]),
    )
    extension_path = None
    if not args.no_copy_to_extension:
        extension_path = ROOT / "extension" / "models" / "yolox-nano-screenparse" / "onnx" / onnx_path.name
        extension_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_path, extension_path)
        shutil.copyfile(onnx_path.with_suffix(".metadata.json"), extension_path.with_suffix(".metadata.json"))
    summary = {
        "model": "yolox-nano-screenparse",
        "modelVersion": str(config.get("model_version", "yolox-0.3.0-screenparse-sanity-1")),
        "upstreamRelease": "YOLOX 0.3.0",
        "architecture": "YOLOX-Nano anchor-free multi-box detector",
        "purpose": "bounded real-data Phase 5B sanity experiment; not a production detector",
        "dataset": {"sourceManifest": str(args.manifest.resolve()), "subsetManifest": str(subset_manifest), "counts": counts, "classes": classes},
        "training": {
            "config": str(args.config.resolve()),
            "seed": seed,
            "epochs": int(config["epochs"]),
            "batchSize": int(config["batch_size"]),
            "imageSize": int(config["image_size"]),
            "parameterCount": sum(parameter.numel() for parameter in model.parameters()),
            "pretrainedCheckpoint": str(initial_checkpoint) if initial_checkpoint else None,
            "pretrainedLoad": load_info,
            "augmentation": str(config.get("augmentation", "unspecified")),
            "classSampling": sampling_stats,
            "history": history,
            "bestCheckpoint": str(best_checkpoint),
        },
        "metrics": final_metrics,
        "qualitative": {"paths": qualitative_paths, "groundTruthAndPredictionBoxes": True},
        "onnx": {"path": str(onnx_path), "sizeBytes": onnx_path.stat().st_size, "validation": onnx_validation, "extensionArtifact": str(extension_path) if extension_path else None},
        "privacy": {"rawScreenshotsUploaded": False, "rawScreenshotsLogged": False, "backendTransportAdded": False},
    }
    (output_dir / "experiment-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "training-history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a bounded real ScreenParse YOLOX-Nano sanity experiment.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "training/datasets/screenparse/dev/prepared_manifest.json")
    parser.add_argument("--config", type=Path, default=ROOT / "training/configs/phase5b-yolox-nano-sanity.yaml")
    parser.add_argument("--pretrained", type=Path, default=ROOT / "training/artifacts/yolox-nano-compat/yolox_nano_official.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "training/artifacts/phase5b-yolox-nano-sanity")
    parser.add_argument("--train-images", type=int, default=32)
    parser.add_argument("--val-images", type=int, default=8)
    parser.add_argument("--test-images", type=int, default=8)
    parser.add_argument("--no-copy-to-extension", action="store_true", help="Do not overwrite the currently packaged browser model artifact")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
