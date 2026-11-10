#!/usr/bin/env python3
"""Run pretrained MIT BEVFusion on one real nuScenes mini validation frame.

Uses the original repository's dataset transforms, model builder, and config.
Place this file at: bevfusion/tools/run_bevfusion_real.py

Launch via run_bevfusion.cmd in Windows, or run from repository root:
  python3 tools/run_bevfusion_real.py --sample-index 0
  python3 tools/run_bevfusion_real.py --sample-index 0 --prepare-only

The inference-only pipeline omits radar, GT annotations, map segmentation, and
GTDepth. They are not inputs required by the camera+LiDAR detection model.
"""

import argparse
import json
from pathlib import Path

import torch
from mmcv import Config
from mmcv.parallel import DataContainer
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval

CONFIG_PATH = (
    "configs/nuscenes/det/transfusion/secfpn/camera+lidar/"
    "swint_v0p075/convfuser.yaml"
)
CHECKPOINT_PATH = "pretrained/bevfusion-det.pth"
SKIP_PIPELINE_STEPS = {
    "LoadRadarPointsMultiSweeps",
    "LoadBEVSegmentation",
    "LoadAnnotations3D",
    "GTDepth",
}
MATRIX_KEYS = (
    "camera2ego",
    "lidar2ego",
    "lidar2camera",
    "lidar2image",
    "camera_intrinsics",
    "camera2lidar",
    "img_aug_matrix",
    "lidar_aug_matrix",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-frame pretrained BEVFusion inference on nuScenes Mini"
    )
    parser.add_argument("--sample-index", type=int, default=0,
                        help="Mini validation sample index, 0 through 80")
    parser.add_argument("--score-threshold", type=float, default=0.3,
                        help="Only save boxes with a score >= this value")
    parser.add_argument("--output-dir", default="outputs/real_nuscenes",
                        help="Output directory in the mounted project folder")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Verify data preparation without loading the model")
    return parser.parse_args()


def unwrap(value):
    return value.data if isinstance(value, DataContainer) else value


def as_batch_tensor(sample, key, device):
    value = unwrap(sample[key])
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected a tensor for {key}, got {type(value).__name__}")
    return value.unsqueeze(0).to(device=device, non_blocking=False)


def main():
    args = parse_args()

    for required in (CONFIG_PATH, "data/nuscenes/nuscenes_infos_val.pkl"):
        if not Path(required).is_file():
            raise FileNotFoundError(f"Missing required file: {required}")

    # Retain the original MIT BEVFusion transforms needed for inference.
    configs.load(CONFIG_PATH, recursive=True)
    cfg = Config(recursive_eval(configs), filename=CONFIG_PATH)
    cfg.data.test.test_mode = True
    cfg.data.test.pipeline = [
        step for step in cfg.data.test.pipeline
        if step["type"] not in SKIP_PIPELINE_STEPS
    ]
    for step in cfg.data.test.pipeline:
        if step["type"] == "Collect3D":
            step["keys"] = ["img", "points"]

    print("[1/4] Loading mini validation dataset...", flush=True)
    dataset = build_dataset(cfg.data.test)
    if not (0 <= args.sample_index < len(dataset)):
        raise ValueError(
            f"Sample index {args.sample_index} out of range (0..{len(dataset)-1})"
        )
    print(f"Dataset samples: {len(dataset)}", flush=True)
    print(f"Using sample index: {args.sample_index}", flush=True)
    dataset.data_infos[args.sample_index].pop("radars", None)
    print("[2/4] Applying original camera + LiDAR test transforms...", flush=True)
    sample = dataset[args.sample_index]
    if sample is None:
        raise RuntimeError("The test pipeline returned no sample")

    img = unwrap(sample["img"])
    pts = unwrap(sample["points"])
    metas = unwrap(sample["metas"])
    if not isinstance(metas, dict) or "box_type_3d" not in metas:
        raise RuntimeError("Expected box_type_3d in BEVFusion metadata")
    if img.ndim != 4 or img.shape[0] != 6:
        raise ValueError(f"Expected 6 camera images (6,C,H,W), got {tuple(img.shape)}")
    if pts.ndim != 2 or pts.shape[-1] != 5:
        raise ValueError(f"Expected LiDAR points (N,5), got {tuple(pts.shape)}")
    print(f"Camera images: {tuple(img.shape)}", flush=True)
    print(f"LiDAR points: {tuple(pts.shape)}", flush=True)
    for key in MATRIX_KEYS:
        value = unwrap(sample[key])
        print(f"{key}: {tuple(value.shape)}", flush=True)

    if args.prepare_only:
        print("BEVFusion REAL DATA PIPELINE PASSED", flush=True)
        return

    if not Path(CHECKPOINT_PATH).is_file():
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available to container. Check Docker --gpus all")

    print("[3/4] Building model and loading pretrained checkpoint...", flush=True)
    # Don't download separate pretrained Swin weights: checkpoint has all weights.
    cfg.model.encoders.camera.backbone.init_cfg = None
    model = build_model(cfg.model)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    weights = checkpoint.get("state_dict", checkpoint)
    weights = {key.removeprefix("module."): val for key, val in weights.items()}
    model.load_state_dict(weights, strict=True)
    model = model.cuda().eval()
    print(f"Pretrained checkpoint loaded | GPU: {torch.cuda.get_device_name(0)}", flush=True)

    print("[4/4] Running all six cameras + LiDAR through BEVFusion...", flush=True)
    device = torch.device("cuda:0")
    kwargs = {key: as_batch_tensor(sample, key, device) for key in MATRIX_KEYS}
    kwargs.update(
        img=as_batch_tensor(sample, "img", device),
        points=[pts.to(device)],
        metas=[metas],
        depths=None,
    )
    with torch.no_grad():
        outputs = model(**kwargs)
    torch.cuda.synchronize()
    if len(outputs) != 1:
        raise RuntimeError(f"Expected one inference result, got {len(outputs)}")
    result = outputs[0]
    boxes = result["boxes_3d"].tensor.detach().cpu()
    scores = result["scores_3d"].detach().cpu()
    labels = result["labels_3d"].detach().cpu()
    assert len(boxes) == len(scores) == len(labels)
    assert torch.isfinite(scores).all().item(), "Nonfinite scores detected"

    ids = torch.argsort(scores, descending=True)
    print(f"Raw predicted boxes: {len(scores)}", flush=True)
    print("Highest scores:", [round(float(scores[i]), 4) for i in ids[:5]], flush=True)

    predictions = []
    for i in ids.tolist():
        score = float(scores[i])
        if score < args.score_threshold:
            break
        class_id = int(labels[i])
        predictions.append({
            "class_id": class_id,
            "class_name": dataset.CLASSES[class_id],
            "score": score,
            "box_lidar": [float(x) for x in boxes[i].tolist()],
        })

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    result_path = outdir / f"mini_val_{args.sample_index:03d}_detections.json"
    payload = {
        "dataset": "nuScenes v1.0-mini validation",
        "sample_index": args.sample_index,
        "sample_token": metas.get("token", dataset.data_infos[args.sample_index]["token"]),
        "camera_filenames": metas.get("filename", []),
        "lidar_filename": metas.get("lidar_path", ""),
        "checkpoint": CHECKPOINT_PATH,
        "confidence_threshold": args.score_threshold,
        "raw_box_count": len(scores),
        "filtered_box_count": len(predictions),
        "box_format": "LiDAR frame: [x,y,z,dx,dy,dz,yaw,vx,vy] when 9 values",
        "detections": predictions,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Boxes with score >= {args.score_threshold}: {len(predictions)}", flush=True)
    for detection in predictions[:10]:
        print(f"  {detection['class_name']:<22} {detection['score']:.3f}")
    print(f"Saved results: {result_path}", flush=True)
    print("BEVFusion REAL PRETRAINED INFERENCE PASSED", flush=True)


if __name__ == "__main__":
    main()
