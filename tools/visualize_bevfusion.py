#!/usr/bin/env python3
"""Visualize pretrained BEVFusion detections on nuScenes Mini.

Place at:  bevfusion/tools/visualize_bevfusion.py
Run from the BEVFusion repository root inside the existing nuscenes Docker image:
    python3 tools/visualize_bevfusion.py --sample-index 0

Reads the inference JSON saved by tools/run_bevfusion_real.py; does not rerun
neural-network inference. Uses the original BEVFusion LiDAR box geometry and
nuScenes calibration records to project predictions into six camera views.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save PNGs in headless Docker, no display required.
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from mmdet3d.core.bbox import LiDARInstance3DBoxes

CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)
# BEVFusion LiDARInstance3DBoxes.corners ordering: 0,1,3,2,4,5,7,6.
CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
FOOTPRINT = (0, 3, 7, 4, 0)
COLORS = {
    "car": "#ffad45", "pedestrian": "#37d9a7", "truck": "#ff726d",
    "bus": "#62b7ff", "bicycle": "#d8a5ff", "motorcycle": "#f98cce",
    "construction_vehicle": "#a7d85e", "trailer": "#ffd866",
    "traffic_cone": "#ff906b", "barrier": "#c1d1df",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-index", type=int, default=0,
                        help="NuScenes Mini validation sample number (default 0)")
    parser.add_argument("--json", default=None,
                        help="Override input inference JSON path")
    parser.add_argument("--dataset-root", default="data/nuscenes",
                        help="nuScenes dataset root relative to repository")
    parser.add_argument("--output-dir", default="outputs/real_nuscenes/visualizations",
                        help="Folder for generated PNG images")
    parser.add_argument("--score-threshold", type=float, default=0.3,
                        help="Only draw saved predictions with score >= threshold")
    parser.add_argument("--max-points", type=int, default=100000,
                        help="Maximum LiDAR keyframe points to plot in BEV")
    parser.add_argument("--bev-range", type=float, default=50.0,
                        help="BEV plot range in meters from vehicle")
    return parser.parse_args()


def transform_matrix(calibration, pose):
    """Sensor-to-global homogeneous transform, using each sensor's timestamp."""
    sensor_to_ego = np.eye(4, dtype=np.float64)
    sensor_to_ego[:3, :3] = Quaternion(calibration["rotation"]).rotation_matrix
    sensor_to_ego[:3, 3] = calibration["translation"]
    ego_to_global = np.eye(4, dtype=np.float64)
    ego_to_global[:3, :3] = Quaternion(pose["rotation"]).rotation_matrix
    ego_to_global[:3, 3] = pose["translation"]
    return ego_to_global @ sensor_to_ego


def get_sensor_transform(nusc, sample_data):
    calib = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    return transform_matrix(calib, pose), calib


def color_for(class_name):
    return COLORS.get(class_name, "#ffffff")


def load_boxes(detections, threshold):
    selected = [d for d in detections if float(d["score"]) >= threshold]
    if not selected:
        return selected, np.empty((0, 8, 3), dtype=np.float64)
    raw_boxes = np.asarray([d["box_lidar"] for d in selected], dtype=np.float32)
    if raw_boxes.ndim != 2 or raw_boxes.shape[1] not in (7, 9):
        raise ValueError(f"Unexpected box shape: {raw_boxes.shape}, expected (N, 7|9)")
    # Match exactly the same box convention used by the detection network:
    # bottom-center origin, yaw around LiDAR z, and BEVFusion's corner order.
    boxes = LiDARInstance3DBoxes(raw_boxes, box_dim=raw_boxes.shape[1],
                                 origin=(0.5, 0.5, 0))
    return selected, boxes.corners.numpy().astype(np.float64)


def plot_bev(lidar_file, detections, corners, image_path, max_points, bev_range):
    if not lidar_file.exists():
        raise FileNotFoundError(f"Missing LiDAR file: {lidar_file}")
    points = np.fromfile(lidar_file, dtype=np.float32)
    if points.size % 5:
        raise ValueError(f"LiDAR file does not contain 5-channel points: {lidar_file}")
    points = points.reshape(-1, 5)
    if len(points) > max_points:
        rng = np.random.default_rng(0)
        points = points[rng.choice(len(points), max_points, replace=False)]

    # In the plot, forward LiDAR +x points upward; left +y points leftward.
    fig, ax = plt.subplots(figsize=(11, 11), dpi=150)
    fig.patch.set_facecolor("#111820")
    ax.set_facecolor("#111820")
    ax.scatter(-points[:, 1], points[:, 0], s=0.25, c="#b5c5d4",
               alpha=0.30, linewidths=0, rasterized=True)
    for det, box_corners in zip(detections, corners):
        footprint = box_corners[list(FOOTPRINT), :2]
        footprint_plot = np.column_stack((-footprint[:, 1], footprint[:, 0]))
        color = color_for(det["class_name"])
        ax.plot(footprint_plot[:, 0], footprint_plot[:, 1], color=color,
                linewidth=1.7, alpha=0.98)
        # Line from center to local +x face indicates object orientation.
        mid = np.mean(box_corners[[4, 7], :2], axis=0)
        raw = np.asarray(det["box_lidar"], dtype=float)
        ax.plot([-raw[1], -mid[1]], [raw[0], mid[0]], color=color, linewidth=1.3)
        ax.text(-raw[1], raw[0] + 0.7,
                f"{det['class_name']} {float(det['score']):.2f}",
                color=color, fontsize=7.2, ha="center", va="bottom",
                bbox=dict(facecolor="#111820", edgecolor="none", alpha=0.65, pad=1.5))
    ax.plot(0, 0, marker="^", markersize=12, color="#ffffff", markeredgecolor="#111820")
    ax.set_xlim(-bev_range, bev_range)
    ax.set_ylim(-bev_range, bev_range)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Lateral position (m): right +", color="#e5ecf4")
    ax.set_ylabel("Forward distance (m)", color="#e5ecf4")
    ax.set_title(f"BEVFusion | LiDAR bird's-eye view | {len(detections)} predictions",
                 color="#ffffff", fontsize=14, pad=15)
    ax.tick_params(colors="#cad5df")
    ax.grid(color="#384653", alpha=0.3, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#506174")
    fig.tight_layout()
    fig.savefig(image_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return len(points)


def as_rgb(hex_color):
    value = hex_color.lstrip("#")
    return tuple(int(value[i:i+2], 16) for i in (0, 2, 4))


def render_camera(image_file, lidar_to_camera, intrinsic, detections, corners,
                  output_path):
    if not image_file.is_file():
        raise FileNotFoundError(f"Missing camera image: {image_file}")
    rendered = Image.open(image_file).convert("RGB")
    draw = ImageDraw.Draw(rendered)
    width, height = rendered.size
    visible_count = 0
    for det, lidar_box in zip(detections, corners):
        camera_box = (lidar_to_camera[:3, :3] @ lidar_box.T).T + lidar_to_camera[:3, 3]
        depth = camera_box[:, 2]
        good_depth = depth > 0.1
        if not np.any(good_depth):
            continue
        uvw = (intrinsic @ camera_box.T).T
        uv = np.zeros((8, 2), dtype=np.float64)
        uv[good_depth] = uvw[good_depth, :2] / depth[good_depth, None]
        on_image = good_depth & (uv[:, 0] >= 0) & (uv[:, 0] < width) & \
                   (uv[:, 1] >= 0) & (uv[:, 1] < height)
        if not np.any(on_image):
            continue
        color = as_rgb(color_for(det["class_name"]))
        drew_edge = False
        for a, b in CUBE_EDGES:
            if good_depth[a] and good_depth[b]:
                draw.line([tuple(uv[a]), tuple(uv[b])], fill=color, width=4)
                drew_edge = True
        if not drew_edge:
            continue
        visible_count += 1
        lx = int(np.clip(np.min(uv[on_image, 0]), 0, width - 1))
        ly = int(np.clip(np.min(uv[on_image, 1]) - 24, 0, height - 24))
        label = f"{det['class_name']} {float(det['score']):.2f}"
        bbox = draw.textbbox((lx, ly), label)
        draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2),
                       fill=(15, 24, 32))
        draw.text((lx, ly), label, fill=color)
    rendered.save(output_path)
    return rendered, visible_count


def make_montage(camera_images, out_path):
    thumb_w, thumb_h, label_h = 650, 366, 30
    sheet = Image.new("RGB", (3 * thumb_w, 2 * (thumb_h + label_h)), (19, 27, 35))
    draw = ImageDraw.Draw(sheet)
    for index, (name, picture) in enumerate(camera_images):
        row, col = divmod(index, 3)
        x, y = col * thumb_w, row * (thumb_h + label_h)
        resampling = getattr(Image, "Resampling", Image)
        resized = picture.resize((thumb_w, thumb_h), resampling.LANCZOS)
        sheet.paste(resized, (x, y + label_h))
        draw.text((x + 12, y + 7), name, fill=(231, 238, 246))
    sheet.save(out_path)


def main():
    args = parse_args()
    if args.max_points < 1 or args.bev_range <= 0:
        raise ValueError("--max-points and --bev-range must be positive")
    if not (0 <= args.score_threshold <= 1):
        raise ValueError("--score-threshold must be between 0 and 1")
    root = Path(args.dataset_root)
    input_json = Path(args.json or
                      f"outputs/real_nuscenes/mini_val_{args.sample_index:03d}_detections.json")
    if not input_json.is_file():
        raise FileNotFoundError(f"Missing detections JSON: {input_json}. Run inference first.")
    with input_json.open("r", encoding="utf-8") as handle:
        record = json.load(handle)
    if record.get("sample_index") != args.sample_index:
        raise ValueError("Input JSON sample_index differs from --sample-index")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(root), verbose=False)
    sample = nusc.get("sample", record["sample_token"])
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_file = Path(record["lidar_filename"])
    if lidar_file.name != Path(lidar_sd["filename"]).name:
        raise ValueError("JSON LiDAR does not match nuScenes sample token")
    global_from_lidar, _ = get_sensor_transform(nusc, lidar_sd)
    detections, corners = load_boxes(record["detections"], args.score_threshold)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"mini_val_{args.sample_index:03d}"
    print(f"Sample: {args.sample_index} | Boxes to draw: {len(detections)}", flush=True)
    bev_png = output / f"{prefix}_bev.png"
    npoints = plot_bev(lidar_file, detections, corners, bev_png,
                       args.max_points, args.bev_range)
    print(f"Saved LiDAR BEV: {bev_png} ({npoints} rendered points)", flush=True)

    originals = record.get("camera_filenames", [])
    by_channel = {Path(f).parent.name: Path(f) for f in originals}
    camera_previews = []
    for channel in CAMERAS:
        camera_sd = nusc.get("sample_data", sample["data"][channel])
        image_file = by_channel.get(channel, root / camera_sd["filename"])
        if image_file.name != Path(camera_sd["filename"]).name:
            raise ValueError(f"JSON camera filename does not match {channel} in nuScenes")
        global_from_camera, camera_calib = get_sensor_transform(nusc, camera_sd)
        lidar_to_camera = np.linalg.inv(global_from_camera) @ global_from_lidar
        intrinsic = np.asarray(camera_calib["camera_intrinsic"], dtype=np.float64)
        dest = output / f"{prefix}_{channel}.png"
        preview, count = render_camera(image_file, lidar_to_camera, intrinsic,
                                       detections, corners, dest)
        camera_previews.append((f"{channel} | {count} visible boxes", preview))
        print(f"Saved camera overlay: {dest} ({count} boxes)", flush=True)
    montage = output / f"{prefix}_all_cameras.png"
    make_montage(camera_previews, montage)
    print(f"Saved six-camera montage: {montage}", flush=True)
    print("BEVFusion VISUALIZATION PASSED", flush=True)


if __name__ == "__main__":
    main()
