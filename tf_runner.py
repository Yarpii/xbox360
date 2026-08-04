#!/usr/bin/env python3

import argparse
from collections import deque
import time
from dataclasses import dataclass, field, replace
import os
import sys
import shutil
import types
import re
from pathlib import Path
from typing import Callable

RUNTIME_CACHE = Path(__file__).resolve().parent / ".runtime-cache"
RUNTIME_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(RUNTIME_CACHE / "matplotlib")
os.environ["YOLO_CONFIG_DIR"] = str(RUNTIME_CACHE / "ultralytics")
os.environ.setdefault("QT_LOGGING_RULES", "*.warning=false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
if Path("/usr/share/fonts/truetype/dejavu").exists():
    os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import cv2
import numpy as np


CUDA_ROOT = Path("/usr/lib/nvidia-cuda-toolkit")
SYSTEM_LIBDEVICE = Path("/usr/lib/nvidia-cuda-toolkit/libdevice/libdevice.10.bc")
LOCAL_CUDA_ROOT = Path(__file__).resolve().parent / ".cuda"
LOCAL_LIBDEVICE = LOCAL_CUDA_ROOT / "nvvm" / "libdevice" / "libdevice.10.bc"

if SYSTEM_LIBDEVICE.exists():
    LOCAL_LIBDEVICE.parent.mkdir(parents=True, exist_ok=True)
    if not LOCAL_LIBDEVICE.exists():
        shutil.copy2(SYSTEM_LIBDEVICE, LOCAL_LIBDEVICE)

if LOCAL_LIBDEVICE.exists():
    cuda_flag = f"--xla_gpu_cuda_data_dir={LOCAL_CUDA_ROOT}"
    current_flags = os.environ.get("XLA_FLAGS", "")
    if cuda_flag not in current_flags:
        os.environ["XLA_FLAGS"] = f"{current_flags} {cuda_flag}".strip()
    os.environ.setdefault("CUDA_DIR", str(LOCAL_CUDA_ROOT))

tf_gpu_requested = any(
    argument == "--tf-device=gpu"
    or (argument == "--tf-device" and index + 1 < len(sys.argv) and sys.argv[index + 1] == "gpu")
    for index, argument in enumerate(sys.argv)
)
if not tf_gpu_requested:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf


def _parse_version(version: str) -> tuple[object, ...]:
    parts: list[object] = []
    for chunk in re.findall(r"\d+|[A-Za-z]+|[^A-Za-z\d]+", version):
        if chunk.isdigit():
            parts.append(int(chunk))
        elif chunk.isalpha():
            parts.append(chunk)
    return tuple(parts)


if "pkg_resources" not in sys.modules:
    pkg_resources = types.ModuleType("pkg_resources")
    pkg_resources.parse_version = _parse_version
    sys.modules["pkg_resources"] = pkg_resources

import tensorflow_hub as hub

try:
    import torch
    from ultralytics import YOLO
except ImportError:
    torch = None
    YOLO = None

from kinect_freenect_viewer import make_depth_display, make_ir_display, scale_display
from kinect_native import IR_CROP_BOTTOM, IR_CROP_TOP, FramePacket, FreenectSync, build_tensor_packet


SMOOTHING_KERNEL = tf.reshape(
    tf.constant([[0.05], [0.10], [0.05]], dtype=tf.float32),
    [3, 1, 1, 1],
)

POSE_MODEL_URL = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
OBJECT_MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
POSE_INPUT_SIZE = 192
POSE_VISIBLE_THRESHOLD = 0.3
POSE_HUMAN_SCORE_THRESHOLD = 0.35
POSE_HUMAN_KEYPOINTS_THRESHOLD = 7
POSE_HEAD_JOINTS = (0, 1, 2, 3, 4)
POSE_TORSO_JOINTS = (5, 6, 11, 12)
POSE_SHOULDER_JOINTS = (5, 6)
POSE_HIP_JOINTS = (11, 12)
POSE_LEG_JOINTS = (13, 14, 15, 16)
POSE_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
POSE_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (0, 5),
    (0, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


@dataclass
class FrameMetrics:
    fps: float
    mask_pixels: int
    fused_mean: float
    fused_max: float
    ir_focus_mean: float
    depth_focus_mean: float
    pose_score: float
    visible_keypoints: int
    head_visible_keypoints: int
    shoulder_visible_keypoints: int
    hip_visible_keypoints: int
    torso_visible_keypoints: int
    torso_aspect_ratio: float
    human_detected: bool


@dataclass
class PoseDetection:
    keypoints: np.ndarray
    score: float
    visible_keypoints: int
    head_visible_keypoints: int
    shoulder_visible_keypoints: int
    hip_visible_keypoints: int
    torso_visible_keypoints: int
    torso_aspect_ratio: float
    crop_bbox: tuple[int, int, int, int]


@dataclass
class PoseGate:
    human_detected: bool
    reason: str


@dataclass
class MotionRegion:
    area: float
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]


@dataclass
class MotionState:
    baseline: np.ndarray | None = None
    depth_baseline: np.ndarray | None = None
    frames_seen: int = 0
    trail: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=32))
    tracked_center: tuple[float, float] | None = None
    tracked_bbox: tuple[int, int, int, int] | None = None
    missed_frames: int = 0
    heat_ir_baseline: np.ndarray | None = None
    heat_ir_variance: np.ndarray | None = None
    heat_depth_baseline: np.ndarray | None = None
    heat_depth_variance: np.ndarray | None = None
    heat_confidence: np.ndarray | None = None
    heat_frames: int = 0


@dataclass
class MotionMetrics:
    fps: float
    warmup: bool
    change_pixels: int
    region_count: int
    largest_region_area: float
    largest_region_center: tuple[int, int] | None
    change_score: float
    depth_change_score: float


@dataclass
class VisionModels:
    pose: Callable[[tf.Tensor], tf.Tensor] | None = None
    objects: Callable[[tf.Tensor], dict[str, tf.Tensor]] | None = None
    yolo_objects: object | None = None
    scene: tf.keras.Model | None = None
    frame_number: int = 0
    pose_panel: np.ndarray | None = None
    scene_panel: np.ndarray | None = None
    object_panel: np.ndarray | None = None
    pose_detection: PoseDetection | None = None
    scene_predictions: np.ndarray | None = None
    object_tracks: list["ObjectTrack"] = field(default_factory=list)
    previous_raw_ir: np.ndarray | None = None
    motion_history: deque[float] = field(default_factory=lambda: deque(maxlen=150))
    speed_history: deque[float] = field(default_factory=lambda: deque(maxlen=150))
    fps_history: deque[float] = field(default_factory=lambda: deque(maxlen=150))
    events: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    event_cooldowns: dict[str, int] = field(default_factory=dict)
    previous_object_labels: set[str] = field(default_factory=set)


@dataclass
class FastMotionStats:
    track_count: int = 0
    fast_count: int = 0
    speed_p90: float = 0.0


@dataclass
class ObjectTrack:
    class_id: int
    score: float
    bbox: np.ndarray
    missed_cycles: int = 0
    distance_m: float | None = None
    label: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a live Kinect motion/change detector with TensorFlow GPU support."
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Additional display scale factor")
    parser.add_argument(
        "--screen-width",
        type=int,
        default=1920,
        help="Target width for the single dashboard window",
    )
    parser.add_argument(
        "--screen-height",
        type=int,
        default=1080,
        help="Target height for the single dashboard window",
    )
    parser.add_argument(
        "--fullscreen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use borderless fullscreen so desktop and window toolbars do not cover the dashboard",
    )
    parser.add_argument("--depth-clip", type=int, default=1800, help="Depth normalization clip")
    parser.add_argument("--dot-threshold", type=int, default=180, help="IR dot threshold")
    parser.add_argument("--dot-dilate", type=int, default=1, help="IR dot dilation radius")
    parser.add_argument(
        "--depth-near-threshold",
        type=float,
        default=0.82,
        help="Normalized inverse-depth threshold for near-object detection",
    )
    parser.add_argument(
        "--ir-threshold",
        type=float,
        default=0.58,
        help="Normalized IR threshold used in the TensorFlow foreground mask",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.45,
        help="Threshold applied to the fused TensorFlow foreground probability",
    )
    parser.add_argument(
        "--pose-model-url",
        default=POSE_MODEL_URL,
        help="TensorFlow Hub pose model URL used for real skeleton detection",
    )
    parser.add_argument(
        "--object-model-url",
        default=OBJECT_MODEL_URL,
        help="TensorFlow Hub SSD model URL used for labeled object detection",
    )
    parser.add_argument(
        "--object-engine",
        choices=("yolo", "ssd"),
        default="yolo",
        help="Object detector to use; YOLO26 is preferred and SSD is the fallback",
    )
    parser.add_argument(
        "--yolo-model",
        default="yolo26n.pt",
        help="Ultralytics YOLO model filename or path",
    )
    parser.add_argument(
        "--yolo-device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="YOLO device; CPU avoids VRAM contention with TensorFlow on 4 GB GPUs",
    )
    parser.add_argument(
        "--object-score-threshold",
        type=float,
        default=0.35,
        help="Minimum SSD confidence shown in the object-detection panel",
    )
    parser.add_argument(
        "--ai-mode",
        choices=("staggered", "full"),
        default="staggered",
        help="Run one AI model per frame for speed, or all models every frame",
    )
    parser.add_argument(
        "--tf-device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="TensorFlow inference device; GPU requires a compatible NVIDIA driver/cuDNN",
    )
    parser.add_argument(
        "--heatmap-details",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlay hotspot diagnostics without changing the heatmap itself",
    )
    parser.add_argument(
        "--heatmap-mode",
        choices=("classic", "fused"),
        default="fused",
        help="Heatmap engine; press h in the viewer to switch live",
    )
    parser.add_argument(
        "--heatmap-gain",
        type=float,
        default=3.0,
        help="Visual brightness multiplier for the fused heatmap",
    )
    parser.add_argument(
        "--pose-input-size",
        type=int,
        default=POSE_INPUT_SIZE,
        help="Square input size for the pose model",
    )
    parser.add_argument(
        "--pose-score-threshold",
        type=float,
        default=POSE_HUMAN_SCORE_THRESHOLD,
        help="Minimum pose score used to label a frame as human",
    )
    parser.add_argument(
        "--pose-visible-keypoints",
        type=int,
        default=POSE_HUMAN_KEYPOINTS_THRESHOLD,
        help="Minimum number of visible keypoints required to label a frame as human",
    )
    parser.add_argument(
        "--rgb-device",
        default="none",
        help="RGB camera device for AI inference; defaults to Kinect IR fallback",
    )
    parser.add_argument(
        "--rgb-width",
        type=int,
        default=640,
        help="Requested RGB capture width",
    )
    parser.add_argument(
        "--rgb-height",
        type=int,
        default=480,
        help="Requested RGB capture height",
    )
    parser.add_argument(
        "--diff-threshold",
        type=int,
        default=18,
        help="Per-pixel IR difference threshold for motion changes",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=48,
        help="Minimum changed region area to keep",
    )
    parser.add_argument(
        "--max-area",
        type=int,
        default=100000,
        help="Maximum changed region area to keep",
    )
    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=5,
        help="Gaussian blur kernel used to stabilize the change mask",
    )
    parser.add_argument(
        "--baseline-alpha",
        type=float,
        default=0.03,
        help="How quickly the IR motion baseline adapts",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=20,
        help="Frames to spend building the motion baseline",
    )
    return parser.parse_args()


def annotate_panel(image: np.ndarray, title: str) -> np.ndarray:
    panel = image.copy()
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 34), (12, 12, 12), thickness=-1)
    cv2.putText(
        panel,
        title,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return panel


def build_rgb_capture(device: str, width: int, height: int) -> cv2.VideoCapture | None:
    if device.lower() in {"none", "off", "false", "0"}:
        if device.lower() != "0":
            return None

    capture_device: int | str = int(device) if device.isdigit() else device
    if isinstance(capture_device, int) and sys.platform.startswith("linux"):
        video_device = Path(f"/dev/video{capture_device}")
        if not video_device.exists():
            return None

    capture = cv2.VideoCapture(capture_device, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture = cv2.VideoCapture(capture_device)
    if not capture.isOpened():
        return None

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    return capture


def read_rgb_frame(capture: cv2.VideoCapture | None) -> np.ndarray | None:
    if capture is None:
        return None
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    return frame


def require_gpu() -> list[tf.config.PhysicalDevice]:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("TensorFlow GPU is required for this runner, but no GPU devices were detected.")

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    return gpus


def configure_xla_cuda() -> None:
    if not LOCAL_LIBDEVICE.exists():
        raise RuntimeError("TensorFlow GPU pose requires CUDA libdevice, but the local libdevice mirror could not be created.")

    flag = f"--xla_gpu_cuda_data_dir={LOCAL_CUDA_ROOT}"
    current = os.environ.get("XLA_FLAGS", "")
    if flag not in current:
        os.environ["XLA_FLAGS"] = f"{current} {flag}".strip()
    os.environ.setdefault("CUDA_DIR", str(LOCAL_CUDA_ROOT))


def build_foreground_model() -> Callable[[tf.Tensor, tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor, tf.Tensor]]:
    @tf.function(jit_compile=False)
    def infer(tensor_input: tf.Tensor, ir_threshold: tf.Tensor, depth_near_threshold: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        batch = tf.expand_dims(tensor_input, axis=0)
        ir = batch[..., 0:1]
        depth = batch[..., 1:2]

        depth_nearness = 1.0 - depth
        ir_focus = tf.nn.relu((ir - ir_threshold) / tf.maximum(1e-6, 1.0 - ir_threshold))
        depth_focus = tf.nn.relu((depth_nearness - depth_near_threshold) / tf.maximum(1e-6, 1.0 - depth_near_threshold))

        ir_smoothed = tf.nn.depthwise_conv2d(ir_focus, SMOOTHING_KERNEL, strides=[1, 1, 1, 1], padding="SAME")
        depth_smoothed = tf.nn.depthwise_conv2d(depth_focus, SMOOTHING_KERNEL, strides=[1, 1, 1, 1], padding="SAME")
        fused = tf.clip_by_value((ir_smoothed * 0.45) + (depth_smoothed * 0.55), 0.0, 1.0)
        return tf.squeeze(fused, axis=0), tf.squeeze(ir_focus, axis=0), tf.squeeze(depth_focus, axis=0)

    return infer


def build_pose_model(model_url: str, device: str = "cpu") -> Callable[[tf.Tensor], tf.Tensor]:
    tf_device = "/GPU:0" if device == "gpu" else "/CPU:0"
    with tf.device(tf_device):
        movenet = hub.load(model_url)
    infer = movenet.signatures["serving_default"]

    def run(image: tf.Tensor) -> tf.Tensor:
        with tf.device(tf_device):
            outputs = infer(input=image)
        return next(iter(outputs.values()))

    return run


def build_object_model(model_url: str) -> Callable[[tf.Tensor], dict[str, tf.Tensor]]:
    detector = hub.load(model_url)

    def run(image: tf.Tensor) -> dict[str, tf.Tensor]:
        with tf.device("/GPU:0"):
            return detector(image)

    return run


def build_scene_model(device: str = "cpu") -> tf.keras.Model:
    with tf.device("/GPU:0" if device == "gpu" else "/CPU:0"):
        return tf.keras.applications.MobileNetV2(weights="imagenet")


def build_yolo_object_model(model_name: str) -> object:
    if YOLO is None:
        raise RuntimeError("Ultralytics is not installed")
    return YOLO(model_name, task="detect", verbose=False)


def refine_mask(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask * 255.0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def draw_overlay(
    ir_display: np.ndarray,
    foreground_mask: np.ndarray,
    fps: float,
) -> np.ndarray:
    overlay = ir_display.copy()
    overlay[foreground_mask > 0] = (0, 255, 255)

    contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in contours[:4]:
        area = cv2.contourArea(contour)
        if area < 120:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(overlay, (x, y), (x + width, y + height), (255, 255, 255), 2)
        cv2.putText(
            overlay,
            f"area={int(area)}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        f"fps {fps:.1f} | q quit",
        (12, overlay.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def make_heatmap(probability_map: np.ndarray) -> np.ndarray:
    heat_u8 = np.clip(probability_map * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)


def add_heatmap_details(heatmap: np.ndarray, raw_diff: np.ndarray, source_label: str = "raw heat") -> np.ndarray:
    """Annotate a heatmap while preserving its original pixel calculation."""
    output = heatmap.copy()
    peak = int(raw_diff.max()) if raw_diff.size else 0
    mean = float(raw_diff.mean()) if raw_diff.size else 0.0

    if peak > 0:
        active = raw_diff[raw_diff > 0]
        hotspot_threshold = max(1.0, float(np.percentile(active, 99.0))) if active.size else 1.0
        ys, xs = np.where(raw_diff >= hotspot_threshold)
        if xs.size:
            center = (int(round(float(xs.mean()))), int(round(float(ys.mean()))))
            cv2.drawMarker(output, center, (255, 255, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
            cv2.circle(output, center, 15, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(output, "peak", (center[0] + 12, max(50, center[1] - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    label = f"{source_label} | mean {mean:.1f} | peak {peak}/255"
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(output, (8, output.shape[0] - 34), (20 + text_size[0], output.shape[0] - 6), (10, 10, 10), -1)
    cv2.putText(output, label, (14, output.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def update_fused_heatmap(
    state: MotionState,
    raw_ir: np.ndarray,
    depth_feature: np.ndarray,
    warmup_frames: int,
) -> tuple[np.ndarray, MotionState]:
    """Build noise-aware motion confidence from raw IR and Kinect depth."""
    ir = raw_ir.astype(np.float32)
    depth = depth_feature.astype(np.float32)
    if state.heat_ir_baseline is None:
        state.heat_ir_baseline = ir.copy()
        state.heat_ir_variance = np.full_like(ir, 9.0)
        state.heat_depth_baseline = depth.copy()
        state.heat_depth_variance = np.full_like(depth, 0.000025)
        state.heat_confidence = np.zeros_like(depth, dtype=np.float32)
        state.heat_frames = 1
        return state.heat_confidence.copy(), state

    ir_variance = state.heat_ir_variance
    depth_baseline = state.heat_depth_baseline
    depth_variance = state.heat_depth_variance
    assert ir_variance is not None and depth_baseline is not None and depth_variance is not None

    ir_delta = np.abs(ir - state.heat_ir_baseline)
    ir_sigma = np.sqrt(np.maximum(ir_variance, 1.0))
    ir_excess = np.maximum(0.0, ir_delta - (3.0 * ir_sigma))
    ir_confidence = np.clip(ir_excess / 32.0, 0.0, 1.0)

    valid_depth = (depth > 0.01) & (depth < 0.999) & (depth_baseline > 0.01) & (depth_baseline < 0.999)
    depth_delta = np.abs(depth - depth_baseline)
    depth_sigma = np.sqrt(np.maximum(depth_variance, 0.000004))
    depth_noise_floor = np.maximum(3.0 * depth_sigma, 0.006)
    depth_excess = np.maximum(0.0, depth_delta - depth_noise_floor)
    depth_confidence = np.where(valid_depth, np.clip(depth_excess / 0.055, 0.0, 1.0), 0.0)

    # Strong evidence from either sensor is useful; agreement gets a modest
    # boost so real moving surfaces stand out above isolated sensor noise.
    single_sensor = np.maximum(ir_confidence * 0.88, depth_confidence * 0.94)
    agreement = np.clip((ir_confidence * 0.58) + (depth_confidence * 0.68), 0.0, 1.0)
    confidence = np.maximum(single_sensor, agreement)
    confidence = cv2.GaussianBlur(confidence.astype(np.float32), (5, 5), 0)

    if state.heat_confidence is None:
        state.heat_confidence = confidence
    else:
        # Short persistence keeps fast motion visible without creating long
        # trails or permanently painting an object into the heatmap.
        state.heat_confidence = np.maximum(confidence, state.heat_confidence * 0.58)

    warming = state.heat_frames < max(2, warmup_frames)
    learning_rate = 0.16 if warming else 0.025
    static = np.ones_like(confidence, dtype=bool) if warming else confidence < 0.14

    ir_residual = ir - state.heat_ir_baseline
    state.heat_ir_baseline[static] += learning_rate * ir_residual[static]
    state.heat_ir_variance[static] += learning_rate * (
        (ir_residual[static] * ir_residual[static]) - state.heat_ir_variance[static]
    )

    depth_static = static & valid_depth
    depth_residual = depth - depth_baseline
    depth_baseline[depth_static] += learning_rate * depth_residual[depth_static]
    depth_variance[depth_static] += learning_rate * (
        (depth_residual[depth_static] * depth_residual[depth_static]) - depth_variance[depth_static]
    )

    state.heat_frames += 1
    if warming:
        return np.zeros_like(state.heat_confidence), state
    return np.clip(state.heat_confidence, 0.0, 1.0), state


def build_fast_motion_panel(
    raw_ir: np.ndarray,
    ir_display: np.ndarray,
    previous_raw_ir: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, FastMotionStats]:
    """Track projected IR texture between frames to expose fast motion."""
    current = cv2.GaussianBlur(raw_ir, (3, 3), 0)
    output = ir_display.copy()
    if previous_raw_ir is None or previous_raw_ir.shape != current.shape:
        cv2.putText(output, "building dot tracks...", (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return output, current, FastMotionStats()

    dot_threshold = float(np.percentile(previous_raw_ir, 88.0))
    dot_mask = np.where(previous_raw_ir >= dot_threshold, 255, 0).astype(np.uint8)
    points = cv2.goodFeaturesToTrack(
        previous_raw_ir,
        maxCorners=320,
        qualityLevel=0.012,
        minDistance=6,
        mask=dot_mask,
        blockSize=5,
    )

    vectors: list[tuple[np.ndarray, np.ndarray, float]] = []
    if points is not None:
        moved, status, errors = cv2.calcOpticalFlowPyrLK(
            previous_raw_ir,
            current,
            points,
            None,
            winSize=(25, 25),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if moved is not None and status is not None:
            for old_point, new_point, ok, error in zip(points[:, 0], moved[:, 0], status[:, 0], errors[:, 0]):
                magnitude = float(np.linalg.norm(new_point - old_point))
                if ok and error < 35.0 and 0.65 <= magnitude <= 100.0:
                    vectors.append((old_point, new_point, magnitude))

    vectors.sort(key=lambda item: item[2], reverse=True)
    for old_point, new_point, magnitude in vectors[:180]:
        start = tuple(np.round(old_point).astype(int))
        end = tuple(np.round(new_point).astype(int))
        color = (255, 255, 0) if magnitude >= 12.0 else (0, 255, 255) if magnitude >= 5.0 else (80, 255, 80)
        cv2.arrowedLine(output, start, end, (8, 8, 8), 4, cv2.LINE_AA, tipLength=0.28)
        cv2.arrowedLine(output, start, end, color, 2, cv2.LINE_AA, tipLength=0.28)

    magnitudes = np.array([item[2] for item in vectors], dtype=np.float32)
    fast_count = int(np.count_nonzero(magnitudes >= 5.0))
    speed_p90 = float(np.percentile(magnitudes, 90.0)) if magnitudes.size else 0.0
    status_color = (255, 255, 0) if speed_p90 >= 12.0 else (0, 255, 255) if speed_p90 >= 5.0 else (80, 255, 80)
    cv2.rectangle(output, (8, output.shape[0] - 40), (390, output.shape[0] - 6), (10, 10, 10), -1)
    cv2.putText(output, f"dot tracks {len(vectors)} | fast {fast_count} | p90 {speed_p90:.1f} px/frame", (14, output.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1, cv2.LINE_AA)
    return output, current, FastMotionStats(len(vectors), fast_count, speed_p90)


def filter_change_mask(mask: np.ndarray, min_area: int, max_area: int, blur_kernel: int) -> np.ndarray:
    kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    blurred = cv2.GaussianBlur(mask, (kernel, kernel), 0)
    _, thresholded = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    join_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, join_kernel, iterations=2)
    thresholded = cv2.morphologyEx(
        thresholded,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(thresholded)

    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            cv2.drawContours(filtered, [contour], -1, 255, thickness=cv2.FILLED)

    return filtered


def detect_regions(mask: np.ndarray, max_regions: int) -> list[MotionRegion]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[MotionRegion] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        center = (x + width // 2, y + height // 2)
        regions.append(MotionRegion(area=area, bbox=(x, y, width, height), center=center))

    regions.sort(key=lambda region: region.area, reverse=True)
    return regions[:max_regions]


def draw_motion_overlay(
    frame: np.ndarray,
    change_mask: np.ndarray,
    regions: list[MotionRegion],
    trail: deque[tuple[int, int]],
    fps: float,
    warmup: bool,
) -> np.ndarray:
    output = frame.copy()
    if np.count_nonzero(change_mask) > 0:
        highlight = np.zeros_like(output)
        highlight[change_mask > 0] = (0, 255, 180)
        output = cv2.addWeighted(output, 0.70, highlight, 0.30, 0)

        contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)

    for index, region in enumerate(regions, start=1):
        x, y, width, height = region.bbox
        color = (0, 165, 255) if index == 1 else (0, 230, 120)
        cv2.rectangle(output, (x, y), (x + width, y + height), color, 3)
        cv2.rectangle(output, (x - 1, y - 1), (x + width + 1, y + height + 1), (255, 255, 255), 1)
        cv2.circle(output, region.center, 7, color, -1, cv2.LINE_AA)
        cv2.circle(output, region.center, 14, color, 2, cv2.LINE_AA)
        cv2.putText(
            output,
            f"{index}: area={int(region.area)}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    trail_points = list(trail)
    for idx in range(1, len(trail_points)):
        intensity = int(255 * (idx / len(trail_points)))
        cv2.line(output, trail_points[idx - 1], trail_points[idx], (0, intensity, 255), 3, cv2.LINE_AA)

    if trail_points:
        tail = trail_points[-1]
        cv2.circle(output, tail, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(output, tail, 10, (0, 0, 255), 1, cv2.LINE_AA)

    status = "warming background" if warmup else f"motion regions {len(regions)}"
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (12, 12, 12), thickness=-1)
    cv2.putText(output, f"motion overlay | fps {fps:.1f} | {status}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output, f"q quit | green = movement | orange = lead target", (12, output.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def draw_sensor_detection_overlay(
    frame: np.ndarray,
    change_mask: np.ndarray,
    regions: list[MotionRegion],
    sensor_name: str,
    depth_feature: np.ndarray | None = None,
    depth_clip: int = 0,
) -> np.ndarray:
    """Add the shared motion detections to an IR or depth sensor view."""
    output = frame.copy()
    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(output, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)

    for index, region in enumerate(regions, start=1):
        x, y, width, height = region.bbox
        color = (0, 165, 255) if index == 1 else (0, 230, 120)
        cv2.rectangle(output, (x, y), (x + width, y + height), color, 2, cv2.LINE_AA)
        cv2.drawMarker(
            output,
            region.center,
            color,
            cv2.MARKER_CROSS,
            markerSize=16,
            thickness=2,
            line_type=cv2.LINE_AA,
        )

        label = f"target {index}"
        if depth_feature is not None and depth_clip > 0:
            depth_roi = depth_feature[y:y + height, x:x + width]
            mask_roi = change_mask[y:y + height, x:x + width] > 0
            valid = mask_roi & (depth_roi > 0.01) & (depth_roi < 1.0)
            if np.count_nonzero(valid) >= 8:
                # Median is much less sensitive than mean to background pixels
                # left inside a rectangular object box.
                distance_mm = float(np.median(depth_roi[valid])) * depth_clip
                label += f" | {distance_mm / 1000.0:.2f} m"

        label_y = y - 8 if y >= 54 else min(output.shape[0] - 8, y + height + 18)
        cv2.putText(
            output,
            label,
            (max(4, x), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    coverage = 100.0 * np.count_nonzero(change_mask) / max(1, change_mask.size)
    cv2.putText(
        output,
        f"{sensor_name} | targets {len(regions)} | motion {coverage:.1f}%",
        (12, output.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def update_motion_state(
    state: MotionState,
    ir_view: np.ndarray,
    depth_feature: np.ndarray,
    baseline_alpha: float,
    warmup_frames: int,
    diff_threshold: int,
    min_area: int,
    max_area: int,
    blur_kernel: int,
) -> tuple[np.ndarray, np.ndarray, list[MotionRegion], bool, MotionState, float, float]:
    ir_float = ir_view.astype(np.float32)
    depth_float = depth_feature.astype(np.float32)
    warmup = state.baseline is None or state.frames_seen < warmup_frames

    if state.baseline is None:
        state.baseline = ir_float.copy()
        state.depth_baseline = depth_float.copy()
        state.frames_seen = 1
        zero_mask = np.zeros_like(ir_view, dtype=np.uint8)
        return zero_mask, zero_mask, [], True, state, 0.0, 0.0

    # Histogram equalization in the Kinect IR input can move every pixel by a few
    # levels at once. Remove that frame-wide brightness shift before differencing.
    signed_ir_diff = ir_float - state.baseline
    global_ir_shift = float(np.median(signed_ir_diff))
    ir_delta = np.abs(signed_ir_diff - global_ir_shift)
    diff = np.clip(ir_delta, 0, 255).astype(np.uint8)
    if state.depth_baseline is None:
        state.depth_baseline = depth_float.copy()
    depth_diff = cv2.absdiff(depth_float, state.depth_baseline)

    # Adapt to sensor noise, while preserving the command-line values as floors.
    ir_noise = float(np.median(np.abs(ir_delta - np.median(ir_delta))))
    ir_threshold = max(float(diff_threshold), (ir_noise * 4.5) + 3.0)
    ir_strong = ir_delta >= ir_threshold

    valid_depth = (depth_float > 0.01) & (state.depth_baseline > 0.01)
    valid_samples = depth_diff[valid_depth]
    depth_noise = float(np.median(valid_samples)) if valid_samples.size else 0.0
    depth_threshold = max(0.025, (diff_threshold / 255.0), (depth_noise * 5.0) + 0.008)
    depth_strong = valid_depth & (depth_diff >= depth_threshold)

    # Either sensor may see an object poorly. Keep strong single-sensor evidence,
    # plus weaker changes where IR and depth agree spatially.
    ir_weak = ir_delta >= (ir_threshold * 0.65)
    depth_weak = valid_depth & (depth_diff >= (depth_threshold * 0.65))
    combined_change = ir_strong | depth_strong | (ir_weak & depth_weak)
    combined_mask = np.where(combined_change, 255, 0).astype(np.uint8)

    change_mask = filter_change_mask(combined_mask, min_area, max_area, blur_kernel)
    if warmup:
        change_mask.fill(0)
        regions = []
    else:
        regions = detect_regions(change_mask, 8)
        # Keep the lead target on the same object when another region briefly
        # becomes larger. This prevents the orange box and trail from jumping.
        if state.tracked_center is not None and len(regions) > 1:
            tx, ty = state.tracked_center
            nearby = [
                (index, np.hypot(region.center[0] - tx, region.center[1] - ty))
                for index, region in enumerate(regions)
            ]
            best_index, best_distance = min(nearby, key=lambda item: item[1])
            previous_width = state.tracked_bbox[2] if state.tracked_bbox else 0
            previous_height = state.tracked_bbox[3] if state.tracked_bbox else 0
            association_radius = max(60.0, 1.5 * np.hypot(previous_width, previous_height))
            if best_distance <= association_radius:
                regions.insert(0, regions.pop(best_index))

    if regions:
        largest = regions[0].bbox
        x, y, width, height = largest
        region_roi = ir_view[y:y + height, x:x + width]
        region_depth_roi = depth_float[y:y + height, x:x + width]
        region_change_score = float(region_roi.mean()) if region_roi.size else 0.0
        region_depth_score = float(region_depth_roi.mean()) if region_depth_roi.size else 0.0
    else:
        region_change_score = 0.0
        region_depth_score = 0.0

    if warmup:
        cv2.accumulateWeighted(ir_float, state.baseline, baseline_alpha)
        cv2.accumulateWeighted(depth_float, state.depth_baseline, baseline_alpha)
    else:
        # Do not learn a moving object into the background. Static pixels still
        # adapt normally to gradual lighting and depth drift.
        static_mask = change_mask == 0
        state.baseline[static_mask] += baseline_alpha * (
            ir_float[static_mask] - state.baseline[static_mask]
        )
        state.depth_baseline[static_mask] += baseline_alpha * (
            depth_float[static_mask] - state.depth_baseline[static_mask]
        )
        if regions:
            lead = regions[0]
            if state.tracked_center is None:
                smoothed_x, smoothed_y = map(float, lead.center)
            else:
                smoothed_x = (state.tracked_center[0] * 0.65) + (lead.center[0] * 0.35)
                smoothed_y = (state.tracked_center[1] * 0.65) + (lead.center[1] * 0.35)
            state.tracked_center = (smoothed_x, smoothed_y)
            state.tracked_bbox = lead.bbox
            state.missed_frames = 0
            state.trail.append((round(smoothed_x), round(smoothed_y)))
        else:
            state.missed_frames += 1
            if state.missed_frames > 6:
                state.tracked_center = None
                state.tracked_bbox = None

    state.frames_seen += 1
    return diff, change_mask, regions, state.frames_seen <= warmup_frames, state, region_change_score, float(depth_diff.mean())


def _expand_and_square_bbox(x: int, y: int, width: int, height: int, frame_width: int, frame_height: int, padding: float = 0.35) -> tuple[int, int, int, int]:
    side = max(width, height)
    side = int(round(side * (1.0 + padding)))
    side = max(64, side)
    center_x = x + width // 2
    center_y = y + height // 2
    left = max(0, center_x - side // 2)
    top = max(0, center_y - side // 2)
    right = min(frame_width, left + side)
    bottom = min(frame_height, top + side)
    left = max(0, right - side)
    top = max(0, bottom - side)
    return left, top, right - left, bottom - top


def _crop_and_pad(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int], input_size: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_height, frame_width = frame_rgb.shape[:2]
    x, y, width, height = bbox
    x2 = min(frame_width, x + width)
    y2 = min(frame_height, y + height)
    crop = frame_rgb[y:y2, x:x2]

    crop_height, crop_width = crop.shape[:2]
    scale = min(input_size / float(crop_height), input_size / float(crop_width))
    resized_height = max(1, int(round(crop_height * scale)))
    resized_width = max(1, int(round(crop_width * scale)))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    pad_top = (input_size - resized_height) // 2
    pad_left = (input_size - resized_width) // 2
    padded[pad_top : pad_top + resized_height, pad_left : pad_left + resized_width] = resized
    return padded, (x, y, x2 - x, y2 - y)


def detect_pose(
    pose_model: Callable[[tf.Tensor], tf.Tensor],
    frame_bgr: np.ndarray,
    input_size: int,
    foreground_mask: np.ndarray | None = None,
) -> PoseDetection:
    frame_height, frame_width = frame_bgr.shape[:2]
    if foreground_mask is not None and np.count_nonzero(foreground_mask) > 0:
        contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        x, y, width, height = cv2.boundingRect(contour)
        crop_bbox = _expand_and_square_bbox(x, y, width, height, frame_width, frame_height)
    else:
        crop_bbox = (0, 0, frame_width, frame_height)

    image, crop_bbox = _crop_and_pad(frame_bgr, crop_bbox, input_size)

    image = tf.convert_to_tensor(image, dtype=tf.int32)
    image = tf.expand_dims(image, axis=0)

    keypoints = pose_model(image).numpy()[0, 0, :, :]
    scores = keypoints[:, 2]
    visible_keypoints = int(np.count_nonzero(scores >= POSE_VISIBLE_THRESHOLD))
    pose_score = float(scores.mean())
    head_visible_keypoints = int(np.count_nonzero(scores[list(POSE_HEAD_JOINTS)] >= POSE_VISIBLE_THRESHOLD))
    shoulder_visible_keypoints = int(np.count_nonzero(scores[list(POSE_SHOULDER_JOINTS)] >= POSE_VISIBLE_THRESHOLD))
    hip_visible_keypoints = int(np.count_nonzero(scores[list(POSE_HIP_JOINTS)] >= POSE_VISIBLE_THRESHOLD))
    torso_visible_keypoints = int(np.count_nonzero(scores[list(POSE_TORSO_JOINTS)] >= POSE_VISIBLE_THRESHOLD))
    torso_aspect_ratio = estimate_torso_aspect_ratio(keypoints, frame_bgr.shape[:2], input_size, crop_bbox)
    return PoseDetection(
        keypoints=keypoints,
        score=pose_score,
        visible_keypoints=visible_keypoints,
        head_visible_keypoints=head_visible_keypoints,
        shoulder_visible_keypoints=shoulder_visible_keypoints,
        hip_visible_keypoints=hip_visible_keypoints,
        torso_visible_keypoints=torso_visible_keypoints,
        torso_aspect_ratio=torso_aspect_ratio,
        crop_bbox=crop_bbox,
    )


def smooth_pose_detection(previous: PoseDetection | None, current: PoseDetection, alpha: float = 0.38) -> PoseDetection:
    if previous is None or previous.keypoints.shape != current.keypoints.shape:
        return current
    keypoints = (previous.keypoints * (1.0 - alpha)) + (current.keypoints * alpha)
    scores = keypoints[:, 2]
    return replace(
        current,
        keypoints=keypoints,
        score=float(scores.mean()),
        visible_keypoints=int(np.count_nonzero(scores >= POSE_VISIBLE_THRESHOLD)),
        head_visible_keypoints=int(np.count_nonzero(scores[list(POSE_HEAD_JOINTS)] >= POSE_VISIBLE_THRESHOLD)),
        shoulder_visible_keypoints=int(np.count_nonzero(scores[list(POSE_SHOULDER_JOINTS)] >= POSE_VISIBLE_THRESHOLD)),
        hip_visible_keypoints=int(np.count_nonzero(scores[list(POSE_HIP_JOINTS)] >= POSE_VISIBLE_THRESHOLD)),
        torso_visible_keypoints=int(np.count_nonzero(scores[list(POSE_TORSO_JOINTS)] >= POSE_VISIBLE_THRESHOLD)),
        torso_aspect_ratio=(previous.torso_aspect_ratio * (1.0 - alpha)) + (current.torso_aspect_ratio * alpha),
    )


def estimate_torso_aspect_ratio(keypoints: np.ndarray, frame_shape: tuple[int, int], input_size: int, crop_bbox: tuple[int, int, int, int]) -> float:
    _, _ = frame_shape
    crop_x, crop_y, crop_width, crop_height = crop_bbox
    scale = min(input_size / float(crop_height), input_size / float(crop_width))
    resized_height = crop_height * scale
    resized_width = crop_width * scale
    pad_top = (input_size - resized_height) / 2.0
    pad_left = (input_size - resized_width) / 2.0

    def to_frame(index: int) -> tuple[float, float] | None:
        if float(keypoints[index, 2]) < POSE_VISIBLE_THRESHOLD:
            return None
        y = ((float(keypoints[index, 0]) * input_size) - pad_top) / scale + crop_y
        x = ((float(keypoints[index, 1]) * input_size) - pad_left) / scale + crop_x
        return x, y

    shoulders = [to_frame(index) for index in POSE_SHOULDER_JOINTS]
    hips = [to_frame(index) for index in POSE_HIP_JOINTS]
    shoulders = [point for point in shoulders if point is not None]
    hips = [point for point in hips if point is not None]
    if len(shoulders) < 2 or len(hips) < 2:
        return 0.0

    shoulder_center_y = sum(point[1] for point in shoulders) / len(shoulders)
    hip_center_y = sum(point[1] for point in hips) / len(hips)
    shoulder_width = abs(shoulders[0][0] - shoulders[1][0])
    torso_height = max(1.0, hip_center_y - shoulder_center_y)
    torso_width = max(1.0, shoulder_width)
    return torso_height / torso_width


def classify_pose(detection: PoseDetection, frame_shape: tuple[int, int, int]) -> PoseGate:
    keypoints = detection.keypoints

    def visible(index: int) -> bool:
        return float(keypoints[index, 2]) >= POSE_VISIBLE_THRESHOLD

    head_visible = detection.head_visible_keypoints >= 1
    shoulders_visible = detection.shoulder_visible_keypoints >= 2
    hips_visible = detection.hip_visible_keypoints >= 2
    legs_visible = any(visible(index) for index in POSE_LEG_JOINTS)

    if not head_visible:
        return PoseGate(False, "no head")
    if not shoulders_visible:
        return PoseGate(False, "no shoulders")
    if not hips_visible:
        return PoseGate(False, "no hips")

    shoulder_points = [keypoints[index] for index in POSE_SHOULDER_JOINTS if visible(index)]
    hip_points = [keypoints[index] for index in POSE_HIP_JOINTS if visible(index)]
    head_points = [keypoints[index] for index in POSE_HEAD_JOINTS if visible(index)]
    shoulder_y = float(sum(point[0] for point in shoulder_points) / len(shoulder_points))
    hip_y = float(sum(point[0] for point in hip_points) / len(hip_points))
    head_y = float(min(point[0] for point in head_points))

    if not (head_y < shoulder_y < hip_y):
        return PoseGate(False, "bad vertical order")
    if detection.torso_aspect_ratio < 0.75:
        return PoseGate(False, "torso too squat")
    if detection.torso_aspect_ratio > 4.5:
        return PoseGate(False, "torso too tall")
    if detection.visible_keypoints < POSE_HUMAN_KEYPOINTS_THRESHOLD:
        return PoseGate(False, "too few joints")
    if detection.score < POSE_HUMAN_SCORE_THRESHOLD:
        return PoseGate(False, "low pose score")
    if not legs_visible and detection.torso_aspect_ratio < 1.2:
        return PoseGate(False, "no leg support")

    return PoseGate(True, "human")


def map_pose_keypoints_to_frame(
    keypoints: np.ndarray,
    frame_shape: tuple[int, int, int],
    input_size: int,
    crop_bbox: tuple[int, int, int, int],
) -> np.ndarray:
    crop_x, crop_y, crop_width, crop_height = crop_bbox
    scale = min(input_size / float(crop_height), input_size / float(crop_width))
    resized_height = crop_height * scale
    resized_width = crop_width * scale
    pad_top = (input_size - resized_height) / 2.0
    pad_left = (input_size - resized_width) / 2.0

    mapped = keypoints.copy()
    mapped[:, 0] = (((mapped[:, 0] * input_size) - pad_top) / scale) + crop_y
    mapped[:, 1] = (((mapped[:, 1] * input_size) - pad_left) / scale) + crop_x
    return mapped


def draw_pose_skeleton(
    frame: np.ndarray,
    detection: PoseDetection,
    input_size: int,
    score_threshold: float,
) -> np.ndarray:
    output = frame.copy()
    keypoints = map_pose_keypoints_to_frame(detection.keypoints, output.shape, input_size, detection.crop_bbox)
    head_center = None

    for start_index, end_index in POSE_CONNECTIONS:
        start_score = float(keypoints[start_index, 2])
        end_score = float(keypoints[end_index, 2])
        if start_score < score_threshold or end_score < score_threshold:
            continue
        start_point = (int(round(keypoints[start_index, 1])), int(round(keypoints[start_index, 0])))
        end_point = (int(round(keypoints[end_index, 1])), int(round(keypoints[end_index, 0])))
        cv2.line(output, start_point, end_point, (0, 255, 180), 2, cv2.LINE_AA)

    for index, keypoint in enumerate(keypoints):
        if float(keypoint[2]) < score_threshold:
            continue
        center = (int(round(keypoint[1])), int(round(keypoint[0])))
        if index in POSE_HEAD_JOINTS:
            head_center = center if head_center is None else ((head_center[0] + center[0]) // 2, (head_center[1] + center[1]) // 2)
            cv2.circle(output, center, 6, (0, 255, 255), -1, cv2.LINE_AA)
            label = POSE_KEYPOINT_NAMES[index]
            cv2.putText(
                output,
                label,
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        elif index in POSE_TORSO_JOINTS:
            cv2.circle(output, center, 5, (0, 160, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(output, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(output, center, 6, (0, 160, 255), 1, cv2.LINE_AA)

    if head_center is not None:
        cv2.circle(output, head_center, 18, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            output,
            f"head joints: {detection.head_visible_keypoints}/5",
            (12, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            output,
            "head joints: none",
            (12, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        output,
        f"pose score={detection.score:.2f} joints={detection.visible_keypoints} torso={detection.torso_visible_keypoints}/4",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def build_pose_panel(
    detection: PoseDetection,
    source_frame: np.ndarray,
    input_size: int,
    score_threshold: float,
    gate: PoseGate,
    source_label: str,
) -> np.ndarray:
    pose_view = draw_pose_skeleton(source_frame, detection, input_size, score_threshold)

    cv2.putText(
        pose_view,
        f"{source_label} Pose",
        (18, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        pose_view,
        f"head: {detection.head_visible_keypoints}/5 | shoulders: {detection.shoulder_visible_keypoints}/2 | hips: {detection.hip_visible_keypoints}/2",
        (18, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        pose_view,
        f"score: {detection.score:.2f} | aspect: {detection.torso_aspect_ratio:.2f} | {gate.reason}",
        (18, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return pose_view


COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus",
    8: "truck", 17: "cat", 18: "dog", 44: "bottle", 47: "cup",
    52: "banana", 53: "apple", 62: "chair", 63: "couch", 64: "plant",
    67: "table", 72: "tv", 73: "laptop", 77: "phone", 84: "book",
}


def make_model_message_panel(frame: np.ndarray, title: str, message: str) -> np.ndarray:
    output = frame.copy()
    shade = np.zeros_like(output)
    output = cv2.addWeighted(output, 0.35, shade, 0.65, 0)
    cv2.putText(output, title, (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(output, message, (18, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def classify_scene(scene_model: tf.keras.Model, frame_bgr: np.ndarray, device: str = "cpu") -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32)
    batch = tf.keras.applications.mobilenet_v2.preprocess_input(rgb[None, ...])
    with tf.device("/GPU:0" if device == "gpu" else "/CPU:0"):
        return scene_model(batch, training=False).numpy()


def draw_scene_panel(frame_bgr: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    top = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=5)[0]

    output = frame_bgr.copy()
    box_height = min(output.shape[0], 48 + (27 * len(top)))
    tint = output.copy()
    cv2.rectangle(tint, (8, 40), (min(output.shape[1] - 8, 390), box_height), (10, 10, 10), -1)
    output = cv2.addWeighted(output, 0.72, tint, 0.28, 0)
    for index, (_, label, score) in enumerate(top):
        clean_label = label.replace("_", " ")
        cv2.putText(output, f"{index + 1}. {clean_label}  {score * 100:.1f}%", (18, 68 + index * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 190) if index == 0 else (255, 255, 255), 2 if index == 0 else 1, cv2.LINE_AA)
    return output


def detect_objects(
    object_model: Callable[[tf.Tensor], dict[str, tf.Tensor]],
    frame_bgr: np.ndarray,
    score_threshold: float,
) -> list[ObjectTrack]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    outputs = object_model(tf.convert_to_tensor(rgb[None, ...], dtype=tf.uint8))
    boxes = outputs["detection_boxes"][0].numpy()
    scores = outputs["detection_scores"][0].numpy()
    classes = outputs["detection_classes"][0].numpy().astype(int)
    return [ObjectTrack(int(class_id), float(score), box.astype(np.float32)) for box, score, class_id in zip(boxes, scores, classes) if score >= score_threshold][:12]


def detect_yolo_objects(model: object, frame_bgr: np.ndarray, score_threshold: float, requested_device: str = "cpu") -> list[ObjectTrack]:
    if requested_device == "auto":
        device: int | str = 0 if torch is not None and torch.cuda.is_available() else "cpu"
    else:
        device = 0 if requested_device == "cuda" else "cpu"
    results = model.predict(frame_bgr, conf=score_threshold, imgsz=640, device=device, verbose=False)
    result = results[0]
    if result.boxes is None:
        return []
    tracks: list[ObjectTrack] = []
    names = result.names
    for box, score, class_id in zip(
        result.boxes.xyxyn.detach().cpu().numpy(),
        result.boxes.conf.detach().cpu().numpy(),
        result.boxes.cls.detach().cpu().numpy().astype(int),
    ):
        x1, y1, x2, y2 = box
        normalized_yxyx = np.array([y1, x1, y2, x2], dtype=np.float32)
        tracks.append(ObjectTrack(int(class_id), float(score), normalized_yxyx, label=str(names[int(class_id)])))
    return tracks[:12]


def _bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    y1, x1 = np.maximum(first[:2], second[:2])
    y2, x2 = np.minimum(first[2:], second[2:])
    intersection = max(0.0, float(y2 - y1)) * max(0.0, float(x2 - x1))
    first_area = max(0.0, float(first[2] - first[0])) * max(0.0, float(first[3] - first[1]))
    second_area = max(0.0, float(second[2] - second[0])) * max(0.0, float(second[3] - second[1]))
    return intersection / max(1e-6, first_area + second_area - intersection)


def update_object_tracks(previous: list[ObjectTrack], detected: list[ObjectTrack], alpha: float = 0.42) -> list[ObjectTrack]:
    remaining = list(range(len(previous)))
    updated: list[ObjectTrack] = []
    for detection in detected:
        candidates = [index for index in remaining if previous[index].class_id == detection.class_id]
        best = max(candidates, key=lambda index: _bbox_iou(previous[index].bbox, detection.bbox), default=None)
        if best is not None and _bbox_iou(previous[best].bbox, detection.bbox) >= 0.15:
            old = previous[best]
            if old.distance_m is not None and detection.distance_m is not None:
                distance_m = old.distance_m * 0.65 + detection.distance_m * 0.35
            else:
                distance_m = detection.distance_m if detection.distance_m is not None else old.distance_m
            updated.append(ObjectTrack(detection.class_id, old.score * (1.0 - alpha) + detection.score * alpha, old.bbox * (1.0 - alpha) + detection.bbox * alpha, distance_m=distance_m, label=detection.label or old.label))
            remaining.remove(best)
        else:
            updated.append(detection)

    # Preserve a briefly missed object to prevent one bad inference from making
    # its box flash off. Confidence fades while the track is coasting.
    for index in remaining:
        old = previous[index]
        if old.missed_cycles < 2:
            updated.append(ObjectTrack(old.class_id, old.score * 0.82, old.bbox.copy(), old.missed_cycles + 1, old.distance_m, old.label))
    return sorted(updated, key=lambda track: track.score, reverse=True)[:12]


def attach_kinect_depth(tracks: list[ObjectTrack], depth_feature: np.ndarray, depth_clip: int) -> list[ObjectTrack]:
    height, width = depth_feature.shape[:2]
    enriched: list[ObjectTrack] = []
    for track in tracks:
        y1, x1, y2, x2 = track.bbox
        # Use the central 60% of the detection. Box edges contain considerably
        # more background and are the main source of jumping distance readings.
        x_margin = (x2 - x1) * 0.20
        y_margin = (y2 - y1) * 0.20
        left = int(np.clip((x1 + x_margin) * width, 0, width - 1))
        right = int(np.clip((x2 - x_margin) * width, left + 1, width))
        top = int(np.clip((y1 + y_margin) * height, 0, height - 1))
        bottom = int(np.clip((y2 - y_margin) * height, top + 1, height))
        roi = depth_feature[top:bottom, left:right]
        valid = roi[(roi > 0.01) & (roi <= 1.0)]
        distance_m = None
        if valid.size >= 20:
            distance_m = float(np.median(valid)) * float(depth_clip) / 1000.0
        enriched.append(replace(track, distance_m=distance_m))
    return enriched


def draw_object_panel(frame_bgr: np.ndarray, tracks: list[ObjectTrack]) -> np.ndarray:
    output = frame_bgr.copy()
    height, width = output.shape[:2]
    for track in tracks:
        box, score, class_id = track.bbox, track.score, track.class_id
        y1, x1, y2, x2 = box
        left, top = int(x1 * width), int(y1 * height)
        right, bottom = int(x2 * width), int(y2 * height)
        color = (0, 165, 255) if class_id == 1 else (0, 235, 120)
        label = track.label or COCO_LABELS.get(class_id, f"class {class_id}")
        distance = f" | {track.distance_m:.2f} m" if track.distance_m is not None else ""
        cv2.rectangle(output, (left, top), (right, bottom), color, 2, cv2.LINE_AA)
        cv2.putText(output, f"{label} {score * 100:.0f}%{distance}", (left, max(48, top - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

    cv2.putText(output, f"SSD tracked: {len(tracks)}", (12, output.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def update_console_state(
    models: VisionModels,
    fps: float,
    fused_confidence: np.ndarray,
    fast: FastMotionStats,
) -> None:
    motion_level = float(np.percentile(fused_confidence, 95.0)) if fused_confidence.size else 0.0
    models.motion_history.append(motion_level)
    models.speed_history.append(fast.speed_p90)
    models.fps_history.append(fps)
    for key in list(models.event_cooldowns):
        models.event_cooldowns[key] -= 1
        if models.event_cooldowns[key] <= 0:
            del models.event_cooldowns[key]

    def emit(key: str, message: str, cooldown: int = 45) -> None:
        if key not in models.event_cooldowns:
            models.events.appendleft(f"{time.strftime('%H:%M:%S')}  {message}")
            models.event_cooldowns[key] = cooldown

    labels = {track.label or COCO_LABELS.get(track.class_id, f"class {track.class_id}") for track in models.object_tracks}
    for label in sorted(labels - models.previous_object_labels):
        emit(f"object:{label}", f"OBJECT  {label}", 30)
    models.previous_object_labels = labels
    if fast.speed_p90 >= 12.0:
        emit("fast", f"FAST MOTION  {fast.speed_p90:.1f} px/frame", 35)
    if motion_level >= 0.65:
        emit("heat", f"HIGH FUSED HEAT  {motion_level * 100:.0f}%", 45)
    near = [track for track in models.object_tracks if track.distance_m is not None and track.distance_m < 1.0]
    if near:
        emit("near", f"NEAR OBJECT  {min(track.distance_m for track in near):.2f} m", 45)


def _draw_history_graph(
    panel: np.ndarray,
    values: deque[float],
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    scale_max: float,
) -> None:
    x, y, width, height = box
    cv2.rectangle(panel, (x, y), (x + width, y + height), (30, 34, 38), 1)
    cv2.putText(panel, label, (x + 8, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 200, 210), 1, cv2.LINE_AA)
    points = list(values)
    if len(points) >= 2:
        plot_top = y + 27
        plot_height = max(1, height - 34)
        coords = []
        for index, value in enumerate(points):
            px = x + int(index * (width - 2) / max(1, len(points) - 1)) + 1
            normalized = np.clip(value / max(1e-6, scale_max), 0.0, 1.0)
            py = plot_top + int((1.0 - normalized) * plot_height)
            coords.append((px, py))
        cv2.polylines(panel, [np.array(coords, np.int32)], False, color, 2, cv2.LINE_AA)
    latest = points[-1] if points else 0.0
    cv2.putText(panel, f"{latest:.1f}", (x + width - 66, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)


def build_fusion_console(
    models: VisionModels,
    fast: FastMotionStats,
    heatmap_mode: str,
    ai_mode: str,
    width: int = 640,
    height: int = 960,
) -> np.ndarray:
    panel = np.full((height, width, 3), (15, 18, 22), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (55, 65, 75), 2)
    cv2.putText(panel, "SENSOR FUSION CONSOLE", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, time.strftime("%Y-%m-%d  %H:%M:%S"), (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 210, 255), 1, cv2.LINE_AA)

    fps = models.fps_history[-1] if models.fps_history else 0.0
    motion = models.motion_history[-1] * 100.0 if models.motion_history else 0.0
    summary = (
        ("FPS", f"{fps:.1f}", (90, 255, 150)),
        ("FUSED P95", f"{motion:.0f}%", (255, 100, 220)),
        ("DOT P90", f"{fast.speed_p90:.1f}", (255, 255, 0)),
        ("OBJECTS", str(len(models.object_tracks)), (0, 210, 255)),
    )
    for index, (label, value, color) in enumerate(summary):
        left = 22 + index * 151
        cv2.rectangle(panel, (left, 92), (left + 136, 160), (25, 29, 34), -1)
        cv2.putText(panel, label, (left + 9, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (155, 165, 175), 1, cv2.LINE_AA)
        cv2.putText(panel, value, (left + 9, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

    _draw_history_graph(panel, models.motion_history, (22, 184, 596, 105), "FUSED MOTION CONFIDENCE", (255, 80, 210), 1.0)
    _draw_history_graph(panel, models.speed_history, (22, 304, 596, 105), "FAST MOTION  PX/FRAME", (255, 255, 0), 20.0)
    _draw_history_graph(panel, models.fps_history, (22, 424, 596, 105), "FRAME RATE", (80, 255, 130), 30.0)

    cv2.putText(panel, "TRACKED OBJECTS", (24, 566), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    if not models.object_tracks:
        cv2.putText(panel, "No active YOLO tracks", (30, 598), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (125, 135, 145), 1, cv2.LINE_AA)
    for index, track in enumerate(models.object_tracks[:5]):
        label = track.label or COCO_LABELS.get(track.class_id, f"class {track.class_id}")
        distance = f"  {track.distance_m:.2f} m" if track.distance_m is not None else ""
        cv2.putText(panel, f"{index + 1:02d}  {label:<14} {track.score * 100:4.0f}%{distance}", (30, 600 + index * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)

    cv2.putText(panel, "EVENT STREAM", (24, 752), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(panel, (22, 766), (618, 766), (55, 65, 75), 1)
    for index, event in enumerate(list(models.events)[:6]):
        cv2.putText(panel, event, (30, 794 + index * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 215, 225), 1, cv2.LINE_AA)

    cv2.putText(panel, f"HEAT {heatmap_mode.upper()}  |  AI {ai_mode.upper()}  |  H SWITCH  |  Q QUIT", (24, height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 200, 255), 1, cv2.LINE_AA)
    return panel


def build_dashboard(
    ir_display: np.ndarray,
    depth_display: np.ndarray,
    heatmap_display: np.ndarray,
    pose_display: np.ndarray,
    screen_width: int,
    screen_height: int,
    extra_scale: float,
    status_lines: list[str],
    bottom_right_title: str = "Pose Skeleton",
    top_left_title: str = "Native IR",
    top_right_title: str = "Depth",
    bottom_left_title: str = "Tensor Heatmap",
    side_panel: np.ndarray | None = None,
) -> np.ndarray:
    top_left = annotate_panel(ir_display, top_left_title)
    top_right = annotate_panel(depth_display, top_right_title)
    bottom_left = annotate_panel(heatmap_display, bottom_left_title)
    bottom_right = annotate_panel(pose_display, bottom_right_title)

    top_row = np.concatenate([top_left, top_right], axis=1)
    bottom_row = np.concatenate([bottom_left, bottom_right], axis=1)
    dashboard = np.concatenate([top_row, bottom_row], axis=0)
    if side_panel is not None:
        side_panel = cv2.resize(side_panel, (ir_display.shape[1], dashboard.shape[0]), interpolation=cv2.INTER_AREA)
        dashboard = np.concatenate([dashboard, side_panel], axis=1)

    if side_panel is None:
        status_width = 380
        status_height = 24 + (18 * len(status_lines))
        status_x1 = max(0, dashboard.shape[1] - status_width)
        status_y1 = max(0, dashboard.shape[0] - (status_height + 18))
        status_x2 = dashboard.shape[1] - 20
        status_y2 = dashboard.shape[0] - 20
        cv2.rectangle(dashboard, (status_x1, status_y1), (status_x2, status_y2), (16, 16, 16), thickness=-1)

        for index, line in enumerate(status_lines):
            cv2.putText(
                dashboard,
                line,
                (status_x1 + 12, status_y1 + 24 + (18 * index)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    if screen_width > 0 and screen_height > 0:
        scale_x = screen_width / float(dashboard.shape[1])
        scale_y = screen_height / float(dashboard.shape[0])
        scale = min(scale_x, scale_y)
        dashboard = cv2.resize(dashboard, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)
        offset_x = max(0, (screen_width - dashboard.shape[1]) // 2)
        offset_y = max(0, (screen_height - dashboard.shape[0]) // 2)
        canvas[offset_y:offset_y + dashboard.shape[0], offset_x:offset_x + dashboard.shape[1]] = dashboard
        dashboard = canvas

    return scale_display(dashboard, extra_scale)


def render_frame(
    packet: FramePacket,
    args: argparse.Namespace,
    fps: float,
    motion_state: MotionState,
    models: VisionModels,
    rgb_frame: np.ndarray | None,
) -> tuple[np.ndarray, MotionMetrics, MotionState]:
    tensor_packet = build_tensor_packet(packet, args.depth_clip)
    ir_display = make_ir_display(tensor_packet.ir_feature, args.dot_threshold, args.dot_dilate)
    depth_display = make_depth_display(tensor_packet.depth_feature)

    diff, change_mask, regions, warmup, motion_state, region_change_score, depth_change_score = update_motion_state(
        motion_state,
        tensor_packet.ir_feature,
        tensor_packet.depth_feature,
        args.baseline_alpha,
        args.warmup_frames,
        args.diff_threshold,
        args.min_area,
        args.max_area,
        args.blur_kernel,
    )

    raw_ir = packet.ir_frame[IR_CROP_TOP:IR_CROP_BOTTOM].astype(np.uint8, copy=False)
    fused_confidence, motion_state = update_fused_heatmap(
        motion_state,
        raw_ir,
        tensor_packet.depth_feature,
        args.warmup_frames,
    )
    if args.heatmap_mode == "fused":
        # Confidence remains linear internally. Gain and gamma are display-only,
        # making subtle real motion visible without relearning sensor noise.
        heatmap_source = np.power(
            np.clip(fused_confidence * max(0.1, args.heatmap_gain), 0.0, 1.0),
            0.62,
        )
        heatmap_detail_source = np.clip(fused_confidence * 255.0, 0, 255).astype(np.uint8)
    else:
        heatmap_source = diff.astype(np.float32) / 255.0
        heatmap_detail_source = diff
    heatmap_display = make_heatmap(heatmap_source)
    if args.heatmap_details:
        detail_label = "fused confidence" if args.heatmap_mode == "fused" else "raw heat"
        heatmap_display = add_heatmap_details(heatmap_display, heatmap_detail_source, detail_label)
    fast_motion_display, models.previous_raw_ir, fast_motion_stats = build_fast_motion_panel(
        raw_ir,
        ir_display,
        models.previous_raw_ir,
    )
    vision_source = rgb_frame if rgb_frame is not None else ir_display
    vision_source = cv2.resize(vision_source, (ir_display.shape[1], ir_display.shape[0]), interpolation=cv2.INTER_AREA)

    # The three neural networks are expensive. In staggered mode only one runs
    # per camera frame; the most recent outputs from the other two stay visible.
    # This keeps all panels useful without making one frame wait for all models.
    model_slot = models.frame_number % 2
    run_pose = args.ai_mode == "full" or model_slot == 0
    run_objects = args.ai_mode == "full" or model_slot == 1

    if run_pose and models.pose is not None:
        try:
            pose_detection = detect_pose(models.pose, vision_source, args.pose_input_size)
            pose_detection = smooth_pose_detection(models.pose_detection, pose_detection)
            models.pose_detection = pose_detection
            pose_gate = classify_pose(pose_detection, vision_source.shape)
            models.pose_panel = build_pose_panel(
                pose_detection,
                vision_source,
                args.pose_input_size,
                POSE_VISIBLE_THRESHOLD,
                pose_gate,
                "RGB" if rgb_frame is not None else "IR fallback",
            )
        except Exception as exc:
            models.pose_panel = make_model_message_panel(vision_source, "Pose model error", str(exc)[:70])
            models.pose = None
    elif models.pose is None and models.pose_panel is None:
        models.pose_panel = make_model_message_panel(vision_source, "Pose unavailable", "MoveNet could not be loaded")

    if run_objects and (models.yolo_objects is not None or models.objects is not None):
        try:
            if models.yolo_objects is not None:
                detections = detect_yolo_objects(models.yolo_objects, vision_source, args.object_score_threshold, args.yolo_device)
            else:
                detections = detect_objects(models.objects, vision_source, args.object_score_threshold)
            if rgb_frame is None:
                detections = attach_kinect_depth(detections, tensor_packet.depth_feature, args.depth_clip)
            models.object_tracks = update_object_tracks(models.object_tracks, detections)
            models.object_panel = draw_object_panel(vision_source, models.object_tracks)
        except Exception as exc:
            models.object_panel = make_model_message_panel(vision_source, "Object model error", str(exc)[:70])
            models.yolo_objects = None
            models.objects = None
    elif models.yolo_objects is None and models.objects is None and models.object_panel is None:
        models.object_panel = make_model_message_panel(vision_source, "Objects unavailable", "YOLO and SSD could not be loaded")

    pose_display = models.pose_panel if models.pose_panel is not None else make_model_message_panel(vision_source, "Pose warming up", "First result on the next AI cycle")
    object_display = models.object_panel if models.object_panel is not None else make_model_message_panel(vision_source, "Objects warming up", "First result on the next AI cycle")
    models.frame_number += 1

    largest_region = regions[0] if regions else None
    metrics = MotionMetrics(
        fps=fps,
        warmup=bool(warmup),
        change_pixels=int(np.count_nonzero(change_mask)),
        region_count=len(regions),
        largest_region_area=float(largest_region.area) if largest_region else 0.0,
        largest_region_center=largest_region.center if largest_region else None,
        change_score=float(diff.mean()),
        depth_change_score=float(depth_change_score),
    )
    update_console_state(models, fps, fused_confidence, fast_motion_stats)
    fusion_console = build_fusion_console(
        models,
        fast_motion_stats,
        args.heatmap_mode,
        args.ai_mode,
    )

    composite = build_dashboard(
        pose_display,
        fast_motion_display,
        heatmap_display,
        object_display,
        args.screen_width,
        args.screen_height,
        args.scale,
        [
            f"fps: {metrics.fps:.1f} | changes: {metrics.change_pixels}",
            f"regions: {metrics.region_count} | largest area: {metrics.largest_region_area:.0f}",
            f"IR diff: {metrics.change_score:.1f} | depth diff: {metrics.depth_change_score:.3f}",
            f"AI mode: {args.ai_mode} | objects: {'YOLO26' if models.yolo_objects is not None else 'SSD'}",
            f"heatmap: {args.heatmap_mode} | h switch",
            f"fused gain: {args.heatmap_gain:.1f}",
        ],
        bottom_right_title="YOLO26 Object Detection" if models.yolo_objects is not None else "SSD Object Detection",
        top_left_title="MoveNet Pose",
        top_right_title="Fast Motion / IR Dot Flow",
        bottom_left_title="Fused IR + Depth Heatmap" if args.heatmap_mode == "fused" else "Classic IR Heatmap",
        side_panel=fusion_console,
    )
    return composite, metrics, motion_state


def main() -> int:
    args = parse_args()
    if args.tf_device == "gpu":
        try:
            require_gpu()
            configure_xla_cuda()
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    viewer = FreenectSync()
    motion_state = MotionState()
    rgb_capture = build_rgb_capture(args.rgb_device, args.rgb_width, args.rgb_height)
    if rgb_capture is None and args.rgb_device.lower() not in {"none", "off", "false"}:
        print(
            f"RGB camera {args.rgb_device!r} not available; AI panels use Kinect IR fallback.",
            file=sys.stderr,
        )
    models = VisionModels()

    print("Loading MoveNet pose model...")
    try:
        models.pose = build_pose_model(args.pose_model_url, args.tf_device)
    except Exception as exc:
        print(f"MoveNet unavailable: {exc}", file=sys.stderr)
    if args.object_engine == "yolo":
        print(f"Loading YOLO object model {args.yolo_model}...")
        try:
            models.yolo_objects = build_yolo_object_model(args.yolo_model)
        except Exception as exc:
            print(f"YOLO unavailable: {exc}; falling back to SSD.", file=sys.stderr)
    if models.yolo_objects is None:
        print("Loading SSD object model...")
        try:
            models.objects = build_object_model(args.object_model_url)
        except Exception as exc:
            print(f"SSD unavailable: {exc}", file=sys.stderr)
    last_time = time.perf_counter()
    fps = 0.0
    window_name = "Kinect Motion Runner"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            packet = viewer.get_packet()
            current_time = time.perf_counter()
            delta = current_time - last_time
            if delta > 0:
                fps = 1.0 / delta
            last_time = current_time

            rgb_frame = read_rgb_frame(rgb_capture)
            composite, _, motion_state = render_frame(packet, args, fps, motion_state, models, rgb_frame)

            cv2.imshow(window_name, composite)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                args.heatmap_mode = "classic" if args.heatmap_mode == "fused" else "fused"
                print(f"Heatmap mode: {args.heatmap_mode}")
    finally:
        if rgb_capture is not None:
            rgb_capture.release()
        viewer.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
