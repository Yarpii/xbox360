#!/usr/bin/env python3

import argparse
from collections import deque
import sys
import time

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show the Kinect IR dot field, with optional grid and tracker overlays."
    )
    parser.add_argument("--device", default="/dev/video0", help="Video device path")
    parser.add_argument(
        "--mode",
        choices=("dots", "grid", "tracker"),
        default="tracker",
        help="Display mode: dots only, dots with grid, or dots with tracker overlay",
    )
    parser.add_argument("--rows", type=int, default=6, help="Number of grid rows")
    parser.add_argument("--cols", type=int, default=8, help="Number of grid columns")
    parser.add_argument(
        "--cell-threshold",
        type=float,
        default=0.015,
        help="Minimum changed-pixel ratio inside a cell to mark it active",
    )
    parser.add_argument(
        "--ir-threshold",
        type=int,
        default=215,
        help="Brightness threshold used to visualize the IR dot field",
    )
    parser.add_argument(
        "--diff-threshold",
        type=int,
        default=28,
        help="Minimum per-pixel IR difference from baseline to count as change",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=40,
        help="Ignore very small changed regions before cell analysis",
    )
    parser.add_argument(
        "--max-area",
        type=int,
        default=20000,
        help="Ignore implausibly large regions to keep the dot-change view stable",
    )
    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=5,
        help="Gaussian blur kernel size, must be odd",
    )
    parser.add_argument(
        "--baseline-alpha",
        type=float,
        default=0.03,
        help="How quickly the IR baseline adapts to a stable scene",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=30,
        help="Frames to spend building the baseline before triggering cells",
    )
    parser.add_argument(
        "--dot-scale",
        type=int,
        default=3,
        help="Integer scale factor for the dots window",
    )
    parser.add_argument(
        "--overlay-scale",
        type=int,
        default=2,
        help="Integer scale factor for the main overlay window",
    )
    parser.add_argument(
        "--dot-dilate",
        type=int,
        default=2,
        help="How strongly to enlarge detected IR dots for visibility",
    )
    parser.add_argument(
        "--dot-gain",
        type=float,
        default=1.8,
        help="Brightness gain applied to the IR view before drawing red dots",
    )
    parser.add_argument(
        "--adaptive-threshold-offset",
        type=int,
        default=10,
        help="Extra brightness offset above the 98th percentile when extracting dots",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=32,
        help="How many center points to keep for the walking trail",
    )
    parser.add_argument(
        "--max-regions",
        type=int,
        default=4,
        help="Maximum number of detected regions to draw",
    )
    parser.add_argument(
        "--line-orientation",
        choices=("vertical", "horizontal"),
        default="vertical",
        help="Orientation of the virtual crossing line",
    )
    parser.add_argument(
        "--line-position",
        type=float,
        default=0.5,
        help="Relative position of the virtual line from 0.0 to 1.0",
    )
    parser.add_argument(
        "--crossing-margin",
        type=int,
        default=18,
        help="Minimum centroid displacement around the line before counting a crossing",
    )
    return parser.parse_args()


def build_capture(device: str) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture = cv2.VideoCapture(device)
    return capture


def active_grid_cells(mask: np.ndarray, rows: int, cols: int, threshold: float) -> list[tuple[int, int]]:
    height, width = mask.shape
    cell_height = height // rows
    cell_width = width // cols
    active: list[tuple[int, int]] = []

    for row in range(rows):
        top = row * cell_height
        bottom = height if row == rows - 1 else (row + 1) * cell_height
        for col in range(cols):
            left = col * cell_width
            right = width if col == cols - 1 else (col + 1) * cell_width
            cell = mask[top:bottom, left:right]
            changed_ratio = float(np.count_nonzero(cell)) / float(cell.size)
            if changed_ratio >= threshold:
                active.append((row, col))

    return active


def draw_grid(frame: np.ndarray, rows: int, cols: int, active: list[tuple[int, int]]) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    cell_height = height // rows
    cell_width = width // cols
    active_set = set(active)

    for row in range(rows):
        top = row * cell_height
        bottom = height if row == rows - 1 else (row + 1) * cell_height
        for col in range(cols):
            left = col * cell_width
            right = width if col == cols - 1 else (col + 1) * cell_width
            color = (0, 0, 255) if (row, col) in active_set else (0, 220, 0)
            thickness = 2 if (row, col) in active_set else 1
            cv2.rectangle(output, (left, top), (right, bottom), color, thickness)
            cv2.putText(
                output,
                f"{row},{col}",
                (left + 8, top + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    return output


def extract_ir_frame(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return np.max(frame, axis=2).astype(np.uint8)


def filter_change_mask(
    mask: np.ndarray,
    min_area: int,
    max_area: int,
    blur_kernel: int,
) -> np.ndarray:
    kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    blurred = cv2.GaussianBlur(mask, (kernel, kernel), 0)
    _, thresholded = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(thresholded)

    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            cv2.drawContours(filtered, [contour], -1, 255, thickness=cv2.FILLED)

    return filtered


def detect_regions(mask: np.ndarray, max_regions: int) -> list[dict[str, tuple[int, int] | tuple[int, int, int, int] | float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[dict[str, tuple[int, int] | tuple[int, int, int, int] | float]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        center = (x + width // 2, y + height // 2)
        regions.append(
            {
                "area": area,
                "bbox": (x, y, width, height),
                "center": center,
            }
        )

    regions.sort(key=lambda region: float(region["area"]), reverse=True)
    return regions[:max_regions]


def draw_pseudo_skeleton(frame: np.ndarray, bbox: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x, y, width, height = bbox
    head_radius = max(6, min(width, height) // 8)
    head_center = (x + width // 2, y + head_radius + 4)
    neck = (head_center[0], y + max(14, height // 4))
    hip = (head_center[0], y + int(height * 0.7))
    left_hand = (x + width // 4, y + int(height * 0.42))
    right_hand = (x + (3 * width) // 4, y + int(height * 0.42))
    left_foot = (x + width // 3, y + height)
    right_foot = (x + (2 * width) // 3, y + height)

    cv2.circle(frame, head_center, head_radius, color, 2)
    cv2.line(frame, neck, hip, color, 2)
    cv2.line(frame, neck, left_hand, color, 2)
    cv2.line(frame, neck, right_hand, color, 2)
    cv2.line(frame, hip, left_foot, color, 2)
    cv2.line(frame, hip, right_foot, color, 2)


def draw_tracking_overlay(
    frame: np.ndarray,
    regions: list[dict[str, tuple[int, int] | tuple[int, int, int, int] | float]],
    trail: deque[tuple[int, int]],
) -> np.ndarray:
    output = frame.copy()

    for index, region in enumerate(regions, start=1):
        x, y, width, height = region["bbox"]
        center_x, center_y = region["center"]
        area = int(region["area"])
        color = (0, 140, 255) if index == 1 else (255, 180, 0)
        cv2.rectangle(output, (x, y), (x + width, y + height), color, 2)
        cv2.circle(output, (center_x, center_y), 5, color, -1)
        cv2.putText(
            output,
            f"target {index} area={area}",
            (x, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        if index == 1:
            draw_pseudo_skeleton(output, (x, y, width, height), (255, 255, 0))

    trail_points = list(trail)
    for idx in range(1, len(trail_points)):
        intensity = int(255 * (idx / len(trail_points)))
        cv2.line(output, trail_points[idx - 1], trail_points[idx], (intensity, 0, 255 - intensity), 2)

    return output


def line_axis_value(center: tuple[int, int], orientation: str) -> int:
    return center[0] if orientation == "vertical" else center[1]


def compute_line_value(frame_shape: tuple[int, int, int], orientation: str, position: float) -> int:
    height, width = frame_shape[:2]
    clamped = min(1.0, max(0.0, position))
    span = width if orientation == "vertical" else height
    return int(span * clamped)


def update_crossing_counts(
    trail: deque[tuple[int, int]],
    orientation: str,
    line_value: int,
    margin: int,
    counts: dict[str, int],
    last_direction: str | None,
) -> str | None:
    if len(trail) < 2:
        return last_direction

    previous = line_axis_value(trail[-2], orientation)
    current = line_axis_value(trail[-1], orientation)

    crossed_forward = previous < line_value - margin and current >= line_value + margin
    crossed_backward = previous > line_value + margin and current <= line_value - margin

    if orientation == "vertical":
        forward_label = "left_to_right"
        backward_label = "right_to_left"
    else:
        forward_label = "top_to_bottom"
        backward_label = "bottom_to_top"

    if crossed_forward and last_direction != forward_label:
        counts[forward_label] += 1
        return forward_label
    if crossed_backward and last_direction != backward_label:
        counts[backward_label] += 1
        return backward_label

    axis_distance = abs(current - line_value)
    if axis_distance > margin * 2:
        return None

    return last_direction


def draw_crossing_line(
    frame: np.ndarray,
    orientation: str,
    line_value: int,
    counts: dict[str, int],
    last_direction: str | None,
) -> None:
    height, width = frame.shape[:2]
    color = (255, 0, 200)

    if orientation == "vertical":
        cv2.line(frame, (line_value, 0), (line_value, height), color, 2)
        label = f"L->R {counts['left_to_right']} | R->L {counts['right_to_left']}"
    else:
        cv2.line(frame, (0, line_value), (width, line_value), color, 2)
        label = f"T->B {counts['top_to_bottom']} | B->T {counts['bottom_to_top']}"

    cv2.putText(
        frame,
        label,
        (12, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    if last_direction:
        cv2.putText(
            frame,
            f"last cross: {last_direction}",
            (12, 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def prepare_ir_visuals(
    frame: np.ndarray,
    baseline: np.ndarray | None,
    args: argparse.Namespace,
    clahe: cv2.CLAHE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    ir_frame = extract_ir_frame(frame)
    enhanced = clahe.apply(ir_frame)
    percentile_threshold = int(np.percentile(enhanced, 98)) + args.adaptive_threshold_offset
    dot_threshold = max(args.ir_threshold, min(255, percentile_threshold))
    _, dot_mask = cv2.threshold(enhanced, dot_threshold, 255, cv2.THRESH_BINARY)
    if args.dot_dilate > 0:
        kernel_size = max(1, args.dot_dilate * 2 + 1)
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        dot_mask = cv2.dilate(dot_mask, kernel, iterations=1)

    if baseline is None:
        return enhanced, dot_mask, np.zeros_like(enhanced), None

    baseline_u8 = cv2.convertScaleAbs(baseline)
    diff = cv2.absdiff(enhanced, baseline_u8)
    _, raw_change_mask = cv2.threshold(diff, args.diff_threshold, 255, cv2.THRESH_BINARY)
    change_mask = filter_change_mask(raw_change_mask, args.min_area, args.max_area, args.blur_kernel)
    return enhanced, dot_mask, change_mask, baseline_u8


def scale_display(image: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return image

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )


def build_dot_display(ir_view: np.ndarray, dot_mask: np.ndarray, dot_scale: int, dot_gain: float) -> np.ndarray:
    boosted = cv2.convertScaleAbs(ir_view, alpha=dot_gain, beta=0)
    dots_bgr = np.zeros((ir_view.shape[0], ir_view.shape[1], 3), dtype=np.uint8)
    dots_bgr[..., 2] = boosted
    dots_bgr[..., 1] = (boosted * 0.18).astype(np.uint8)
    dots_bgr[dot_mask == 0] = (0, 0, 0)
    dots_bgr[dot_mask > 0, 2] = np.maximum(dots_bgr[dot_mask > 0, 2], 240)
    dots_bgr[dot_mask > 0, 1] = np.maximum(dots_bgr[dot_mask > 0, 1], 32)

    return scale_display(dots_bgr, dot_scale)


def main() -> int:
    args = parse_args()
    capture = build_capture(args.device)
    if not capture.isOpened():
        print(f"Could not open camera device: {args.device}", file=sys.stderr)
        return 1

    frame_count = 0
    fps_started_at = time.monotonic()
    fps_value = 0.0
    processed_frames = 0
    baseline: np.ndarray | None = None
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    trail: deque[tuple[int, int]] = deque(maxlen=args.trail_length)
    crossing_counts = {
        "left_to_right": 0,
        "right_to_left": 0,
        "top_to_bottom": 0,
        "bottom_to_top": 0,
    }
    last_crossing_direction: str | None = None

    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            print("Camera frame read failed.", file=sys.stderr)
            break

        frame_count += 1
        elapsed = time.monotonic() - fps_started_at
        if elapsed >= 1.0:
            fps_value = frame_count / elapsed
            frame_count = 0
            fps_started_at = time.monotonic()

        ir_view, dot_mask, change_mask, baseline_view = prepare_ir_visuals(frame, baseline, args, clahe)
        ir_float = ir_view.astype(np.float32)
        if baseline is None:
            baseline = ir_float.copy()
        else:
            cv2.accumulateWeighted(ir_float, baseline, args.baseline_alpha)

        processed_frames += 1
        active = []
        regions: list[dict[str, tuple[int, int] | tuple[int, int, int, int] | float]] = []
        tracking_enabled = args.mode in {"grid", "tracker"}
        if tracking_enabled and processed_frames > args.warmup_frames:
            active = active_grid_cells(change_mask, args.rows, args.cols, args.cell_threshold)
            regions = detect_regions(change_mask, args.max_regions)
            if regions:
                trail.append(regions[0]["center"])
                line_value = compute_line_value(frame.shape, args.line_orientation, args.line_position)
                last_crossing_direction = update_crossing_counts(
                    trail,
                    args.line_orientation,
                    line_value,
                    args.crossing_margin,
                    crossing_counts,
                    last_crossing_direction,
                )

        dot_display = build_dot_display(ir_view, dot_mask, args.dot_scale, args.dot_gain)

        if args.mode == "dots":
            cv2.putText(
                dot_display,
                "dots view | q quit",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Kinect IR Dots", dot_display)
        else:
            overlay = build_dot_display(ir_view, dot_mask, 1, args.dot_gain)
            overlay = draw_grid(overlay, args.rows, args.cols, active)
            if args.mode == "tracker":
                overlay = draw_tracking_overlay(overlay, regions, trail)
                draw_crossing_line(
                    overlay,
                    args.line_orientation,
                    compute_line_value(overlay.shape, args.line_orientation, args.line_position),
                    crossing_counts,
                    last_crossing_direction,
                )

            mode_text = "warming baseline" if processed_frames <= args.warmup_frames else "tracking ir changes"
            status = f"active cells: {len(active)} | fps: {fps_value:.1f} | {mode_text} | q quit | r reset"
            cv2.putText(
                overlay,
                status,
                (12, overlay.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if active:
                cells_text = " ".join(f"({row},{col})" for row, col in active[:10])
                cv2.putText(
                    overlay,
                    f"ir change: {cells_text}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            if regions:
                center_x, center_y = regions[0]["center"]
                cv2.putText(
                    overlay,
                    f"walker at: {center_x},{center_y}",
                    (12, 54),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 220, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Kinect IR Overlay", scale_display(overlay, args.overlay_scale))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            baseline = None
            processed_frames = 0
            trail.clear()
            crossing_counts = {
                "left_to_right": 0,
                "right_to_left": 0,
                "top_to_bottom": 0,
                "bottom_to_top": 0,
            }
            last_crossing_direction = None

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())