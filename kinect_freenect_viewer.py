#!/usr/bin/env python3

import argparse
import sys

import cv2
import numpy as np
from kinect_native import DEPTH_HEIGHT, DEPTH_WIDTH, FramePacket, FreenectSync, build_tensor_packet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="View native Kinect 360 IR and depth streams through libfreenect."
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.4,
        help="Display scale factor for all windows",
    )
    parser.add_argument(
        "--dot-threshold",
        type=int,
        default=180,
        help="Threshold used to highlight bright IR dots in red",
    )
    parser.add_argument(
        "--dot-dilate",
        type=int,
        default=1,
        help="Dilate highlighted IR dots for visibility",
    )
    parser.add_argument(
        "--depth-clip",
        type=int,
        default=1800,
        help="Maximum raw depth value to map into the visible range",
    )
    parser.add_argument(
        "--combined-view",
        action="store_true",
        help="Show a combined tensor-ready IR/depth preview window",
    )
    parser.add_argument(
        "--export-tensor",
        default="",
        help="Optional .npy path to save the latest tensor-ready frame when you press 's'",
    )
    return parser.parse_args()


def scale_display(image: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def make_ir_display(ir_feature: np.ndarray, dot_threshold: int, dot_dilate: int) -> np.ndarray:
    enhanced = ir_feature
    dot_mask = (enhanced >= dot_threshold).astype(np.uint8) * 255
    if dot_dilate > 0:
        kernel_size = max(1, dot_dilate * 2 + 1)
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        dot_mask = cv2.dilate(dot_mask, kernel, iterations=1)

    ir_bgr = np.zeros((enhanced.shape[0], enhanced.shape[1], 3), dtype=np.uint8)
    ir_bgr[..., 2] = enhanced
    ir_bgr[..., 1] = (enhanced * 0.2).astype(np.uint8)
    ir_bgr[dot_mask == 255] = (32, 32, 255)
    return ir_bgr


def make_depth_display(depth_feature: np.ndarray) -> np.ndarray:
    normalized = (depth_feature * 255.0).astype(np.uint8)
    inverted = 255 - normalized
    return cv2.applyColorMap(inverted, cv2.COLORMAP_TURBO)


def make_combined_display(
    ir_display: np.ndarray,
    depth_feature: np.ndarray,
    packet: FramePacket,
) -> np.ndarray:
    combined = ir_display.copy()
    depth_gray = (depth_feature * 255.0).astype(np.uint8)
    near_mask = cv2.inRange(depth_gray, 35, 210)
    depth_edges = cv2.Canny(depth_gray, 40, 120)
    combined[near_mask > 0, 1] = np.maximum(combined[near_mask > 0, 1], 90)
    combined[depth_edges > 0] = (255, 255, 0)

    cv2.putText(
        combined,
        f"tensor input: {DEPTH_HEIGHT}x{DEPTH_WIDTH}x2 float32",
        (12, combined.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        combined,
        f"ir ts={packet.ir_timestamp} depth ts={packet.depth_timestamp}",
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return combined


def main() -> int:
    args = parse_args()
    viewer = FreenectSync()
    latest_tensor: np.ndarray | None = None

    try:
        while True:
            packet = viewer.get_packet()
            tensor_packet = build_tensor_packet(packet, args.depth_clip)
            latest_tensor = tensor_packet.tensor_input

            ir_display = make_ir_display(tensor_packet.ir_feature, args.dot_threshold, args.dot_dilate)
            depth_display = make_depth_display(tensor_packet.depth_feature)
            combined_display = make_combined_display(ir_display, tensor_packet.depth_feature, packet)

            cv2.putText(
                ir_display,
                "native ir | q quit | s save tensor",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                depth_display,
                "native depth",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Kinect Native IR", scale_display(ir_display, args.scale))
            cv2.imshow("Kinect Native Depth", scale_display(depth_display, args.scale))
            if args.combined_view:
                cv2.imshow("Kinect Tensor Preview", scale_display(combined_display, args.scale))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and args.export_tensor and latest_tensor is not None:
                np.save(args.export_tensor, latest_tensor)
                print(f"Saved tensor frame to {args.export_tensor}")
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"Viewer error: {exc}", file=sys.stderr)
        return 1
    finally:
        viewer.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())