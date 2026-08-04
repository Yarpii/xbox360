#!/usr/bin/env python3

import argparse

import cv2
import numpy as np

from kinect_native import FreenectSync, build_tensor_packet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture one native Kinect tensor frame and inspect its contents."
    )
    parser.add_argument(
        "--depth-clip",
        type=int,
        default=1800,
        help="Maximum raw depth value to map into the normalized tensor channel",
    )
    parser.add_argument(
        "--save-prefix",
        default="",
        help="Optional prefix used to save tensor and preview images",
    )
    return parser.parse_args()


def make_preview(ir_channel: np.ndarray, depth_channel: np.ndarray) -> np.ndarray:
    ir_u8 = (np.clip(ir_channel, 0.0, 1.0) * 255.0).astype(np.uint8)
    depth_u8 = (np.clip(depth_channel, 0.0, 1.0) * 255.0).astype(np.uint8)

    ir_bgr = np.zeros((ir_u8.shape[0], ir_u8.shape[1], 3), dtype=np.uint8)
    ir_bgr[..., 2] = ir_u8
    ir_bgr[..., 1] = (ir_u8 * 0.2).astype(np.uint8)
    depth_bgr = cv2.applyColorMap(255 - depth_u8, cv2.COLORMAP_TURBO)

    spacer = np.full((ir_u8.shape[0], 16, 3), 20, dtype=np.uint8)
    preview = np.concatenate([ir_bgr, spacer, depth_bgr], axis=1)
    cv2.putText(preview, "tensor ir", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(preview, "tensor depth", (ir_u8.shape[1] + 30, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return preview


def main() -> int:
    args = parse_args()
    viewer = FreenectSync()

    try:
        packet = viewer.get_packet()
        tensor_packet = build_tensor_packet(packet, args.depth_clip)
    finally:
        viewer.close()

    tensor = tensor_packet.tensor_input
    ir_channel = tensor[..., 0]
    depth_channel = tensor[..., 1]

    print("tensor shape:", tensor.shape)
    print("tensor dtype:", tensor.dtype)
    print("ir channel min/max/mean:", float(ir_channel.min()), float(ir_channel.max()), float(ir_channel.mean()))
    print("depth channel min/max/mean:", float(depth_channel.min()), float(depth_channel.max()), float(depth_channel.mean()))
    print("ir timestamp:", packet.ir_timestamp)
    print("depth timestamp:", packet.depth_timestamp)

    preview = make_preview(ir_channel, depth_channel)

    if args.save_prefix:
        np.save(f"{args.save_prefix}_tensor.npy", tensor)
        cv2.imwrite(f"{args.save_prefix}_preview.png", preview)
        print(f"saved: {args.save_prefix}_tensor.npy")
        print(f"saved: {args.save_prefix}_preview.png")

    cv2.imshow("Tensor Snapshot", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())