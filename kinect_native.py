#!/usr/bin/env python3

import ctypes
from ctypes import POINTER, byref, c_uint16, c_uint32, c_void_p
from dataclasses import dataclass

import numpy as np


FREENECT_RESOLUTION_MEDIUM = 1
FREENECT_VIDEO_IR_8BIT = 2
FREENECT_DEPTH_11BIT = 0

IR_WIDTH = 640
IR_HEIGHT = 488
DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
IR_CROP_TOP = 4
IR_CROP_BOTTOM = IR_CROP_TOP + DEPTH_HEIGHT


@dataclass
class FramePacket:
    ir_frame: np.ndarray
    depth_frame: np.ndarray
    ir_timestamp: int
    depth_timestamp: int


@dataclass
class TensorPacket:
    ir_feature: np.ndarray
    depth_feature: np.ndarray
    tensor_input: np.ndarray


class FreenectSync:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libfreenect_sync.so")
        self.lib.freenect_sync_get_video_with_res.argtypes = [
            POINTER(c_void_p),
            POINTER(c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.freenect_sync_get_video_with_res.restype = ctypes.c_int
        self.lib.freenect_sync_get_depth_with_res.argtypes = [
            POINTER(c_void_p),
            POINTER(c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.freenect_sync_get_depth_with_res.restype = ctypes.c_int
        self.lib.freenect_sync_stop.argtypes = []
        self.lib.freenect_sync_stop.restype = None

    def get_ir_frame(self) -> tuple[np.ndarray, int]:
        frame_ptr = c_void_p()
        timestamp = c_uint32()
        result = self.lib.freenect_sync_get_video_with_res(
            byref(frame_ptr),
            byref(timestamp),
            0,
            FREENECT_RESOLUTION_MEDIUM,
            FREENECT_VIDEO_IR_8BIT,
        )
        if result != 0:
            raise RuntimeError(f"freenect_sync_get_video_with_res failed: {result}")

        frame_array = np.ctypeslib.as_array(
            ctypes.cast(frame_ptr, POINTER(ctypes.c_uint8)),
            shape=(IR_HEIGHT, IR_WIDTH),
        )
        return frame_array.copy(), int(timestamp.value)

    def get_depth_frame(self) -> tuple[np.ndarray, int]:
        frame_ptr = c_void_p()
        timestamp = c_uint32()
        result = self.lib.freenect_sync_get_depth_with_res(
            byref(frame_ptr),
            byref(timestamp),
            0,
            FREENECT_RESOLUTION_MEDIUM,
            FREENECT_DEPTH_11BIT,
        )
        if result != 0:
            raise RuntimeError(f"freenect_sync_get_depth_with_res failed: {result}")

        frame_array = np.ctypeslib.as_array(
            ctypes.cast(frame_ptr, POINTER(c_uint16)),
            shape=(DEPTH_HEIGHT, DEPTH_WIDTH),
        )
        return frame_array.copy(), int(timestamp.value)

    def get_packet(self) -> FramePacket:
        ir_frame, ir_timestamp = self.get_ir_frame()
        depth_frame, depth_timestamp = self.get_depth_frame()
        return FramePacket(
            ir_frame=ir_frame,
            depth_frame=depth_frame,
            ir_timestamp=ir_timestamp,
            depth_timestamp=depth_timestamp,
        )

    def close(self) -> None:
        self.lib.freenect_sync_stop()


def prepare_ir_feature(ir_frame: np.ndarray) -> np.ndarray:
    cropped = ir_frame[IR_CROP_TOP:IR_CROP_BOTTOM, :]
    histogram, _ = np.histogram(cropped, bins=256, range=(0, 256))
    cdf = histogram.cumsum()
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0:
        return cropped.copy()
    cdf_min = nonzero[0]
    total = cdf[-1]
    if total == cdf_min:
        return cropped.copy()
    lut = np.round((cdf - cdf_min) * 255.0 / (total - cdf_min)).clip(0, 255).astype(np.uint8)
    return lut[cropped]


def prepare_depth_feature(depth_frame: np.ndarray, depth_clip: int) -> np.ndarray:
    clipped = np.clip(depth_frame, 0, max(1, depth_clip)).astype(np.float32)
    normalized = clipped / max(1.0, float(depth_clip))
    return np.clip(normalized, 0.0, 1.0)


def build_tensor_packet(packet: FramePacket, depth_clip: int) -> TensorPacket:
    ir_feature = prepare_ir_feature(packet.ir_frame)
    depth_feature = prepare_depth_feature(packet.depth_frame, depth_clip)
    tensor_input = np.stack(
        [ir_feature.astype(np.float32) / 255.0, depth_feature],
        axis=-1,
    )
    return TensorPacket(
        ir_feature=ir_feature,
        depth_feature=depth_feature,
        tensor_input=tensor_input,
    )