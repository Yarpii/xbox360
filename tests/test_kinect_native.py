import unittest

import numpy as np

from kinect_native import (
    DEPTH_HEIGHT,
    DEPTH_WIDTH,
    FramePacket,
    IR_HEIGHT,
    IR_WIDTH,
    build_tensor_packet,
    prepare_depth_feature,
    prepare_ir_feature,
)


class KinectNativePreprocessingTests(unittest.TestCase):
    def test_ir_feature_crops_to_depth_dimensions(self) -> None:
        frame = np.arange(IR_HEIGHT * IR_WIDTH, dtype=np.uint8).reshape(IR_HEIGHT, IR_WIDTH)

        feature = prepare_ir_feature(frame)

        self.assertEqual(feature.shape, (DEPTH_HEIGHT, DEPTH_WIDTH))
        self.assertEqual(feature.dtype, np.uint8)

    def test_constant_ir_frame_is_preserved_after_crop(self) -> None:
        frame = np.full((IR_HEIGHT, IR_WIDTH), 42, dtype=np.uint8)

        feature = prepare_ir_feature(frame)

        np.testing.assert_array_equal(feature, np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 42, dtype=np.uint8))

    def test_depth_feature_is_clipped_and_normalized(self) -> None:
        frame = np.array([[0, 500, 1000, 2000]], dtype=np.uint16)

        feature = prepare_depth_feature(frame, 1000)

        np.testing.assert_allclose(feature, [[0.0, 0.5, 1.0, 1.0]])
        self.assertEqual(feature.dtype, np.float32)

    def test_tensor_packet_has_two_normalized_channels(self) -> None:
        packet = FramePacket(
            ir_frame=np.full((IR_HEIGHT, IR_WIDTH), 255, dtype=np.uint8),
            depth_frame=np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 900, dtype=np.uint16),
            ir_timestamp=1,
            depth_timestamp=2,
        )

        result = build_tensor_packet(packet, depth_clip=1800)

        self.assertEqual(result.tensor_input.shape, (DEPTH_HEIGHT, DEPTH_WIDTH, 2))
        self.assertEqual(result.tensor_input.dtype, np.float32)
        self.assertTrue(np.all((result.tensor_input >= 0.0) & (result.tensor_input <= 1.0)))
        np.testing.assert_allclose(result.tensor_input[..., 1], 0.5)


if __name__ == "__main__":
    unittest.main()

