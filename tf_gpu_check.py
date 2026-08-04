#!/usr/bin/env python3

import tensorflow as tf


def main() -> int:
    print("tensorflow:", tf.__version__)
    print("built_with_cuda:", tf.test.is_built_with_cuda())

    gpus = tf.config.list_physical_devices("GPU")
    print("gpus:", gpus)

    x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    y = tf.matmul(x, x)
    print("matmul:")
    print(y.numpy())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())