"""UYVY -> RGB -> PNG, for a frame `media_client.py frame` saved.

    python3 uyvy_to_png.py frame.uyvy out.png 640 360 [rotate]

`rotate` is the mount angle mediad reports in the frame header; the frame is delivered
unrotated, so the picture a person looks at is the frame turned by it.
"""

import sys

import numpy as np
from PIL import Image


def uyvy_to_rgb(raw: bytes, width: int, height: int) -> np.ndarray:
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(height, width // 2, 4).astype(np.float32)
    u, y0, v, y1 = packed[:, :, 0], packed[:, :, 1], packed[:, :, 2], packed[:, :, 3]
    luma = np.empty((height, width), dtype=np.float32)
    luma[:, 0::2], luma[:, 1::2] = y0, y1
    chroma_u = np.repeat(u, 2, axis=1) - 128.0
    chroma_v = np.repeat(v, 2, axis=1) - 128.0
    # BT.601, the inverse of what `mjlab_microduck.sim.camera.to_uyvy` does.
    r = luma + 1.402 * chroma_v
    g = luma - 0.344136 * chroma_u - 0.714136 * chroma_v
    b = luma + 1.772 * chroma_u
    return np.clip(np.stack((r, g, b), axis=-1), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    source, target = sys.argv[1], sys.argv[2]
    width, height = int(sys.argv[3]), int(sys.argv[4])
    rotate = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    rgb = uyvy_to_rgb(open(source, "rb").read(), width, height)
    image = Image.fromarray(rgb)
    if rotate:
        image = image.rotate(-rotate, expand=True)
    image.save(target)
    print("%s: %dx%d, rotate %d -> %s %dx%d" % (source, width, height, rotate, target, *image.size))
