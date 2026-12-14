"""Native reads for the supervised worker; no native driver imports in the parent."""

from dataclasses import dataclass
import importlib
import time

import numpy as np


@dataclass
class CaptureSample:
    depth_mm: np.ndarray
    depth_timestamp_s: float
    depth_receive_timestamp: float
    rgb: np.ndarray | None = None
    rgb_timestamp_s: float | None = None
    source: str = "kinect_v1"


class NativeCamera:
    """Depth-first acquisition. RGB can be disabled at the USB source itself."""

    def __init__(self, *, include_rgb=True):
        self.include_rgb = include_rgb
        self.driver = None

    def read(self):
        if self.driver is None:
            self.driver = importlib.import_module("freenect")
            # Enumerating once has made cold starts more reliable on the bench.
            # Both this call and sync reads remain bounded by the supervisor.
            context = self.driver.init()
            if context is None:
                raise RuntimeError("libfreenect initialization failed")
            try:
                if self.driver.num_devices(context) < 1:
                    raise RuntimeError("no Kinect device enumerated")
            finally:
                self.driver.shutdown(context)
        depth = self.driver.sync_get_depth(format=self.driver.DEPTH_MM)
        received = time.monotonic()
        if depth is None:
            raise RuntimeError("Kinect returned no depth frame")
        # Native buffers can change while the other stream is being read.
        owned_depth = depth[0].copy()
        rgb, rgb_stamp = None, None
        if self.include_rgb:
            video = self.driver.sync_get_video(format=self.driver.VIDEO_RGB)
            if video is None:
                raise RuntimeError("Kinect returned no RGB frame")
            rgb, rgb_stamp = video[0].copy(), float(video[1]) / 1000
        return CaptureSample(owned_depth, float(depth[1]) / 1000, received, rgb, rgb_stamp)

    def close(self):
        if self.driver is not None:
            self.driver.sync_stop()
