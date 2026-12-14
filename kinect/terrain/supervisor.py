"""Restartable native capture with one bounded shared-memory frame, never a backlog.

The native libusb call is isolated so a blocked call can be terminated. Threads
alone cannot implement a reliable deadline around that call. A restart preserves
sequence continuity and does not reset the consumer's geometry/history.
"""

import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from .capture import NativeCamera
from .contracts import FrameBundle


# State, always copied under the generation's lock:
# sequence, receive time, last fresh depth receipt, native depth/RGB stamps,
# last device-timestamp advance, first frame receipt.
_STATE_SIZE = 7


def _capture_worker(shape, include_rgb, depth_buffer, rgb_buffer, state, lock,
                    stop, errors, base_sequence, driver_log, camera_factory):
    camera = None
    if driver_log:
        log = open(driver_log, "a", buffering=1)
        os.dup2(log.fileno(), 2)
    try:
        camera = camera_factory(include_rgb=include_rgb)
        depth_shared = np.frombuffer(depth_buffer, dtype=np.uint16).reshape(shape)
        rgb_shared = np.frombuffer(rgb_buffer, dtype=np.uint8).reshape((*shape, 3)) if include_rgb else None
        sequence, previous_stamp, fresh_at, advanced_at, first_at = base_sequence, None, None, None, None
        while not stop.is_set():
            sample = camera.read()
            if sample is None:
                raise RuntimeError("capture ended without a stop request")
            received = time.monotonic()
            depth_at = sample.depth_receive_timestamp
            if (sample.depth_mm.shape != shape or sample.depth_mm.dtype != np.uint16 or
                    not np.isfinite(sample.depth_timestamp_s) or sample.depth_timestamp_s < 0 or
                    not np.isfinite(depth_at) or not 0 <= depth_at <= received):
                raise ValueError("capture depth shape, units or timestamp invalid")
            if include_rgb and (sample.rgb is None or sample.rgb.shape != (*shape, 3) or
                                sample.rgb.dtype != np.uint8 or sample.rgb_timestamp_s is None or
                                not np.isfinite(sample.rgb_timestamp_s) or sample.rgb_timestamp_s < 0):
                raise ValueError("capture RGB shape or timestamp invalid")
            if previous_stamp != sample.depth_timestamp_s:
                fresh_at = depth_at
                advanced_at = received
                previous_stamp = sample.depth_timestamp_s
            if first_at is None:
                first_at = received
            with lock:
                depth_shared[:] = sample.depth_mm
                if include_rgb:
                    rgb_shared[:] = sample.rgb
                state[:] = (sequence, received, fresh_at, sample.depth_timestamp_s,
                            sample.rgb_timestamp_s if include_rgb else -1., advanced_at, first_at)
            sequence += 1
    except Exception as error:
        try:
            errors.send(f"{type(error).__name__}: {error}")
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if camera is not None:
            camera.close()
        errors.close()


class SupervisedFrameSource:
    """Single consumer, bounded startup/stall deadlines and capped reopen attempts.

    All deadlines use host monotonic time. Initial USB startup is allowed longer
    than steady-state freshness; startup is never reported as usable terrain.
    """

    def __init__(self, config, session_id, *, include_rgb=True, startup_timeout_s=20.,
                 stall_timeout_s=2., max_restarts=3, restart_backoff_s=.5,
                 driver_log=None, camera_factory=NativeCamera):
        if config.calibration_kind == "synthetic" and camera_factory is NativeCamera:
            raise ValueError("live capture must never use a synthetic profile")
        if config.stream_height is None or config.stream_width is None:
            raise ValueError("live capture requires explicit stream dimensions")
        for value in (startup_timeout_s, stall_timeout_s, restart_backoff_s):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("capture deadlines/backoff must be finite and positive")
        if type(max_restarts) is not int or max_restarts < 0:
            raise ValueError("max_restarts must be a nonnegative integer")
        self.config, self.session_id = config, session_id
        self.include_rgb = include_rgb
        self.startup_timeout_s, self.stall_timeout_s = startup_timeout_s, stall_timeout_s
        self.max_restarts, self.restart_backoff_s = max_restarts, restart_backoff_s
        self.driver_log = str(Path(driver_log).resolve()) if driver_log else None
        self.camera_factory = camera_factory
        self.context = mp.get_context("spawn")
        self.process = None
        self._closed = False
        self._last_delivered = -1
        self._last_sequence = -1
        self._state_copy = [-1.] + [0.] * (_STATE_SIZE - 1)
        self._started_at = None
        self._retry_at = None
        self.restart_count = 0
        self.dropped_frames = 0  # compatibility alias: consumer skips, not USB losses
        self.last_error = None
        self._exhausted = False

    def _start(self):
        shape = (self.config.stream_height, self.config.stream_width)
        size = shape[0] * shape[1]
        self._base_sequence = self._last_sequence + 1
        self._depth = self.context.RawArray("H", size)
        self._rgb = self.context.RawArray("B", size * 3) if self.include_rgb else None
        self._state = self.context.RawArray("d", [-1.] + [0.] * (_STATE_SIZE - 1))
        self._lock = self.context.Lock()
        self._stop = self.context.Event()
        self._errors, sender = self.context.Pipe(duplex=False)
        self.process = self.context.Process(target=_capture_worker, args=(
            shape, self.include_rgb, self._depth, self._rgb, self._state, self._lock,
            self._stop, sender, self._base_sequence, self.driver_log, self.camera_factory), daemon=True)
        self._started_at = time.monotonic()
        self._state_copy = [-1.] + [0.] * (_STATE_SIZE - 1)
        self.process.start()
        sender.close()
        self._retry_at = None

    def _stop_worker(self):
        if self.process is None:
            return
        self._stop.set()
        self.process.join(timeout=.1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=.5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=.5)
        if self.process.is_alive():
            raise RuntimeError("capture worker could not be terminated; refusing a competing USB reader")
        self._errors.close()
        self.process.close()
        self.process = None

    def _restart(self, reason):
        self.last_error = reason
        self._last_sequence = max(self._last_sequence, int(self._state_copy[0]))
        self._stop_worker()
        if self.restart_count >= self.max_restarts:
            self._exhausted = True
            return
        self.restart_count += 1
        self._retry_at = time.monotonic() + min(self.restart_backoff_s * 2**(self.restart_count - 1), 5.)

    def _copy_state(self):
        if self.process is not None and self._lock.acquire(timeout=.01):
            try:
                self._state_copy = list(self._state)
                self._last_sequence = max(self._last_sequence, int(self._state_copy[0]))
            finally:
                self._lock.release()

    def _check(self):
        if self._closed:
            raise RuntimeError("capture source is closed")
        if self._exhausted:
            raise RuntimeError(f"capture restart limit exhausted: {self.last_error}")
        now = time.monotonic()
        if self.process is None:
            if self._retry_at is None or now >= self._retry_at:
                self._start()
            return
        self._copy_state()
        try:
            if self._errors.poll():
                self._restart(self._errors.recv())
                return
        except EOFError:
            pass
        if not self.process.is_alive():
            self._restart(f"capture process exited ({self.process.exitcode})")
        elif self._state_copy[0] < 0 and now - self._started_at > self.startup_timeout_s:
            self._restart("native capture startup deadline exceeded")
        elif self._state_copy[0] >= 0 and now - self._state_copy[5] > self.stall_timeout_s:
            self._restart("no advancing depth timestamp before capture stall deadline")

    def get(self, timeout=.5):
        if not np.isfinite(timeout) or timeout < 0:
            raise ValueError("get timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout
        while True:
            self._check()
            if self.process is not None and self._lock.acquire(timeout=.01):
                try:
                    state = list(self._state)
                    sequence = int(state[0])
                    fresh = state[2] > 0 and time.monotonic() - state[2] <= self.config.maximum_input_age_s
                    if sequence > self._last_delivered and fresh:
                        shape = (self.config.stream_height, self.config.stream_width)
                        frame = FrameBundle(
                            self.session_id, sequence,
                            np.frombuffer(self._depth, dtype=np.uint16).reshape(shape),
                            state[2], state[1], "host_monotonic_receive_proxy",
                            self.config.calibration_id, self.config.mount_transform_id,
                            rgb=np.frombuffer(self._rgb, dtype=np.uint8).reshape((*shape, 3)) if self.include_rgb else None,
                            device_timestamp_optional=state[3],
                            rgb_device_timestamp_optional=state[4] if self.include_rgb else None,
                            source="kinect_v1")
                        self.dropped_frames += sequence - self._last_delivered - 1
                        self._last_delivered = sequence
                        self._state_copy = state
                        self._last_sequence = max(self._last_sequence, sequence)
                        return frame
                finally:
                    self._lock.release()
            if time.monotonic() >= deadline:
                raise TimeoutError("no fresh depth frame; capture is initializing, stale or reconnecting")
            time.sleep(min(.005, max(0., deadline - time.monotonic())))

    def diagnostics(self):
        self._copy_state()
        state = self._state_copy
        age = time.monotonic() - state[2] if state[0] >= 0 else None
        if self._closed:
            status = "STOPPED"
        elif self._exhausted:
            status = "ERROR"
        elif self.process is None or state[0] < 0:
            status = "RECONNECTING" if self.restart_count else "INITIALIZING"
        else:
            status = "STREAMING" if age <= self.config.maximum_input_age_s else "STALE"
        elapsed = state[1] - state[6]
        fps = (state[0] - self._base_sequence) / elapsed if state[0] >= 0 and elapsed > 0 else None
        return dict(capture_state=status, capture_restart_count=self.restart_count,
                    capture_frames_received=self._last_sequence + 1,
                    consumer_skipped_frames=self.dropped_frames, capture_depth_age_s=age,
                    capture_stream_hz=fps, capture_last_error=self.last_error,
                    capture_rgb_enabled=self.include_rgb, native_usb_packet_loss_count=None,
                    capture_driver_log=self.driver_log)

    def close(self):
        if not self._closed:
            self._copy_state()
            self._stop_worker()
            self._closed = True
        return True

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *_):
        self.close()
