"""
Thread-safe video capture, multi-camera management, and uploaded frame decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import IO, Union

import cv2
import numpy as np


CameraSource = Union[int, str]
ImageBuffer = Union[bytes, bytearray, memoryview, IO[bytes]]


@dataclass(frozen=True)
class CameraSnapshot:
    """Point-in-time snapshot of a camera stream's latest frame and health state."""

    name: str
    source: CameraSource
    frame: np.ndarray | None
    online: bool
    error: str | None
    timestamp: float | None


def parse_camera_source(raw_source: str) -> CameraSource:
    """Convert numeric strings like '0' into integer device indices, keeping URLs as strings."""
    cleaned = raw_source.strip()
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def decode_uploaded_image(uploaded_file: ImageBuffer | None) -> np.ndarray | None:
    """Decode a Streamlit camera_input/file_uploader buffer or raw bytes into a BGR frame."""
    if uploaded_file is None:
        return None

    if isinstance(uploaded_file, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(uploaded_file)
    elif hasattr(uploaded_file, "getvalue"):
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        raw_bytes = uploaded_file.read()
    else:
        raise TypeError(f"Unsupported image buffer type: {type(uploaded_file).__name__}")

    if not raw_bytes:
        return None

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    return frame_bgr


class CameraStream:
    """Background-threaded, lock-protected wrapper around cv2.VideoCapture."""

    def __init__(
        self,
        source: CameraSource,
        name: str = "",
        reconnect_delay: float = 1.5,
    ) -> None:
        self.source: CameraSource = source
        self.name: str = name or str(source)
        self.reconnect_delay: float = reconnect_delay

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._frame: np.ndarray | None = None
        self._online: bool = False
        self._error: str | None = "Initializing stream..."
        self._timestamp: float | None = None

    def start(self) -> CameraStream:
        """Start the daemon capture thread if it is not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._capture_loop,
                name=f"CameraStream-{self.name}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the capture thread to stop and wait briefly for cleanup."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._thread = None
            self._online = False

    def snapshot(self) -> CameraSnapshot:
        """Return a thread-safe copy of the latest frame and stream status."""
        with self._lock:
            frame_copy = self._frame.copy() if self._frame is not None else None
            return CameraSnapshot(
                name=self.name,
                source=self.source,
                frame=frame_copy,
                online=self._online,
                error=self._error,
                timestamp=self._timestamp,
            )

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            # Keep internal capture queue minimal to reduce frame latency.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _set_status(
        self,
        *,
        frame: np.ndarray | None = None,
        online: bool,
        error: str | None,
        clear_frame: bool = False,
    ) -> None:
        with self._lock:
            if frame is not None:
                self._frame = frame
                self._timestamp = time.time()
            elif clear_frame:
                self._frame = None
                self._timestamp = None
            self._online = online
            self._error = error

    def _capture_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    cap = self._open_capture()
                    if not cap.isOpened():
                        self._set_status(
                            online=False,
                            error=f"Waiting for camera ({self.source})...",
                            clear_frame=True,
                        )
                        self._stop_event.wait(self.reconnect_delay)
                        continue

                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    self._set_status(
                        online=False,
                        error=f"Stream offline or no frame received ({self.source}).",
                    )
                    cap.release()
                    cap = None
                    self._stop_event.wait(self.reconnect_delay)
                    continue

                self._set_status(frame=frame, online=True, error=None)
                time.sleep(0.002)
        except Exception as exc:  # noqa: BLE001 - keep UI alive if backend capture raises
            self._set_status(online=False, error=f"Capture error: {exc}", clear_frame=True)
        finally:
            if cap is not None:
                cap.release()


class MultiCamManager:
    """Coordinates multiple named CameraStream instances safely across UI refreshes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._streams: dict[str, CameraStream] = {}

    def sync(self, configs: dict[str, CameraSource]) -> None:
        """Start new/updated streams and release streams no longer in configs."""
        streams_to_stop: list[CameraStream] = []

        with self._lock:
            for name in list(self._streams.keys()):
                existing = self._streams[name]
                if name not in configs or existing.source != configs[name]:
                    streams_to_stop.append(self._streams.pop(name))

            for name, source in configs.items():
                if name not in self._streams:
                    stream = CameraStream(source=source, name=name).start()
                    self._streams[name] = stream

        for stream in streams_to_stop:
            stream.stop()

    def get_snapshot(self, name: str) -> CameraSnapshot | None:
        """Return the latest snapshot for a single named camera, if registered."""
        with self._lock:
            stream = self._streams.get(name)
        if stream is None:
            return None
        return stream.snapshot()

    def get_all_snapshots(self) -> dict[str, CameraSnapshot]:
        """Return the latest snapshots for all active cameras in insertion order."""
        with self._lock:
            items = list(self._streams.items())
        return {name: stream.snapshot() for name, stream in items}

    def release_all(self) -> None:
        """Stop and release all managed camera streams."""
        with self._lock:
            streams = list(self._streams.values())
            self._streams.clear()
        for stream in streams:
            stream.stop()
