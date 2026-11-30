"""Phone I/O: a live MJPEG frame stream and low-latency taps via WebDriverAgent.

Needs WDA running on the phone with two forwarded ports:
    iproxy 8100 8100   (commands)      iproxy 9100 9100   (MJPEG video)
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import requests


class Device:
    def __init__(self, wda: str = "http://localhost:8100",
                 mjpeg: str = "http://localhost:9100",
                 fps: int = 60, scale: int = 34, quality: int = 40) -> None:
        self.wda = wda.rstrip("/")
        self.mjpeg = mjpeg
        self.http = requests.Session()
        r = self.http.post(f"{self.wda}/session",
                           json={"capabilities": {"alwaysMatch": {}, "firstMatch": [{}]}},
                           timeout=30)
        r.raise_for_status()
        data = r.json()
        self.sid = data.get("sessionId") or data["value"]["sessionId"]
        self.http.post(f"{self.wda}/session/{self.sid}/appium/settings", json={"settings": {
            "mjpegServerFramerate": fps,
            "mjpegScalingFactor": scale,
            "mjpegServerScreenshotQuality": quality,
            # Don't wait for the app to go idle around each tap.
            "waitForIdleTimeout": 0,
            "animationCoolOffTimeout": 0,
        }}, timeout=30)
        self._lock = threading.Condition()
        self._jpeg: Optional[bytes] = None
        self._stamp = 0.0
        self._seq = 0
        self._stop = False
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ video --
    def _pump(self) -> None:
        while not self._stop:
            try:
                with requests.get(self.mjpeg, stream=True, timeout=10) as resp:
                    buf = b""
                    for chunk in resp.iter_content(chunk_size=16384):
                        if self._stop:
                            return
                        buf += chunk
                        while True:
                            a = buf.find(b"\xff\xd8")
                            b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                            if a < 0 or b < 0:
                                break
                            jpeg, buf = buf[a:b + 2], buf[b + 2:]
                            with self._lock:
                                self._jpeg, self._stamp = jpeg, time.perf_counter()
                                self._seq += 1
                                self._lock.notify_all()
            except Exception:
                time.sleep(0.2)

    def frame(self, after_seq: int = 0, timeout: float = 2.0
              ) -> Tuple[Optional[np.ndarray], float, int]:
        """Newest frame with seq > after_seq: (BGR image, arrival time, seq)."""
        with self._lock:
            if not self._lock.wait_for(lambda: self._seq > after_seq, timeout):
                return None, 0.0, after_seq
            jpeg, stamp, seq = self._jpeg, self._stamp, self._seq
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), stamp, seq

    def raw_frame(self, after_seq: int = 0, timeout: float = 2.0):
        with self._lock:
            if not self._lock.wait_for(lambda: self._seq > after_seq, timeout):
                return None, 0.0, after_seq
            return self._jpeg, self._stamp, self._seq

    # ------------------------------------------------------------ input --
    def tap(self, x: float, y: float) -> float:
        """Tap at (x, y) in screen points. Returns the request round-trip time."""
        t = time.perf_counter()
        self.http.post(f"{self.wda}/session/{self.sid}/wda/tap",
                       json={"x": x, "y": y}, timeout=10)
        return time.perf_counter() - t

    def tap_w3c(self, x: float, y: float, hold_ms: int = 20) -> float:
        """Tap through the W3C actions endpoint (synthesized event record)."""
        t = time.perf_counter()
        self.http.post(f"{self.wda}/session/{self.sid}/actions", json={"actions": [{
            "type": "pointer", "id": "finger1", "parameters": {"pointerType": "touch"},
            "actions": [
                {"type": "pointerMove", "duration": 0, "x": x, "y": y},
                {"type": "pointerDown", "button": 0},
                {"type": "pause", "duration": hold_ms},
                {"type": "pointerUp", "button": 0},
            ]}]}, timeout=10)
        return time.perf_counter() - t

    def close(self) -> None:
        self._stop = True
