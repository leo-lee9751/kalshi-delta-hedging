"""Read the board from this computer's screen instead of from the phone.

For when the phone is mirrored to the computer (an AirPlay receiver on Windows,
iPhone Mirroring on a Mac, ...). ``ScreenClient`` grabs a monitor and returns it
in the same form ``WDAClient.screenshot`` does, so ``show`` and ``calibrate``
work unchanged. It can only look: there is no device connection to send input
over.
"""

from __future__ import annotations

from typing import Optional, Tuple


class ScreenClient:
    """Screenshot source backed by the local display (via ``mss``)."""

    def __init__(self, monitor: int = 1) -> None:
        try:
            import mss
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise SystemExit(
                "Screen capture needs the 'mss' package: pip install mss"
            ) from exc
        self._sct = mss.mss()
        monitors = self._sct.monitors  # [0] = all monitors, [1] = primary, ...
        if not 1 <= monitor < len(monitors):
            raise SystemExit(
                f"--monitor {monitor} not found; this computer has "
                f"{len(monitors) - 1} monitor(s) (numbered from 1)."
            )
        self._monitor = monitors[monitor]

    def screenshot(self, save_path: Optional[str] = None):
        """Capture the monitor. Returns a BGR numpy image."""
        import numpy as np

        shot = self._sct.grab(self._monitor)
        image = np.ascontiguousarray(np.asarray(shot)[:, :, :3])  # BGRA -> BGR
        if save_path:
            import cv2

            cv2.imwrite(save_path, image)
        return image

    def window_size(self) -> Tuple[int, int]:
        return int(self._monitor["width"]), int(self._monitor["height"])

    # The rest of the WDAClient surface that read-only callers touch.
    def set_screenshot_quality(self, quality: int) -> None:
        pass

    def reset_session(self) -> None:
        pass


def pick_region(image, rows: int, cols: int, max_side: int = 1400):
    """Let the user drag a box around the tiles; returns a ``GridRegion``.

    Opens the screenshot in a window (shrunk to fit if needed). Drag from the
    top-left tile's corner to the bottom-right tile's corner, then press Enter.
    Returns ``None`` if the selection is cancelled.
    """
    import cv2

    from .vision import GridRegion

    h, w = image.shape[:2]
    shrink = min(1.0, max_side / max(h, w))
    view = cv2.resize(image, (int(w * shrink), int(h * shrink))) if shrink < 1.0 else image
    title = "Drag a box around the letter tiles, then press Enter (C to cancel)"
    x, y, bw, bh = cv2.selectROI(title, view, showCrosshair=False)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if bw == 0 or bh == 0:
        return None
    return GridRegion(
        int(round(x / shrink)),
        int(round(y / shrink)),
        int(round(bw / shrink)),
        int(round(bh / shrink)),
        rows,
        cols,
    )


class UsbClient:
    """Screenshot source: an iPhone/iPad on a USB cable, via ``pymobiledevice3``.

    No Mac, WebDriverAgent or mirroring app needed; the phone needs Developer
    Mode on. Read-only, like ``ScreenClient``.

    Screenshots normally come from a helper process that connects once and
    stays connected (see ``_usb_helper``), so each grab is quick. If the helper
    cannot be started or stops answering, it falls back to running the
    ``pymobiledevice3`` command once per screenshot, which is slower (it
    reconnects every time) but has fewer moving parts.
    """

    def __init__(
        self,
        udid: Optional[str] = None,
        timeout: float = 90.0,
        fast: bool = True,
        prefetch: bool = False,
    ) -> None:
        import importlib.util
        import tempfile

        if importlib.util.find_spec("pymobiledevice3") is None:
            raise SystemExit(
                "USB capture needs the 'pymobiledevice3' package: pip install pymobiledevice3"
            )
        self._udid = udid
        self._timeout = timeout
        self._dir = tempfile.mkdtemp(prefix="wordlink_usb_")
        self._fast = fast
        self._prefetch = prefetch
        self._frame_capture_started = None
        self._fast_failures = 0
        self._fast_retry_at = 0.0
        self._capture_mode = "connecting"
        self._helper = None
        self._shared_memory = None
        self._last_payload = None
        self._last_image = None
        self._lines = None
        self._announced = False

    # ------------------------------------------------------- fast path --

    def _helper_command(self):
        import sys

        cmd = [sys.executable, "-m", "wordlink._usb_helper"]
        if self._prefetch:
            cmd.append("--prefetch")
        if self._shared_memory is not None:
            cmd += ["--shared-memory", self._shared_memory.name]
        if self._udid:
            cmd += ["--udid", self._udid]
        return cmd

    def _start_helper(self) -> None:
        import os
        import queue
        import subprocess
        import threading

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        try:
            from multiprocessing.shared_memory import SharedMemory
            self._shared_memory = SharedMemory(create=True, size=16*1024*1024)
        except (ImportError, OSError):
            self._shared_memory = None  # Older/restricted hosts retain file transport.
        self._errlog = open(os.path.join(self._dir, "helper.log"), "w+", encoding="utf-8")
        proc = subprocess.Popen(
            self._helper_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._errlog,
            text=True,
            encoding="utf-8",
            env=env,
        )
        lines: "queue.Queue[Optional[str]]" = queue.Queue()

        def pump() -> None:
            for line in proc.stdout:
                lines.put(line.strip())
            lines.put(None)  # helper exited

        threading.Thread(target=pump, daemon=True).start()
        self._helper, self._lines = proc, lines
        if self._reply(self._timeout) != "READY":
            raise RuntimeError(self._helper_error() or "helper did not connect")

    def _reply(self, timeout: float) -> Optional[str]:
        import queue

        try:
            return self._lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def _helper_error(self) -> str:
        try:
            self._errlog.flush()
            self._errlog.seek(0)
            lines = [l.strip() for l in self._errlog.read().splitlines() if l.strip()]
        except Exception:
            return ""
        reason = next((l for l in lines if "ERROR" in l), lines[-1] if lines else "")
        return reason.split("ERROR", 1)[-1].strip()

    def _stop_helper(self) -> None:
        proc, self._helper, self._lines = self._helper, None, None
        try:
            if proc is not None:
                try:
                    proc.stdin.close()
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=3)
        finally:
            shared, self._shared_memory = self._shared_memory, None
            self._last_payload, self._last_image = None, None
            if shared is not None:
                shared.close()
                try:
                    shared.unlink()
                except FileNotFoundError:
                    pass

    def _fast_screenshot(self, path: str):
        import cv2

        if self._helper is None:
            self._start_helper()
        self._helper.stdin.write(path + "\n")
        self._helper.stdin.flush()
        reply = self._reply(20.0)
        if reply and reply.startswith("MEM "):
            import numpy as np
            _, started, size = reply.split()
            size = int(size)
            if self._shared_memory is None or not 0 < size <= self._shared_memory.size:
                raise RuntimeError("invalid screenshot buffer size")
            self._frame_capture_started = float(started)
            payload = bytes(self._shared_memory.buf[:size])
            if payload == self._last_payload and self._last_image is not None:
                image = self._last_image.copy()
            else:
                image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    self._last_payload, self._last_image = payload, image.copy()
        elif reply and reply.startswith("OK "):
            self._frame_capture_started = float(reply.split()[1])
            image = cv2.imread(path)
        elif reply != "OK":
            raise RuntimeError(reply or self._helper_error() or "helper stopped answering")
        else:
            image = cv2.imread(path)
        if image is None:
            raise RuntimeError("helper wrote an unreadable screenshot")
        return image

    # ------------------------------------------------------- slow path --

    def _command(self, out_path: str):
        import sys

        cmd = [sys.executable, "-m", "wordlink._device_cli", "developer", "dvt", "screenshot", out_path]
        if self._udid:
            cmd += ["--udid", self._udid]
        return cmd

    def _slow_screenshot(self, path: str):
        import os
        import subprocess

        import cv2

        proc = subprocess.run(
            self._command(path), capture_output=True, text=True, timeout=self._timeout
        )
        image = cv2.imread(path) if os.path.exists(path) else None
        if image is None:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            reason = next((l for l in detail if "ERROR" in l), detail[-1] if detail else "no output")
            reason = reason.split("ERROR", 1)[-1].strip()
            raise RuntimeError(
                f"Could not get a screenshot from the phone over USB: {reason}"
            )
        return image

    # ---------------------------------------------------------- public --

    def screenshot(self, save_path: Optional[str] = None):
        """Grab the phone's screen. Returns a BGR numpy image."""
        import os
        import time

        import cv2

        path = os.path.join(self._dir, "shot.png")
        if os.path.exists(path):
            os.remove(path)
        image = None
        self._frame_capture_started = None
        if self._fast and (self._fast_failures < 2 or time.monotonic() >= self._fast_retry_at):
            try:
                image = self._fast_screenshot(path)
                self._fast_failures = 0
                self._fast_retry_at = 0.0
                self._capture_mode = "persistent"
                if self._announced:
                    print("note: fast USB capture restored.")
                    self._announced = False
            except Exception as exc:
                self._fast_failures += 1
                self._fast_retry_at = time.monotonic() + 5.0
                self._stop_helper()
                if not self._announced:
                    self._announced = True
                    print(f"note: fast USB capture unavailable ({exc}); using the slower method.")
                if os.path.exists(path):
                    os.remove(path)
        if image is None:
            self._capture_mode = "reconnecting"
            image = self._slow_screenshot(path)
        if save_path:
            cv2.imwrite(save_path, image)
        return image

    def window_size(self) -> Tuple[int, int]:
        image = self.screenshot()
        return int(image.shape[1]), int(image.shape[0])

    def set_screenshot_quality(self, quality: int) -> None:
        pass

    def reset_session(self) -> None:
        self._stop_helper()
        # A disconnected phone must get a fresh persistent connection on return.
        self._fast_failures = 0
        self._fast_retry_at = 0.0
        self._capture_mode = "connecting"

    @property
    def capture_mode(self) -> str:
        return self._capture_mode

    @property
    def frame_capture_started(self) -> Optional[float]:
        return self._frame_capture_started

    def close(self) -> None:
        self._stop_helper()
