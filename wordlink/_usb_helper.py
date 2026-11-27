"""Long-lived helper process: keep one USB connection open, take many screenshots.

Run by ``UsbClient`` as ``python -m wordlink._usb_helper [--udid X]``. Starting
``pymobiledevice3`` and connecting to the phone is what makes a one-off
screenshot slow; the capture itself is quick. This runs pymobiledevice3's own
``developer dvt screenshot`` command (so all of its connection handling is
reused as-is) but swaps the single capture for a request loop on the same open
channel.

Protocol, one line each way:
    helper -> parent   READY                 (connected, waiting for requests)
    parent -> helper   <path to write PNG>
    helper -> parent   OK | ERR <message>
The helper exits when its stdin closes.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from typing import Awaitable, Callable


def _say(out, text: str) -> None:
    out.write(text + "\n")
    out.flush()


async def serve(
    capture: Callable[[], Awaitable[bytes]],
    stdin=None,
    out=None,
) -> bytes:
    """Answer screenshot requests until stdin closes. Returns the last PNG."""
    stdin = stdin or sys.stdin
    out = out or sys.stdout
    loop = asyncio.get_running_loop()
    last = b""
    _say(out, "READY")
    while True:
        line = await loop.run_in_executor(None, stdin.readline)
        if not line:
            return last
        path = line.strip()
        if not path:
            continue
        try:
            last = await capture()
            with open(path, "wb") as fh:
                fh.write(last)
            _say(out, "OK")
        except Exception as exc:  # report and let the parent decide
            _say(out, f"ERR {type(exc).__name__}: {exc}")
            raise


def main() -> int:
    from pymobiledevice3.__main__ import main as pmd3_main
    from pymobiledevice3.services.dvt.instruments.screenshot import Screenshot

    original = Screenshot.get_screenshot
    # Keep the protocol channel clean: anything the CLI prints goes to stderr.
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    sys.stdout = sys.stderr

    async def get_screenshot(self) -> bytes:
        return await serve(lambda: original(self), out=protocol_out)

    Screenshot.get_screenshot = get_screenshot

    # The command still wants an output file for its (final) screenshot.
    scratch = os.path.join(tempfile.mkdtemp(prefix="wordlink_usb_"), "last.png")
    sys.argv = ["pymobiledevice3", "developer", "dvt", "screenshot", scratch] + sys.argv[1:]
    result = pmd3_main()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
