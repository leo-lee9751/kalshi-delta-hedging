"""Play Orbital practice rounds.

    python3.11 -m orbital.bot --games 3

Start from the Orbital lobby with the Practice tab selected. The bot only ever
taps the "Practice Game" button (after checking that is what the button says),
the play field, and the two "tap to continue" screens.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import threading
import time
from typing import List, Optional

import cv2
import numpy as np

from .device import Device
from .planner import Params, decide
from .vision import Geometry, find_geometry, find_obstacles, find_planet

ASSETS = os.path.join(os.path.dirname(__file__), "assets")
START_BUTTON = (195, 715)      # screen points
PLAY_TAP = (195, 760)
GAME_OVER_TAP = (195, 765)
SCORE_TAP = (195, 724)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Track:
    """One obstacle: recent sightings and a straight-line fit through them."""

    def __init__(self, t: float, x: float, y: float, rad: float) -> None:
        self.pts: List[tuple] = []
        self.rad = rad
        self.last = t
        self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.fitted = False
        self.t0 = t

    def predict(self, t: float) -> tuple:
        return self.x + self.vx * (t - self.t0), self.y + self.vy * (t - self.t0)

    def add(self, t: float, x: float, y: float, rad: float, clean: bool,
            default_speed: float) -> None:
        self.last = t
        if clean:
            self.pts.append((t, x, y))
            self.rad = max(self.rad, rad)
            self.pts = [q for q in self.pts if t - q[0] < 0.9]
        if len(self.pts) >= 5 and self.pts[-1][0] - self.pts[0][0] > 0.2:
            a = np.array(self.pts)
            tt = a[:, 0] - t
            A = np.stack([tt, np.ones_like(tt)], axis=1)
            (vx, x0), (vy, y0) = (np.linalg.lstsq(A, a[:, k], rcond=None)[0] for k in (1, 2))
            self.x, self.y, self.vx, self.vy, self.t0 = x0, y0, vx, vy, t
            self.fitted = True
        elif clean or not self.fitted:
            # Too little to fit yet: assume it heads for the centre.
            d = math.hypot(x, y) or 1.0
            self.x, self.y, self.t0 = x, y, t
            self.vx, self.vy = -x / d * default_speed, -y / d * default_speed
            self.rad = max(self.rad, rad)


class Game:
    def __init__(self, dev: Device, params: Params, log_dir: Optional[str]) -> None:
        self.dev, self.p, self.log_dir = dev, params, log_dir
        self.geo: Optional[Geometry] = None
        self.tracks: List[Track] = []
        self.hist: List[tuple] = []         # (t, unwrapped planet angle)
        self.direction = 0
        self.omega = 1.6
        self.pending = False
        self.tap_info: Optional[dict] = None
        self.speed = 95.0
        self.log: List[dict] = []
        self.frames: List[bytes] = []
        self.taps = 0
        self.lat_log: List[float] = []

    # ----------------------------------------------------------- planet --
    def _update_planet(self, t: float, ang: float) -> None:
        if self.hist:
            ang = self.hist[-1][1] + wrap(ang - self.hist[-1][1])
            # Frames that arrive back-to-back were queued: the earlier one is
            # older than its arrival time says.
            if t - self.hist[-1][0] < 0.015:
                self.hist[-1] = (t - 0.042, self.hist[-1][1])
        self.hist.append((t, ang))
        self.hist = [h for h in self.hist if t - h[0] < 2.5]
        if len(self.hist) < 4:
            return
        h = np.array(self.hist)
        dts, das = np.diff(h[:, 0]), np.diff(h[:, 1])
        ok = (dts > 0.025) & (dts < 0.08)
        if ok.sum() >= 8:
            self.omega = float(np.clip(np.median(np.abs(das[ok]) / dts[ok]), 0.8, 4.0))
        # Direction: net motion over the last ~0.1 s.
        j = len(h) - 2
        while j > 0 and t - h[j, 0] < 0.09:
            j -= 1
        move = h[-1, 1] - h[j, 1]
        if abs(move) > 0.05:
            seen = 1 if move > 0 else -1
            if seen != self.direction:
                if self.tap_info and "flip_seen" not in self.tap_info:
                    ti = self.tap_info
                    seg = h[h[:, 0] >= ti["sent"], 1]
                    if len(seg):
                        turn = seg.max() if ti["dir"] > 0 else seg.min()
                        ti["flip_seen"] = t
                        ti["lat_angle"] = abs(turn - ti["angle"]) / self.omega
                        # Learn the real latency from where the orbit turned.
                        self.lat_log.append(round(ti["lat_angle"], 3))
                        if 0.1 < ti["lat_angle"] < 0.7:
                            self.p.latency += 0.3 * (ti["lat_angle"] - self.p.latency)
                self.direction = seen
                self.pending = False

    # -------------------------------------------------------- obstacles --
    def _update_tracks(self, t: float, blobs) -> None:
        ring = self.geo.ring
        free = list(self.tracks)
        for b in blobs:
            best, bd = None, 30.0
            for tr in free:
                px, py = tr.predict(t)
                d = math.hypot(b.x - px, b.y - py)
                if d < bd:
                    best, bd = tr, d
            r = math.hypot(b.x, b.y)
            clean = (not b.edge) and r > ring + b.rad + 4
            if best is None:
                if r < ring * 1.25:          # debris inside/at the disk
                    continue
                best = Track(t, b.x, b.y, b.rad)
                self.tracks.append(best)
            else:
                free.remove(best)
            best.add(t, b.x, b.y, b.rad, clean, self.speed)
        keep = []
        for tr in self.tracks:
            px, py = tr.predict(t)
            r = math.hypot(px, py)
            gone = r < ring - tr.rad - 12 or (t - tr.last > 0.5 and r > ring + tr.rad + 25)
            if not gone and t - tr.last < 3.0:
                keep.append(tr)
        self.tracks = keep
        sp = [math.hypot(tr.vx, tr.vy) for tr in self.tracks if tr.fitted]
        if sp:
            self.speed = float(np.median(sp))

    # -------------------------------------------------------------- tap --
    def _tap(self, t: float, angle: float) -> None:
        self.pending = True
        self.taps += 1
        info = {"sent": t, "angle": angle, "dir": self.direction}
        self.tap_info = info

        def run() -> None:
            info["rt"] = self.dev.tap_w3c(*PLAY_TAP)
            info["done"] = time.perf_counter()
        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------- step --
    def step(self, jpeg: bytes, t: float) -> bool:
        """Process one frame. Returns False once the planet is gone."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if self.geo is None:
            g = find_geometry(img)
            if g is None:
                return True
            self.geo = g
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        near = None
        if self.hist and t - self.hist[-1][0] < 0.5:
            near = self.hist[-1][1] + self.direction * self.omega * (t - self.hist[-1][0])
        ang = find_planet(hsv, self.geo, near)
        row = {"t": t}
        if self.log_dir:
            self.frames.append(jpeg)
        if ang is None:
            self.log.append(row)
            return not (self.hist and t - self.hist[-1][0] > 0.8)
        self._update_planet(t, ang)
        self._update_tracks(t, find_obstacles(img, hsv, self.geo, ang))
        now = time.perf_counter()
        angle = self.hist[-1][1] + self.direction * self.omega * (now - t)
        row.update(a=round(self.hist[-1][1], 3), d=self.direction, w=round(self.omega, 3),
                   L=round(self.p.latency, 3))
        # A tap that never produced a reversal stops blocking after a while.
        ti = self.tap_info
        if self.pending and ti and "done" in ti and now - ti["done"] > 0.3:
            self.pending = False
            ti["missed"] = True
        if self.direction and not self.pending:
            obs = []
            for tr in self.tracks:
                x, y = tr.predict(now)
                obs.append((x, y, tr.vx, tr.vy, tr.rad))
            row["obs"] = [[round(v, 1) for v in o] for o in obs]
            go, info = decide(angle, self.direction, self.omega, self.geo.ring, obs, self.p)
            row["plan"] = info
            if go:
                self._tap(now, angle)
                row["tap"] = True
        self.log.append(row)
        return True

    def dump(self, name: str) -> None:
        if not self.log_dir:
            return
        d = os.path.join(self.log_dir, name)
        os.makedirs(d, exist_ok=True)
        for i, j in enumerate(self.frames):
            with open(os.path.join(d, f"{i:05d}.jpg"), "wb") as f:
                f.write(j)
        with open(os.path.join(d, "log.json"), "w") as f:
            json.dump({"geo": vars(self.geo) if self.geo else None, "rows": self.log},
                      f, default=float)


# ------------------------------------------------------------ screens --
def screenshot(dev: Device) -> np.ndarray:
    r = dev.http.get(f"{dev.wda}/screenshot", timeout=30)
    png = base64.b64decode(r.json()["value"])
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def at_practice_lobby(dev: Device) -> bool:
    """True only if the big button really reads "Practice Game"."""
    tpl = cv2.imread(os.path.join(ASSETS, "practice_button.png"))
    shot = screenshot(dev)
    h = shot.shape[0]
    region = shot[int(0.75 * h):int(0.92 * h)]
    if region.shape[1] < tpl.shape[1]:
        return False
    return float(cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED).max()) > 0.9


def goto_lobby(dev: Device, tries: int = 6) -> bool:
    for _ in range(tries):
        if at_practice_lobby(dev):
            return True
        img, _, _ = dev.frame()
        if img is not None and find_geometry(img) is not None:
            dev.tap(*GAME_OVER_TAP)       # "GAME OVER / tap to continue"
        else:
            dev.tap(*SCORE_TAP)           # score card "Tap to continue"
        time.sleep(3.0)
    return at_practice_lobby(dev)


def play_one(dev: Device, params: Params, log_dir: Optional[str], name: str) -> float:
    dev.tap(*START_BUTTON)
    game = Game(dev, params, log_dir)
    seq, start, first, last, nudged = 0, time.perf_counter(), None, None, 0.0
    while True:
        jpeg, t, seq = dev.raw_frame(seq)
        if jpeg is None:
            continue
        alive = game.step(jpeg, t)
        if game.direction:
            first = first or t
            last = game.hist[-1][0]
        elif game.hist and t - game.hist[0][0] > 0.6 and t - nudged > 2.5:
            # Planet visible but parked: this is the "TAP TO START" screen.
            nudged = t
            dev.tap_w3c(*PLAY_TAP)
        if not alive or (first is None and time.perf_counter() - start > 25):
            break
    game.dump(name)
    lat = [round(r.get("L", 0), 2) for r in game.log[-1:]]
    survived = (last - first) if first else 0.0
    print(f"{name}: survived ~{survived:.1f}s, {game.taps} taps, latency est {lat}")
    return survived


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--log", default=None, help="directory for frames + decision logs")
    ap.add_argument("--latency", type=float, default=0.30)
    a = ap.parse_args()
    dev = Device()
    time.sleep(0.5)
    results = []
    for g in range(a.games):
        if not goto_lobby(dev):
            raise SystemExit("Not on the Orbital practice lobby; open it and retry.")
        results.append(play_one(dev, Params(latency=a.latency), a.log, f"game{g:02d}"))
        time.sleep(2.0)
    goto_lobby(dev)
    print("survival times:", [round(r, 1) for r in results])


if __name__ == "__main__":
    main()
