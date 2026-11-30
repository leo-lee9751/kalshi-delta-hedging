"""Find the planet and the obstacles in a (scaled-down) game frame."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Geometry:
    cx: float      # black-hole centre, frame pixels
    cy: float
    ring: float    # radius of the planet's orbit, frame pixels


def find_geometry(frame: np.ndarray) -> Optional[Geometry]:
    """Locate the accretion disk (the big red/pink circle)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] > 150) | (hsv[..., 0] < 10)) & (hsv[..., 1] > 80)
           & (hsv[..., 2] > 80)).astype(np.uint8)
    n, _, stats, cent = cv2.connectedComponentsWithStats(red)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[k]
    if w < 0.3 * frame.shape[1] or abs(w - h) > 0.08 * max(w, h):
        return None
    cx, cy, disk = x + w / 2.0, y + h / 2.0, (w + h) / 4.0
    # The orbit radius is read off the planet itself (the disk's red area is a
    # poor proxy: its rim is purple and it glows).
    blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 118) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)
    ys, xs = np.nonzero(blue)
    d = np.hypot(xs - cx, ys - cy)
    d = d[(d > 0.9 * disk) & (d < 1.5 * disk)]
    if len(d) < 8:
        return None
    return Geometry(cx, cy, float(np.median(d)))


def find_planet(hsv: np.ndarray, geo: Geometry,
                near: Optional[float] = None) -> Optional[float]:
    """Angle (radians, atan2(y, x) in image coords) of the blue planet.

    ``near`` is where the planet is expected; blue pixels far from it (a blue
    obstacle crossing the orbit) are then ignored.
    """
    r = int(geo.ring * 1.25)
    x0, y0 = max(int(geo.cx) - r, 0), max(int(geo.cy) - r, 0)
    sub = hsv[y0:int(geo.cy) + r, x0:int(geo.cx) + r]
    blue = (sub[..., 0] > 95) & (sub[..., 0] < 118) & (sub[..., 1] > 120) & (sub[..., 2] > 120)
    ys, xs = np.nonzero(blue)
    if len(xs) < 8:
        return None
    dx, dy = xs + x0 - geo.cx, ys + y0 - geo.cy
    d = np.hypot(dx, dy)
    keep = (d > 0.85 * geo.ring) & (d < 1.15 * geo.ring)
    if near is not None:
        diff = np.abs((np.arctan2(dy, dx) - near + math.pi) % (2 * math.pi) - math.pi)
        keep &= diff < 0.9
    if keep.sum() < 8:
        return None
    return math.atan2(float(np.median(dy[keep])), float(np.median(dx[keep])))


@dataclass
class Blob:
    x: float       # relative to the black-hole centre, frame pixels
    y: float
    rad: float     # radius of the enclosing circle, frame pixels
    edge: bool = False   # touches the frame border (only partly visible)


def find_obstacles(frame: np.ndarray, hsv: np.ndarray, geo: Geometry,
                   planet: Optional[float]) -> List[Blob]:
    """Bright, coloured blobs outside the disk that are not the planet."""
    h, w = hsv.shape[:2]
    mask = ((hsv[..., 2] > 110) & (hsv[..., 1] > 60)).astype(np.uint8)
    mask[: int(0.09 * h)] = 0                      # timer pill
    cv2.circle(mask, (int(round(geo.cx)), int(round(geo.cy))),
               int(geo.ring * 0.93), 0, -1)        # the disk itself
    if planet is not None:
        px = geo.cx + geo.ring * math.cos(planet)
        py = geo.cy + geo.ring * math.sin(planet)
        cv2.circle(mask, (int(round(px)), int(round(py))), int(geo.ring * 0.16), 0, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
    out: List[Blob] = []
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area < 12:                              # stars
            continue
        edge = x <= 1 or y <= int(0.09 * h) + 1 or x + bw >= w - 1 or y + bh >= h - 1
        out.append(Blob(cent[k][0] - geo.cx, cent[k][1] - geo.cy,
                        max(math.sqrt(area / math.pi), min(bw, bh) / 2.0), edge))
    return out
