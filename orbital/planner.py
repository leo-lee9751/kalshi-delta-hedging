"""Decide, each frame, whether to tap now.

The planet moves on a fixed circle at constant angular speed and a tap reverses
it after a latency. Obstacles are extrapolated in straight lines. Time and
angle are discretised so the planet moves exactly one angle bin per time step;
a backward dynamic programme then gives, for every (step, angle, direction,
tap-cooldown), how long the planet can still survive. "Tap now" and "wait" are
compared by that survival time, first against obstacles inflated by a safety
margin and, if that ties, against their real size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class Params:
    latency: float = 0.30        # tap sent -> orbit reverses, seconds
    jitter: float = 0.06         # +/- uncertainty on that latency
    cooldown: float = 0.50       # minimum time between two reversals
    horizon: float = 2.7
    step: float = 0.03
    planet_radius: float = 7.0   # frame pixels
    margin: float = 8.0          # extra clearance for the cautious pass
    time_margin: float = 0.06    # obstacles treated as early/late by this much
    slack: float = 0.25          # tap once waiting this much longer would be fatal


def _solve(danger: np.ndarray, cool: int) -> np.ndarray:
    """danger[k, a] -> S[k, c, dir, a]: steps survivable from that state.

    c is the remaining tap cooldown in steps (0 = may reverse now); dir 0 moves
    towards higher angle bins, dir 1 towards lower ones.
    """
    K, NA = danger.shape
    S = np.zeros((K, cool + 1, 2, NA), dtype=np.int16)
    S[K - 1] = np.where(danger[K - 1], 0, 1)[None, None, :]
    fwd = (np.arange(NA) + 1) % NA
    bwd = (np.arange(NA) - 1) % NA
    safe = (~danger).astype(np.int16)
    best = np.empty((cool + 1, 2, NA), dtype=np.int16)
    for k in range(K - 2, -1, -1):
        nxt = S[k + 1]
        up = nxt[:, 0, fwd]          # keep going up
        down = nxt[:, 1, bwd]        # keep going down
        best[1:, 0] = up[:-1]
        best[1:, 1] = down[:-1]
        best[0, 0] = np.maximum(up[0], nxt[cool, 1, bwd])
        best[0, 1] = np.maximum(down[0], nxt[cool, 0, fwd])
        best += 1
        best *= safe[k]
        S[k] = best
    return S


def decide(angle: float, direction: int, omega: float, ring: float,
           obstacles: Sequence[Tuple[float, float, float, float, float]],
           p: Params) -> Tuple[bool, dict]:
    """obstacles: (x, y, vx, vy, radius) relative to the centre, at time now."""
    NA = max(60, int(round(2 * math.pi / (omega * p.step))))
    dt = 2 * math.pi / (NA * omega)
    K = int(p.horizon / dt) + 1
    ts = np.arange(K) * dt
    bins = np.arange(NA) * (2 * math.pi / NA)
    P = ring * np.stack([np.cos(bins), np.sin(bins)], axis=1)
    tight = np.zeros((K, NA), dtype=bool)
    wide = np.zeros((K, NA), dtype=bool)
    for x, y, vx, vy, rad in obstacles:
        pos = np.stack([x + vx * ts, y + vy * ts], axis=1)
        dist = np.linalg.norm(pos[:, None, :] - P[None, :, :], axis=2)
        tight |= dist < rad + p.planet_radius + 2.0
        wide |= dist < rad + p.planet_radius + p.margin
    w = int(round(p.time_margin / dt))
    if w:
        base = wide.copy()
        for s in range(1, w + 1):
            wide[s:] |= base[:-s]
            wide[:-s] |= base[s:]
    if not wide.any():
        return False, {"clear": True}
    cool = max(1, int(round(p.cooldown / dt)))
    a0 = int(round(angle / (2 * math.pi / NA))) % NA
    di = 0 if direction > 0 else 1
    kL = int(round(p.latency / dt))
    j = int(round(p.jitter / dt))

    slack = min(cool, max(2, int(round(p.slack / dt))))

    def score(S: np.ndarray) -> Tuple[int, int, int]:
        """Death step if we tap now / wait a moment / wait for `slack`."""
        tap = []
        for kk in (max(kL - j, 0), kL, kL + j):
            a = (a0 + direction * kk) % NA
            tap.append(kk + int(S[kk, cool, 1 - di, a]))
        a = (a0 + direction * kL) % NA
        return (min(tap), kL + int(S[kL, min(2, cool), di, a]),
                kL + int(S[kL, slack, di, a]))

    tap, soon, late = score(_solve(wide, cool))
    info = {"tap": tap, "soon": soon, "late": late, "K": K}
    if late >= K:                    # nothing forces a move yet
        return False, info
    if tap != soon:
        return tap > soon, info
    if tap >= K:                     # tapping is safe; waiting much longer is not
        return True, info
    tap, soon, late = score(_solve(tight, cool))
    info.update(tap_t=tap, soon_t=soon, late_t=late)
    if late >= K:
        return False, info
    return tap >= soon, info
