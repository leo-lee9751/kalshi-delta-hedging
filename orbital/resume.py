"""Play the round that is already on screen (e.g. sitting at TAP TO START)."""
import sys, time
from .bot import Game, PLAY_TAP
from .device import Device
from .planner import Params

def main():
    log = sys.argv[1] if len(sys.argv) > 1 else None
    dev = Device(); time.sleep(0.5)
    g = Game(dev, Params(), log)
    seq, first, last, nudged, start = 0, None, None, 0.0, time.perf_counter()
    while True:
        jpeg, t, seq = dev.raw_frame(seq)
        if jpeg is None:
            continue
        alive = g.step(jpeg, t)
        if g.direction:
            first = first or t; last = g.hist[-1][0]
        elif g.hist and t - g.hist[0][0] > 0.6 and t - nudged > 2.5:
            nudged = t; dev.tap_w3c(*PLAY_TAP)
        if not alive or (first is None and time.perf_counter() - start > 25):
            break
    g.dump("game")
    print(f"survived ~{(last - first) if first else 0:.1f}s taps {g.taps} "
          f"latency {g.p.latency:.2f} ring {g.geo.ring if g.geo else None} omega {g.omega:.2f}")
    print("tap latencies:", g.lat_log)

if __name__ == "__main__":
    main()
