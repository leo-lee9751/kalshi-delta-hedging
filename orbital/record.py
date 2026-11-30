"""Record a practice round (frames + tap times) for offline analysis.

    python3.11 -m orbital.record OUT_DIR [--taps 1.0] [--start]
"""
import argparse, json, os, random, threading, time
from .device import Device

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--taps", type=float, default=0.0,
                    help="mean seconds between random taps (0 = never tap)")
    ap.add_argument("--start", action="store_true", help="tap Practice Game first")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--method", default="tap")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = Device()
    taps = []
    if a.start:
        d.tap(195, 715)
    t0 = time.perf_counter()
    def tapper():
        while a.taps and time.perf_counter() - t0 < a.seconds:
            time.sleep(random.uniform(0.4, 1.6) * a.taps)
            ts = time.perf_counter(); rt = (d.tap if a.method == "tap" else d.tap_w3c)(195, 700)
            taps.append({"sent": ts, "rt": rt})
    threading.Thread(target=tapper, daemon=True).start()
    seq, meta = 0, []
    while time.perf_counter() - t0 < a.seconds:
        jpeg, stamp, seq = d.raw_frame(seq)
        if jpeg is None: continue
        with open(os.path.join(a.out, f"{len(meta):05d}.jpg"), "wb") as f: f.write(jpeg)
        meta.append(stamp)
    json.dump({"frames": meta, "taps": taps}, open(os.path.join(a.out, "meta.json"), "w"))
    dur = meta[-1] - meta[0]
    print(f"{len(meta)} frames in {dur:.1f}s = {len(meta)/dur:.1f} fps; taps:",
          [round(t["rt"], 3) for t in taps])

if __name__ == "__main__":
    main()
