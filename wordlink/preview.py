"""Local, screenshot-only practice preview. Never sends input to the phone."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = Path(__file__).resolve().parent
DEFAULT_STATE_DIR = Path(os.environ.get('WORDLINK_PREVIEW_STATE', str(Path.cwd() / '.wordlink-preview')))
os.environ.setdefault('OMP_THREAD_LIMIT', '1')

import cv2
cv2.setNumThreads(1)  # Avoid competing with capture/OCR on a heavily loaded PC.
import numpy as np
import pytesseract
from wordlink.dictionary import load_trie
from wordlink.screen import UsbClient
from wordlink.solver import Board, Solver
from wordlink.vision import GridRegion

CACHE = DEFAULT_STATE_DIR / 'letters.npz'
PRACTICE_WORDS = HERE / 'data' / 'practice-words.txt'


def tile_glyph(cell, cw, ch):
    if not cell.size:
        return None
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    border = np.concatenate((gray[:3].ravel(), gray[-3:].ravel(), gray[:, :3].ravel(), gray[:, -3:].ravel()))
    background = float(np.median(border))
    # Selected tiles can have dark backgrounds and white lettering. Compare
    # both polarities to the tile background, preserving the normal mask.
    masks = ((gray < min(85, background-40)).astype(np.uint8)*255,
             (gray > max(160, background+40)).astype(np.uint8)*255)
    for mask in masks:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            continue
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        main_area = stats[idx, cv2.CC_STAT_AREA]
        # Keep both components of Qu; score dots sit below this crop.
        keep = [i for i in range(1, count)
                if stats[i, cv2.CC_STAT_AREA] >= max(30, main_area*.10)
                and stats[i, cv2.CC_STAT_HEIGHT] >= ch*.12]
        if not keep:
            continue
        combined = np.isin(labels, keep).astype(np.uint8)*255
        gx, gy, gw, gh = cv2.boundingRect(combined)
        area = int(np.count_nonzero(combined))
        if area < 65 or gh < ch*.22 or area > cell.shape[0]*cell.shape[1]*.65:
            continue
        if abs(gx+gw/2-cell.shape[1]/2) > cw*.10 or abs(gy+gh/2+ch*.17-ch*.45) > ch*.08:
            continue
        letter = combined[gy:gy+gh, gx:gx+gw]
        scale = min(40/gw, 48/gh)
        resized = cv2.resize(letter, (max(1, round(gw*scale)), max(1, round(gh*scale))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((56, 48), dtype=np.uint8)
        hh, ww = resized.shape
        yy, xx = (56-hh)//2, (48-ww)//2
        canvas[yy:yy+hh, xx:xx+ww] = resized
        return canvas
    return None


def extract_glyphs(image, region, partial=False):
    """Read normal/selected letters; optionally retain unobscured tile evidence."""
    glyphs = []
    cw, ch = region.width / 4, region.height / 4
    for row in range(4):
        for col in range(4):
            x, y = region.left + col * cw, region.top + row * ch
            cell = image[int(y + ch*.17):int(y + ch*.68), int(x + cw*.20):int(x + cw*.80)]
            glyphs.append(tile_glyph(cell, cw, ch))
    if partial:
        return glyphs
    return np.stack(glyphs) if all(g is not None for g in glyphs) else None


def same_board(a, b):
    return a is not None and b is not None and bool(np.max(np.mean(np.abs(a.astype(np.float32)-b.astype(np.float32)), axis=(1, 2))/255) < .045)


class LetterReader:
    def __init__(self, cache_path=None):
        self.cache_path = Path(cache_path) if cache_path is not None else CACHE
        self.templates, self.letters = [], []
        self.pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix='letter')
        if self.cache_path.exists():
            data = np.load(self.cache_path, allow_pickle=False)
            self.templates = list(data['glyphs'])
            self.letters = list(data['letters'])
        self.refresh_lookup()

    def refresh_lookup(self):
        # One atomic snapshot: the capture and OCR threads never see half an update.
        self.lookup = (np.array(self.templates, dtype=np.float32), tuple(self.letters))

    def match(self, glyph, threshold, margin=.004):
        templates, letters = self.lookup
        if not letters:
            return None
        distances = np.mean(np.abs(templates-glyph.astype(np.float32)), axis=(1, 2))/255
        best = int(np.argmin(distances))
        if distances[best] >= threshold:
            return None
        rival = min((d for d, letter in zip(distances, letters) if letter != letters[best]), default=1.)
        return str(letters[best]) if rival-distances[best] >= margin else None

    def cached(self, glyphs):
        """Strict, fast path: all sixteen settled glyphs must be known unambiguously."""
        letters = [self.match(glyph, .035, .008) for glyph in glyphs]
        return letters if all(letters) else None

    def seed(self, image, region, text):
        glyphs = extract_glyphs(image, region)
        if glyphs is None or len(text) != 16:
            raise ValueError('A seed must contain a clear 16-letter board')
        for glyph, letter in zip(glyphs, text):
            self.templates.append(glyph)
            self.letters.append(letter)
        self.save()

    def save(self):
        self.refresh_lookup()
        if self.templates:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_path, glyphs=np.array(self.templates[-256:]), letters=np.array(self.letters[-256:]))

    @staticmethod
    def ocr(glyph):
        ys, xs = np.nonzero(glyph > 100)
        if not len(xs):
            return '?'
        if (xs.max()-xs.min()+1)/(ys.max()-ys.min()+1) < .26:
            return 'I'
        padded = cv2.copyMakeBorder(255-glyph, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        padded = cv2.resize(padded, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        wide = (xs.max()-xs.min()+1)/(ys.max()-ys.min()+1) > .95
        for psm in ((7, 6, 10) if wide else (10, 6)):
            data = pytesseract.image_to_data(padded, config=f'--psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz', output_type=pytesseract.Output.DICT)
            tokens = [text.upper() for text, conf in zip(data['text'], data['conf'])
                      if text.isalpha() and float(conf) >= 25]
            combined_text = ''.join(tokens)
            if combined_text == 'QU' or (len(combined_text) == 1 and combined_text in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
                return combined_text
        return '?'

    def read(self, glyphs):
        letters = ['?'] * 16
        unknown = []
        for idx, glyph in enumerate(glyphs):
            match = self.match(glyph, .035)
            if match:
                letters[idx] = match
                continue
            unknown.append(idx)
        futures = [(idx, self.pool.submit(self.ocr, glyphs[idx])) for idx in unknown]
        for idx, future in futures:
            letters[idx] = future.result()
            if letters[idx] != '?':
                self.templates.append(glyphs[idx])
                self.letters.append(letters[idx])
        if futures:
            self.save()
        return letters


class Preview:
    def __init__(self, region, state_dir=None, udid=None):
        self.region = region
        self.udid = udid
        self.state_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
        self.reader = LetterReader(self.state_dir / "letters.npz")
        self.solver = Solver(load_trie(str(PRACTICE_WORDS)), min_length=3)
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.jobs = queue.Queue(maxsize=1)
        self.revision = 0
        self.generation = 0
        self.candidate = None
        self.stable = 0
        self.submitted = -1
        self.last_good = None
        self.change_started = None
        self.state = dict(status='Connecting to your iPhone…', connected=False, frame=None, best=None, board=None, alternatives=[], capture_ms=None, solve_ms=None, update_ms=None, generation=0, name_filter=True, app='wordlink-preview')

    def publish(self, **updates):
        with self.condition:
            self.state.update(updates)
            self.revision += 1
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(self.state)

    def finish_recommendation(self, generation, glyphs, letters, started, notify=True):
        board = Board([letters[i:i+4] for i in range(0, 16, 4)])
        solutions = self.solver.solve(board) if '?' not in letters else []
        with self.condition:
            if generation != self.generation:
                return
            best = solutions[0] if solutions else None
            self.last_good = glyphs if '?' not in letters else None
            updates = dict(best=dict(word=best.word, path=best.path, score=best.score) if best else None,
                           board=board.grid, alternatives=[s.word for s in solutions[1:7]],
                           solve_ms=round((time.monotonic()-started)*1000),
                           update_ms=round((time.monotonic()-self.change_started)*1000) if self.change_started else None,
                           status='Live · best word ready' if best else ('Reading letters…' if '?' in letters else 'No words found on this board'))
            if notify:
                self.publish(**updates)
            else:
                # The capture loop publishes this result together with its frame,
                # avoiding an extra queue hop and a duplicate image transmission.
                self.state.update(updates)
            if '?' in letters:
                self.submitted = -1

    def worker(self):
        while not self.stop.is_set():
            try:
                job = self.jobs.get(timeout=.5)
                generation, glyphs = job[:2]
                cached_letters = job[2] if len(job) > 2 else None
            except queue.Empty:
                continue
            started = time.monotonic()
            try:
                letters = cached_letters if cached_letters is not None else self.reader.read(glyphs)
                self.finish_recommendation(generation, glyphs, letters, started)
            except Exception as exc:
                with self.condition:
                    if generation == self.generation:
                        self.publish(best=None, status=f'Reading paused: {type(exc).__name__}')
                        self.submitted = -1

    def invalidate(self):
        with self.condition:
            self.generation += 1
            self.state.update(best=None, board=None, alternatives=[], generation=self.generation, update_ms=None)

    def matches_displayed_board(self, observed):
        """Keep the route during selection while visible letters still agree.

        Any readable changed tile rejects the old route immediately. A finger
        may cover some tiles, but at least half the board must remain readable.
        """
        with self.condition:
            if not self.state['best'] or self.last_good is None:
                return False
            visible = [(i, glyph) for i, glyph in enumerate(observed) if glyph is not None]
            if len(visible) < 8:
                return False
            letters = [letter for row in self.state['board'] for letter in row]
            for i, glyph in visible:
                distance = float(np.mean(np.abs(glyph.astype(np.float32)-self.last_good[i].astype(np.float32)))/255)
                if distance >= .045 and self.reader.match(glyph, .035, .008) != letters[i]:
                    return False
            return True

    def capture(self):
        client = UsbClient(udid=self.udid, timeout=35, prefetch=True)
        failures = 0
        try:
            while not self.stop.is_set():
                try:
                    started = time.monotonic()
                    image = client.screenshot()
                    started = getattr(client, 'frame_capture_started', None) or started
                    capture_ms = round((time.monotonic()-started)*1000)
                    frame_started_at = round((time.time()-(time.monotonic()-started))*1000)
                    r = self.region
                    x, y = max(0, r.left-16), max(0, r.top-16)
                    right, bottom = min(image.shape[1], r.left+r.width+16), min(image.shape[0], r.top+r.height+16)
                    crop = image[y:bottom, x:right]
                    small = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)
                    _, encoded = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 78])
                    observed = extract_glyphs(image, r, partial=True)
                    glyphs = np.stack(observed) if all(g is not None for g in observed) else None
                    failures = 0
                    if self.matches_displayed_board(observed):
                        self.publish(frame_started=started, frame_started_at=frame_started_at, frame=base64.b64encode(encoded).decode(), connected=True, capture_ms=capture_ms,
                                     capture_mode=getattr(client, 'capture_mode', 'unknown'), status='Live · best word ready')
                        continue
                    if glyphs is None:
                        if self.candidate is not None:
                            self.invalidate()
                        self.candidate, self.stable = None, 0
                        self.publish(frame_started=started, frame_started_at=frame_started_at, frame=base64.b64encode(encoded).decode(), connected=True, capture_ms=capture_ms, capture_mode=getattr(client, 'capture_mode', 'unknown'),
                                     best=None, alternatives=[], board=None, status='Open a practice board on your iPhone')
                        continue
                    with self.condition:
                        if not same_board(self.candidate, glyphs):
                            self.invalidate()
                            self.candidate, self.stable = glyphs, 1
                            self.change_started = started
                            self.state['status'] = 'Board changed · reading…'
                        else:
                            self.stable += 1
                        cached_letters = self.reader.cached(glyphs) if self.submitted != self.generation else None
                        if (cached_letters is not None or self.stable >= 2) and self.submitted != self.generation:
                            self.submitted = self.generation
                            if cached_letters is not None:
                                self.finish_recommendation(self.generation, glyphs, cached_letters,
                                                           time.monotonic(), notify=False)
                            else:
                                job = (self.generation, glyphs.copy(), None)
                                try:
                                    self.jobs.get_nowait()
                                except queue.Empty:
                                    pass
                                self.jobs.put_nowait(job)
                        self.publish(frame_started=started, frame_started_at=frame_started_at, frame=base64.b64encode(encoded).decode(), connected=True, capture_ms=capture_ms, capture_mode=getattr(client, 'capture_mode', 'unknown'),
                                     geometry=dict(left=(r.left-x)/(right-x), top=(r.top-y)/(bottom-y), width=r.width/(right-x), height=r.height/(bottom-y)))
                except Exception as exc:
                    failures += 1
                    self.invalidate()
                    self.candidate, self.stable = None, 0
                    self.publish(connected=False, best=None, status='Reconnect and unlock your iPhone · retrying…')
                    print(f'Capture retry {failures}: {exc}', flush=True)
                    client.reset_session()
                    self.stop.wait(min(1 + failures, 5))
        finally:
            client.close()
            self.publish(connected=False, best=None, status='Preview stopped')


def serve(preview, port):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True

        def handle(self):
            try:
                super().handle()
            except (ConnectionError, OSError):
                pass

        def log_message(self, *_):
            pass

        def send(self, payload, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == '/':
                self.send((HERE / 'preview.html').read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/api/status':
                state = preview.snapshot()
                state.pop('frame', None)
                self.send(json.dumps(state).encode(), 'application/json')
            elif self.path == '/events':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'keep-alive')
                self.end_headers()
                revision = -1
                try:
                    while not preview.stop.is_set():
                        with preview.condition:
                            preview.condition.wait_for(lambda: preview.revision != revision or preview.stop.is_set(), timeout=3)
                            revision = preview.revision
                            payload = json.dumps(preview.state)
                        self.wfile.write(f'data: {payload}\n\n'.encode())
                        self.wfile.flush()
                    self.wfile.write(b'event: stopped\ndata: {}\n\n')
                    self.wfile.flush()
                    self.close_connection = True
                except (ConnectionError, OSError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != '/stop':
                self.send_error(404)
                return
            if self.headers.get('Origin') not in (f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
                self.send_error(403)
                return
            self.send(b'{}', 'application/json')
            preview.stop.set()
            with preview.condition:
                preview.condition.notify_all()
            threading.Thread(target=server.shutdown, daemon=True).start()

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=preview.worker, daemon=True)
    capture = threading.Thread(target=preview.capture, daemon=True)
    worker.start()
    capture.start()
    print(f'Preview ready: http://127.0.0.1:{port}', flush=True)
    try:
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        preview.stop.set()
    finally:
        preview.stop.set()
        with preview.condition:
            preview.condition.notify_all()
        capture.join(timeout=5)
        worker.join(timeout=2)
        preview.reader.pool.shutdown(wait=False, cancel_futures=True)
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Live screenshot-only iPhone practice preview; never sends taps or swipes.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--region', help='Tile bounds LEFT,TOP,WIDTH,HEIGHT; saved for the next launch.')
    parser.add_argument('--state-dir', type=Path, default=DEFAULT_STATE_DIR, help='Local pairing, calibration, and letter-cache directory.')
    parser.add_argument('--udid', help='Select an iPhone when more than one is connected.')
    options = parser.parse_args(argv)
    state_dir = options.state_dir.resolve()
    region_file = state_dir / 'region.txt'
    region_text = options.region or (region_file.read_text().strip() if region_file.exists() else None)
    if not region_text:
        parser.error('Calibrate first, then supply --region LEFT,TOP,WIDTH,HEIGHT.')
    try:
        values = [int(value) for value in region_text.split(',')]
        if len(values) != 4 or min(values[:2]) < 0 or min(values[2:]) <= 0:
            raise ValueError
    except ValueError:
        parser.error('--region must contain nonnegative LEFT,TOP and positive WIDTH,HEIGHT.')
    if not 1 <= options.port <= 65535:
        parser.error('--port must be between 1 and 65535.')
    state_dir.mkdir(parents=True, exist_ok=True)
    region_file.write_text(','.join(map(str, values)))
    os.environ['WORDLINK_STATE_DIR'] = str(state_dir / 'phone')
    from ._device_cli import configure_state
    configure_state()
    serve(Preview(GridRegion(*values, 4, 4), state_dir=state_dir, udid=options.udid), options.port)


if __name__ == '__main__':
    main()
