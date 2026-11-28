"""Screenshot-only preview tests; synthetic boards, no phone or OCR binary needed."""
import threading
import time

import pytest

pytest.importorskip('cv2')
pytest.importorskip('numpy')
pytest.importorskip('pytesseract')

from wordlink import preview as p
from wordlink.solver import Board, valid_path


FIRST = ['RTUM', 'RONP', 'LUOT', 'YOEA']
SECOND = ['EHIP', 'LLSO', 'IACR', 'BNEH']


@pytest.fixture
def region():
    return p.GridRegion(100, 200, 960, 960, 4, 4)


def board_image(rows, region):
    image = p.np.full((1400, 1200, 3), 210, dtype=p.np.uint8)
    for row in range(4):
        for col in range(4):
            letter = rows[row][col]
            (width, height), _ = p.cv2.getTextSize(letter, p.cv2.FONT_HERSHEY_SIMPLEX, 3.3, 6)
            x = round(region.left+(col+.5)*240-width/2)
            y = round(region.top+(row+.45)*240+height/2)
            p.cv2.putText(image, letter, (x, y), p.cv2.FONT_HERSHEY_SIMPLEX, 3.3, (0, 0, 0), 6, p.cv2.LINE_AA)
    return image


@pytest.fixture
def app(tmp_path, region):
    preview = p.Preview(region, state_dir=tmp_path)
    for rows in (FIRST, SECOND):
        preview.reader.seed(board_image(rows, region), region, ''.join(rows))
    yield preview
    preview.stop.set()
    preview.reader.pool.shutdown(wait=True)


def wait_best(preview, word):
    deadline = time.monotonic()+3
    while time.monotonic() < deadline:
        state = preview.snapshot()
        if state['best'] and state['best']['word'] == word:
            return state
        time.sleep(.01)
    pytest.fail(f'Expected {word}, received {preview.snapshot().get("best")}')


def test_cached_letters_and_changed_board(app, region):
    glyphs = p.extract_glyphs(board_image(FIRST, region), region)
    assert ''.join(app.reader.cached(glyphs)) == ''.join(FIRST)
    assert p.same_board(glyphs, glyphs.copy())
    assert not p.same_board(glyphs, p.extract_glyphs(board_image(SECOND, region), region))


def test_confident_cached_variants_do_not_force_an_extra_frame(app, region):
    glyphs = p.extract_glyphs(board_image(FIRST, region), region)
    variant = glyphs.copy()
    pixels = p.np.random.default_rng(42).choice(56*48, 65, replace=False)
    variant[0].flat[pixels] = 255-variant[0].flat[pixels]
    assert p.np.mean(p.np.abs(variant[0].astype(float)-glyphs[0]))/255 > .018
    assert app.reader.cached(variant) == list(''.join(FIRST))


def test_ambiguous_cached_letters_do_not_use_instant_path(tmp_path):
    reader = p.LetterReader(tmp_path/'letters.npz')
    try:
        glyph = p.np.zeros((56, 48), dtype=p.np.uint8)
        glyph[10:45, 15:22] = 255
        reader.templates = [glyph, glyph.copy()]
        reader.letters = ['I', 'L']
        reader.refresh_lookup()
        assert reader.cached(p.np.stack([glyph]*16)) is None
    finally:
        reader.pool.shutdown()


def test_qu_tile_keeps_both_glyphs_and_one_tile_path(tmp_path, region):
    rows = [['Qu', 'E', 'S', 'T'], list('RONP'), list('LUOT'), list('YOEA')]
    image = board_image(rows, region)
    glyphs = p.extract_glyphs(image, region)
    assert glyphs is not None
    letters = [letter.upper() for row in rows for letter in row]
    reader = p.LetterReader(tmp_path/'qu-letters.npz')
    try:
        reader.seed(image, region, letters)
        assert reader.cached(glyphs) == letters
        assert p.np.count_nonzero(glyphs[0]) > 0
    finally:
        reader.pool.shutdown()
    board = Board([letters[i:i+4] for i in range(0, 16, 4)])
    quest = next(s for s in p.Solver(p.load_trie(str(p.PRACTICE_WORDS))).solve(board) if s.word == 'QUEST')
    assert len(quest.path) == 4
    assert valid_path(quest.path)


def test_ocr_accepts_qu_as_single_tile(monkeypatch):
    glyph = p.np.zeros((56,48), dtype=p.np.uint8)
    glyph[10:45, 5:40] = 255
    monkeypatch.setattr(p.pytesseract, 'image_to_data', lambda *a, **k: {'text':['', 'Qu'], 'conf':[-1, 95]})
    assert p.LetterReader.ocr(glyph) == 'QU'


def test_blank_screen_is_not_a_board(region):
    assert p.extract_glyphs(p.np.zeros((1400, 1200, 3), dtype=p.np.uint8), region) is None


def test_name_filter_preserves_ordinary_words():
    words = set(p.PRACTICE_WORDS.read_text().split())
    assert {'ROSE', 'WILL', 'MAY', 'POORLY', 'INSTALLER', 'RETAINS'} <= words
    assert not {'ABIGAIL', 'JOHN', 'JANE', 'PARIS', 'ROMEO', 'ALAN', 'ANNA', 'BACH'} & words


def test_best_path_spells_word_without_reusing_cells(app):
    board = Board.from_lines(FIRST)
    best = app.solver.solve(board)[0]
    assert best.word == 'POORLY'
    assert ''.join(board.grid[r][c] for r, c in best.path) == best.word
    assert valid_path(best.path)


def test_old_ocr_cannot_restore_stale_outline(app, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def slow_read(_):
        entered.set()
        release.wait(3)
        return list(''.join(FIRST))
    monkeypatch.setattr(app.reader, 'read', slow_read)
    worker = threading.Thread(target=app.worker, daemon=True)
    worker.start()
    app.jobs.put((0, p.np.zeros((16, 56, 48), dtype=p.np.uint8)))
    try:
        assert entered.wait(2)
        app.invalidate()
        release.set()
        time.sleep(.1)
        assert app.snapshot()['best'] is None
        assert app.snapshot()['generation'] == 1
    finally:
        app.stop.set()
        release.set()
        worker.join(2)


def test_known_board_needs_neither_second_capture_nor_ocr_worker(app, region, monkeypatch):
    image = board_image(FIRST, region)
    second_capture, release = threading.Event(), threading.Event()
    class GatedCamera:
        def __init__(self, **_): self.count = 0
        def screenshot(self):
            self.count += 1
            if self.count > 1:
                second_capture.set()
                release.wait(3)
            return image.copy()
        def close(self): pass
        def reset_session(self): pass
    monkeypatch.setattr(p, 'UsbClient', GatedCamera)
    capture = threading.Thread(target=app.capture, daemon=True)
    capture.start()
    try:
        assert second_capture.wait(2)
        state = wait_best(app, 'POORLY')
        assert state['update_ms'] is not None
    finally:
        app.stop.set()
        release.set()
        capture.join(2)


def test_board_reset_replaces_recommendation(app, region, monkeypatch):
    current = [board_image(FIRST, region)]
    class ScreenshotOnlyCamera:
        def __init__(self, **_): pass
        def screenshot(self):
            time.sleep(.03)
            return current[0].copy()
        def close(self): pass
        def reset_session(self): pass
    monkeypatch.setattr(p, 'UsbClient', ScreenshotOnlyCamera)
    worker = threading.Thread(target=app.worker, daemon=True)
    capture = threading.Thread(target=app.capture, daemon=True)
    worker.start()
    capture.start()
    try:
        old = wait_best(app, 'POORLY')
        current[0] = board_image(SECOND, region)
        new = wait_best(app, app.solver.solve(Board.from_lines(SECOND))[0].word)
        assert new['generation'] > old['generation']
        assert new['board'][0] == list(SECOND[0])
    finally:
        app.stop.set()
        capture.join(2)
        worker.join(2)


def test_no_clear_flag():
    from wordlink.cli import build_parser
    assert build_parser().parse_args(['show', '--no-clear']).no_clear


def test_cli_remembers_region_and_uses_local_state(tmp_path, monkeypatch):
    from wordlink import _device_cli
    monkeypatch.setenv('WORDLINK_STATE_DIR', 'unused')
    monkeypatch.setattr(_device_cli, 'configure_state', lambda: None)
    launches = []
    def fake_serve(preview, port):
        launches.append((preview.region, preview.state_dir, port))
        preview.reader.pool.shutdown()
    monkeypatch.setattr(p, 'serve', fake_serve)
    p.main(['--region', '100,200,960,960', '--state-dir', str(tmp_path), '--port', '8767'])
    p.main(['--state-dir', str(tmp_path)])
    assert (tmp_path / 'region.txt').read_text() == '100,200,960,960'
    assert launches[0] == (p.GridRegion(100, 200, 960, 960, 4, 4), tmp_path, 8767)
    assert launches[1][0] == launches[0][0]
    assert p.os.environ['WORDLINK_STATE_DIR'] == str(tmp_path / 'phone')


def test_cli_rejects_invalid_region_before_starting(tmp_path):
    with pytest.raises(SystemExit) as error:
        p.main(['--region', '0,0,-10,960', '--state-dir', str(tmp_path)])
    assert error.value.code == 2
    assert not (tmp_path / 'region.txt').exists()
