"""Tests for the WordLink solver, trie, scoring and gesture construction."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random

from wordlink.automation import (
    DragTiming,
    build_pointer_actions,
    jitter_point,
    jittered_ms,
    pixels_to_points,
)


def plain_timing(**kw):
    """DragTiming with all motion humanization off (deterministic structure)."""
    base = dict(curve=0.0, points_per_segment=1, overshoot_prob=0.0)
    base.update(kw)
    return DragTiming(**base)
from wordlink.solver import Board, Solver, score_word, valid_path
from wordlink.trie import Trie


def make_solver(words, min_length=3):
    trie = Trie.from_words(w.upper() for w in words)
    return Solver(trie, min_length=min_length)


# ---------------------------------------------------------------------------
# Trie
# ---------------------------------------------------------------------------

def test_trie_membership_and_prefix():
    t = Trie.from_words(["CAT", "CATS", "DOG"])
    assert "CAT" in t
    assert "CATS" in t
    assert "COW" not in t
    assert t.has_prefix("CA")
    assert t.has_prefix("CAT")
    assert not t.has_prefix("CB")
    assert len(t) == 3


def test_trie_dedup_counts_once():
    t = Trie()
    t.insert("CAT")
    t.insert("CAT")
    assert len(t) == 1


# ---------------------------------------------------------------------------
# Board parsing
# ---------------------------------------------------------------------------

def test_board_from_lines_char_split():
    b = Board.from_lines(["EI", "LL"])
    assert b.rows == 2 and b.cols == 2
    assert b.grid == [["E", "I"], ["L", "L"]]


def test_board_from_lines_whitespace_split():
    b = Board.from_lines(["E I T", "L L F"])
    assert b.cols == 3
    assert b.grid[0] == ["E", "I", "T"]


def test_board_rejects_ragged_rows():
    try:
        Board(["ABC", "AB"])
    except ValueError:
        return
    raise AssertionError("expected ValueError for ragged rows")


def test_board_distinct_letters():
    b = Board.from_lines(["AAB", "BCC"])
    assert b.distinct_letters == "ABC"


# ---------------------------------------------------------------------------
# Solver correctness
# ---------------------------------------------------------------------------

def test_finds_simple_horizontal_word():
    board = Board.from_lines(["CAT", "XXX", "XXX"])
    sols = make_solver(["CAT"]).solve(board)
    words = {s.word for s in sols}
    assert "CAT" == sols[0].word
    assert "CAT" in words


def test_uses_diagonal_adjacency():
    # C at (0,0), A at (1,1), T at (2,2): purely diagonal path.
    board = Board.from_lines(["CXX", "XAX", "XXT"])
    sols = make_solver(["CAT"]).solve(board)
    assert any(s.word == "CAT" for s in sols)


def test_path_is_valid_and_adjacent():
    board = Board.from_lines(["CAT", "XXX", "XXX"])
    sol = make_solver(["CAT"]).solve(board)[0]
    assert sol.path == ((0, 0), (0, 1), (0, 2))
    assert valid_path(sol.path)


def test_no_tile_reuse():
    # Only one 'O'; "OOO" must NOT be findable without reusing the tile.
    board = Board.from_lines(["OXX", "XXX", "XXX"])
    sols = make_solver(["OOO"]).solve(board)
    assert all(s.word != "OOO" for s in sols)


def test_word_needs_connected_path():
    # C and A adjacent, but T is isolated in the far corner (not adjacent to A).
    board = Board.from_lines(["CAX", "XXX", "XXT"])
    sols = make_solver(["CAT"]).solve(board)
    assert all(s.word != "CAT" for s in sols)


def test_min_length_filter():
    board = Board.from_lines(["AT", "XX"])
    sols = make_solver(["AT"], min_length=3).solve(board)
    assert sols == []
    sols2 = make_solver(["AT"], min_length=2).solve(board)
    assert any(s.word == "AT" for s in sols2)


def test_results_sorted_by_score_desc():
    scores = [s.score for s in make_solver(["CAT", "CATS", "ACT"]).solve(
        Board.from_lines(["CATS", "XXXX", "XXXX", "XXXX"])
    )]
    assert scores == sorted(scores, reverse=True)


def test_duplicate_word_returned_once():
    # Two ways to spell "OXO"-ish; ensure a word appears at most once.
    board = Board.from_lines(["ANA", "XXX", "XXX"])
    sols = make_solver(["ANA"]).solve(board)
    assert len([s for s in sols if s.word == "ANA"]) <= 1


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def test_score_word_rewards_length_and_value():
    assert score_word("QUIZ") > score_word("CAT")
    assert score_word("CATS") > score_word("CAT")


def test_score_word_letter_values():
    # "AAA": 3 * value(A=1) + length_bonus(1)*3 = 6
    assert score_word("AAA", length_bonus=1) == 6


# ---------------------------------------------------------------------------
# Gesture construction (automation)
# ---------------------------------------------------------------------------

def test_build_pointer_actions_structure():
    payload = build_pointer_actions([(10, 10), (20, 20), (30, 30)], plain_timing())
    seq = payload["actions"][0]["actions"]
    types = [a["type"] for a in seq]
    assert types[0] == "pointerMove"
    assert "pointerDown" in types
    assert types[-1] == "pointerUp"
    # Two pointerMove entries for the two subsequent tiles + the initial move.
    assert types.count("pointerMove") == 3


def test_build_pointer_actions_requires_two_points():
    try:
        build_pointer_actions([(1, 1)], DragTiming())
    except ValueError:
        return
    raise AssertionError("expected ValueError for single-point path")


def test_pixels_to_points_scale():
    assert pixels_to_points((300, 600), scale=3.0) == (100.0, 200.0)


# ---------------------------------------------------------------------------
# Timing jitter
# ---------------------------------------------------------------------------

def test_jittered_ms_zero_jitter_is_identity():
    rng = random.Random(0)
    for v in (0, 10, 55, 120):
        assert jittered_ms(v, 0.0, rng) == v


def test_jittered_ms_stays_within_bounds():
    rng = random.Random(1234)
    base, jitter = 100, 0.4
    values = [jittered_ms(base, jitter, rng) for _ in range(500)]
    assert all(60 <= v <= 140 for v in values)  # 100 +/- 40%
    # With this many samples the jitter should actually vary the value.
    assert len(set(values)) > 1


def test_jittered_ms_never_negative():
    rng = random.Random(7)
    assert all(jittered_ms(2, 5.0, rng) >= 0 for _ in range(100))


def test_jitter_makes_drag_durations_vary():
    # Same path, but per-tile move/dwell durations should differ once jitter is on.
    path = [(0, 0), (10, 10), (20, 20), (30, 30), (40, 40)]
    timing = plain_timing(jitter=0.4)
    seq = build_pointer_actions(path, timing, rng=random.Random(42))["actions"][0]["actions"]
    move_durations = [a["duration"] for a in seq if a["type"] == "pointerMove" and a["duration"] > 0]
    assert len(set(move_durations)) > 1


def test_zero_jitter_keeps_drag_uniform():
    path = [(0, 0), (10, 10), (20, 20), (30, 30)]
    timing = plain_timing(jitter=0.0)
    seq = build_pointer_actions(path, timing)["actions"][0]["actions"]
    move_durations = [a["duration"] for a in seq if a["type"] == "pointerMove" and a["duration"] > 0]
    assert set(move_durations) == {timing.move_ms_per_tile}


# ---------------------------------------------------------------------------
# Motion humanization: curves, overshoot, positional jitter
# ---------------------------------------------------------------------------

def test_curve_adds_intermediate_points_off_the_straight_line():
    path = [(0, 0), (100, 0)]
    straight = build_pointer_actions(path, plain_timing(), rng=random.Random(1))
    curved = build_pointer_actions(
        path, DragTiming(curve=0.3, points_per_segment=6, overshoot_prob=0.0, jitter=0.0),
        rng=random.Random(1),
    )
    n_straight = sum(1 for a in straight["actions"][0]["actions"] if a["type"] == "pointerMove")
    curved_moves = [a for a in curved["actions"][0]["actions"] if a["type"] == "pointerMove"]
    assert len(curved_moves) > n_straight
    # A curved segment bows off the y=0 line at some sampled point.
    assert any(a["y"] != 0 for a in curved_moves)


def test_position_jitter_stays_inside_tile():
    rng = random.Random(0)
    for _ in range(200):
        x, y = jitter_point((100.0, 100.0), 40.0, 40.0, 0.28, rng)
        assert 100 - 0.28 * 20 <= x <= 100 + 0.28 * 20
        assert 100 - 0.28 * 20 <= y <= 100 + 0.28 * 20


def test_position_jitter_zero_is_center():
    assert jitter_point((10.0, 20.0), 40.0, 40.0, 0.0, random.Random(0)) == (10.0, 20.0)


def test_gaussian_jitter_within_bounds():
    rng = random.Random(3)
    vals = [jittered_ms(100, 0.4, rng, "gaussian") for _ in range(500)]
    assert all(60 <= v <= 140 for v in vals)
    assert len(set(vals)) > 1


# ---------------------------------------------------------------------------
# Integration with the bundled dictionary
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Behavioural humanization: weighted word choice
# ---------------------------------------------------------------------------

def _sol(word, score):
    from wordlink.solver import Solution

    return Solution(word=word, path=((0, 0), (0, 1)), score=score)


def test_select_word_only_picks_from_top_n_and_varies():
    from wordlink.bot import select_word

    cands = [_sol("BEST", 20), _sol("GOOD", 15), _sol("OKAY", 12), _sol("MEH", 8), _sol("BAD", 5)]
    rng = random.Random(1)
    picks = {select_word(cands, rng, 3).word for _ in range(300)}
    assert picks <= {"BEST", "GOOD", "OKAY"}  # never reaches the bottom two
    assert len(picks) > 1  # not always the single best


def test_select_word_strict_best_when_top_n_is_one():
    from wordlink.bot import select_word

    cands = [_sol("BEST", 20), _sol("GOOD", 15)]
    rng = random.Random(2)
    assert all(select_word(cands, rng, 1).word == "BEST" for _ in range(50))


def test_cli_calibrate_args_parse():
    from wordlink.cli import build_parser

    args = build_parser().parse_args(
        ["calibrate", "--rows", "5", "--cols", "5", "--region", "10,20,300,300"]
    )
    assert args.command == "calibrate"
    assert args.rows == 5 and args.cols == 5
    assert args.region == "10,20,300,300"
    assert args.out.endswith(".png")


def test_bundled_dictionary_finds_real_words():
    from wordlink.dictionary import load_trie

    board = Board.from_lines(["EITP", "LLFO", "IISE", "ETLL"])
    trie = load_trie(min_length=3, allowed_letters=board.distinct_letters)
    sols = Solver(trie, min_length=3).solve(board)
    words = {s.word for s in sols}
    # These are all traceable on the example board with real English words.
    assert "TILE" in words
    assert "LIFE" in words or "FILE" in words
    assert len(sols) > 20
    for s in sols:
        assert valid_path(s.path)


# ---------------------------------------------------------------- show mode --

def test_render_path_grid_numbers_the_swipe_order():
    from wordlink.display import render_path_grid
    from wordlink.solver import Solution

    board = Board.from_lines(["CAT", "XXX"])
    sol = Solution(word="CAT", path=((0, 0), (0, 1), (0, 2)), score=8)
    lines = render_path_grid(board, sol)
    assert lines[0].split() == ["1C", "2A", "3T"]
    assert lines[1].split() == ["·", "·", "·"]


def test_show_board_prints_words_and_sends_nothing(capsys):
    from wordlink.cli import main

    assert main(["show", "--board", "EITP/LLFO/IISE/ETLL", "--grids", "2"]) == 0
    out = capsys.readouterr().out
    assert "best first" in out
    assert "1" in out and "·" in out


def test_show_learn_dir_hides_rejected_words(tmp_path, capsys):
    from wordlink.cli import main

    assert main(["show", "--board", "EITP/LLFO/IISE/ETLL", "--grids", "1", "--more", "0"]) == 0
    best = capsys.readouterr().out.split("best first")[1].split()[4]
    (tmp_path / "rejected.txt").write_text(best + "\n")
    assert main(["show", "--board", "EITP/LLFO/IISE/ETLL", "--learn-dir", str(tmp_path)]) == 0
    assert f"{best} (" not in capsys.readouterr().out


def test_screen_flags_select_the_screen_source(monkeypatch):
    import wordlink.screen as screen
    from wordlink.cli import _make_client, _source_flags, build_parser

    made = []

    class FakeScreen:
        def __init__(self, monitor=1):
            made.append(monitor)

    monkeypatch.setattr(screen, "ScreenClient", FakeScreen)
    parser = build_parser()
    args = parser.parse_args(["show", "--screen", "--monitor", "2"])
    assert isinstance(_make_client(args), FakeScreen) and made == [2]
    assert _source_flags(args) == "--screen --monitor 2"
    cal = parser.parse_args(["calibrate", "--screen", "--pick"])
    assert cal.screen and cal.pick and _source_flags(cal) == "--screen"
    assert _source_flags(parser.parse_args(["show"])) == "--wda http://localhost:8100"


def test_usb_flag_selects_the_usb_source_and_reports_a_missing_phone(monkeypatch):
    import subprocess

    import pytest

    pytest.importorskip("cv2")
    pytest.importorskip("pymobiledevice3")
    import wordlink.screen as screen
    from wordlink.cli import _make_client, _source_flags, build_parser

    args = build_parser().parse_args(["show", "--usb", "--udid", "ABC"])
    client = _make_client(args)
    assert isinstance(client, screen.UsbClient)
    assert _source_flags(args) == "--usb --udid ABC"
    assert client._command("x.png")[-5:] == ["dvt", "screenshot", "x.png", "--udid", "ABC"]

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, "", "12:00 host ERROR Device is not connected.\nINFO hint")

    monkeypatch.setattr(subprocess, "run", fake_run)
    client._fast = False
    with pytest.raises(RuntimeError, match="Device is not connected"):
        client.screenshot()


def test_usb_helper_serves_many_screenshots_on_one_connection(tmp_path):
    import asyncio
    import io

    from wordlink._usb_helper import serve

    shots = iter([b"first", b"second"])
    calls = []

    async def capture():
        calls.append(1)
        return next(shots)

    a, b = tmp_path / "a.png", tmp_path / "b.png"
    out = io.StringIO()
    last = asyncio.run(serve(capture, stdin=io.StringIO(f"{a}\n{b}\n"), out=out))
    assert out.getvalue().split() == ["READY", "OK", "OK"]
    assert (a.read_bytes(), b.read_bytes(), last, len(calls)) == (b"first", b"second", b"second", 2)


def test_usb_fast_path_talks_to_a_running_helper(tmp_path, monkeypatch):
    """Drive UsbClient's fast path against a stand-in helper process."""
    import sys

    import pytest

    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    pytest.importorskip("pymobiledevice3")
    import wordlink.screen as screen

    png = tmp_path / "board.png"
    cv2.imwrite(str(png), np.full((40, 60, 3), 200, dtype=np.uint8))
    fake = tmp_path / "fake_helper.py"
    fake.write_text(
        "import shutil, sys\n"
        "print('READY', flush=True)\n"
        "for line in sys.stdin:\n"
        f"    shutil.copy({str(png)!r}, line.strip()); print('OK', flush=True)\n"
    )
    client = screen.UsbClient()
    monkeypatch.setattr(client, "_helper_command", lambda: [sys.executable, str(fake)])
    monkeypatch.setattr(client, "_slow_screenshot", lambda path: pytest.fail("fell back to slow path"))
    try:
        first = client.screenshot()
        helper = client._helper
        second = client.screenshot()
        assert first.shape == second.shape == (40, 60, 3)
        assert client._helper is helper and helper.poll() is None  # same connection reused
    finally:
        client.close()
    assert helper.poll() is not None  # helper exits when we close


def test_usb_session_reset_restores_fast_capture(monkeypatch):
    import pytest
    np = pytest.importorskip('numpy')
    pytest.importorskip('cv2')
    pytest.importorskip('pymobiledevice3')
    from wordlink.screen import UsbClient

    client = UsbClient()
    client._fast_failures = 2
    client._fast_retry_at = float('inf')
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    monkeypatch.setattr(client, '_fast_screenshot', lambda _: image)
    monkeypatch.setattr(client, '_slow_screenshot', lambda _: pytest.fail('remained on slow fallback'))
    client.reset_session()
    assert client.screenshot() is image
    assert client.capture_mode == 'persistent'


def test_usb_slow_fallback_periodically_retries_fast_capture(monkeypatch):
    import time
    import pytest
    np = pytest.importorskip('numpy')
    pytest.importorskip('cv2')
    pytest.importorskip('pymobiledevice3')
    from wordlink.screen import UsbClient

    client = UsbClient()
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    fast_calls = []
    slow_calls = []
    def fast(_):
        fast_calls.append(1)
        if len(fast_calls) <= 2:
            raise RuntimeError('temporary USB error')
        return image
    monkeypatch.setattr(client, '_fast_screenshot', fast)
    monkeypatch.setattr(client, '_slow_screenshot', lambda _: slow_calls.append(1) or image)
    client.screenshot()
    client.screenshot()
    clock[0] = 101.
    client.screenshot()
    assert len(fast_calls) == 2
    assert len(slow_calls) == 3
    clock[0] = 106.
    assert client.screenshot() is image
    assert len(fast_calls) == 3
    assert len(slow_calls) == 3
    assert client.capture_mode == 'persistent'


def test_usb_prefetch_is_bounded_and_reports_actual_capture_time(tmp_path):
    import asyncio
    import io
    import time
    from wordlink._usb_helper import serve

    calls = []
    async def capture():
        calls.append(len(calls)+1)
        await asyncio.sleep(.001)
        return f'frame-{calls[-1]}'.encode()
    first, second = tmp_path/'a.png', tmp_path/'b.png'
    out = io.StringIO()
    before = time.monotonic()
    asyncio.run(serve(capture, stdin=io.StringIO(f'{first}\n{second}\n'), out=out, prefetch=True))
    replies = out.getvalue().splitlines()
    assert replies[0] == 'READY'
    assert all(line.startswith('OK ') for line in replies[1:])
    assert all(before <= float(line.split()[1]) <= time.monotonic() for line in replies[1:])
    assert first.read_bytes() == b'frame-1'
    assert second.read_bytes() == b'frame-2'
    assert 2 <= len(calls) <= 3


def test_usb_helper_shared_buffer_preserves_bytes_without_files(tmp_path):
    import asyncio
    import io
    from wordlink._usb_helper import serve

    payload = b'\x89PNG\r\n\x00\xffbinary frame\n'
    async def capture():
        return payload
    buffer = bytearray(128)
    destination = tmp_path/'unused.png'
    out = io.StringIO()
    last = asyncio.run(serve(capture, stdin=io.StringIO(f'{destination}\n'), out=out,
                             prefetch=True, shared_buffer=buffer))
    reply = out.getvalue().splitlines()[1].split()
    assert reply[0] == 'MEM'
    assert int(reply[2]) == len(payload)
    assert bytes(buffer[:len(payload)]) == last == payload
    assert not destination.exists()


def test_usb_helper_oversized_frame_falls_back_without_truncation(tmp_path):
    import asyncio
    import io
    from wordlink._usb_helper import serve

    async def capture():
        return b'oversized screenshot'
    destination = tmp_path/'large.png'
    out = io.StringIO()
    asyncio.run(serve(capture, stdin=io.StringIO(f'{destination}\n'), out=out,
                      shared_buffer=bytearray(2)))
    assert destination.read_bytes() == b'oversized screenshot'
    assert out.getvalue().splitlines() == ['READY', 'OK']


def test_usb_shared_transport_reuses_buffer_and_releases_it(tmp_path, monkeypatch):
    import sys
    from multiprocessing.shared_memory import SharedMemory
    import pytest
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    from wordlink.screen import UsbClient

    image = np.arange(40*60*3,dtype=np.uint8).reshape(40,60,3)
    png = tmp_path/'source.png'
    cv2.imwrite(str(png), image)
    fake = tmp_path/'memory_helper.py'
    fake.write_text(
        "import sys,time\nfrom multiprocessing.shared_memory import SharedMemory\n"
        "shared=SharedMemory(name=sys.argv[1])\n"
        "print('READY',flush=True)\n"
        "try:\n"
        " for line in sys.stdin:\n"
        f"  payload=open({str(png)!r},'rb').read()\n"
        "  shared.buf[:len(payload)]=payload\n"
        "  print(f'MEM {time.monotonic()} {len(payload)}',flush=True)\n"
        "finally:\n shared.close()\n"
    )
    client=UsbClient(prefetch=True)
    monkeypatch.setattr(client,'_helper_command',lambda:[sys.executable,str(fake),client._shared_memory.name])
    monkeypatch.setattr(client,'_slow_screenshot',lambda _:pytest.fail('unexpected slow capture'))
    try:
        first=client.screenshot()
        name=client._shared_memory.name
        decode = cv2.imdecode
        # Identical screenshots reuse the decoded image, with independent
        # returned pixels so callers cannot damage the retained frame.
        monkeypatch.setattr(cv2,'imdecode',lambda *_:pytest.fail('decoded unchanged PNG again'))
        first[:] = 0
        second=client.screenshot()
        assert np.array_equal(second,image)
        monkeypatch.setattr(cv2,'imdecode',decode)
        changed=255-image
        cv2.imwrite(str(png),changed)
        assert np.array_equal(client.screenshot(),changed)
        assert client._shared_memory.name == name
        assert client.frame_capture_started is not None
        assert not (tmp_path/'shot.png').exists()
        from pathlib import Path
        assert not (Path(client._dir)/'shot.png').exists()
    finally:
        client.close()
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)
