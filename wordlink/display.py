"""Show the words instead of playing them.

The ``show`` command reads the board (from the device screen, or one you type),
solves it, and prints the best words with a little map of each path so you can
trace them yourself. Nothing is ever sent to the device: the only WDA calls are
screenshots. In watch mode it re-reads the screen and reprints whenever the
board changes (i.e. after you play a word and the tiles refill).
"""

from __future__ import annotations

import sys
import time
from typing import Callable, Iterable, List, Optional, Sequence, Set

from .solver import Board, Solution, Solver

_CELL_W = 3  # "1F " / " · "


def render_path_grid(board: Board, sol: Solution) -> List[str]:
    """Lines drawing ``sol``'s path on the board.

    Tiles on the path show their step number and letter (``1F`` = start here);
    every other tile is a dot, so the shape of the swipe stands out.
    """
    step = {coord: i for i, coord in enumerate(sol.path, 1)}
    lines = []
    for r in range(board.rows):
        cells = []
        for c in range(board.cols):
            n = step.get((r, c))
            text = f"{n}{board.grid[r][c]}" if n else "·"
            cells.append(text.rjust(_CELL_W))
        lines.append(" ".join(cells))
    return lines


def render_solutions(
    board: Board,
    solutions: Sequence[Solution],
    *,
    grids: int = 8,
    per_row: int = 4,
    more: int = 20,
) -> str:
    """Text block: path maps for the top ``grids`` words, then a plain list."""
    out: List[str] = []
    top = list(solutions[:grids])
    block_w = board.cols * (_CELL_W + 1) + 3
    for start in range(0, len(top), max(1, per_row)):
        chunk = top[start : start + per_row]
        headers = [f"{s.word} ({s.score})" for s in chunk]
        width = max([block_w] + [len(h) + 3 for h in headers])
        out.append("".join(h.ljust(width) for h in headers).rstrip())
        rendered = [render_path_grid(board, s) for s in chunk]
        for row in range(board.rows):
            out.append("".join(g[row].ljust(width) for g in rendered).rstrip())
        out.append("")

    rest = list(solutions[grids : grids + more])
    if rest:
        out.append("Also: " + "  ".join(f"{s.word}({s.score})" for s in rest))
    hidden = len(solutions) - len(top) - len(rest)
    if hidden > 0:
        out.append(f"...and {hidden} more.")
    return "\n".join(out).rstrip()


def format_screen(board: Board, solutions: Sequence[Solution], **kwargs) -> str:
    if not solutions:
        return f"Board:\n{board}\n\nNo words found."
    return (
        f"Board:\n{board}\n\n"
        f"{len(solutions)} words, best first (number = swipe order):\n\n"
        f"{render_solutions(board, solutions, **kwargs)}"
    )


def load_word_set(path: Optional[str]) -> Set[str]:
    """Read a one-word-per-line file (e.g. a learned rejected.txt) if present."""
    words: Set[str] = set()
    if not path:
        return words
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                w = line.strip().upper()
                if w:
                    words.add(w)
    except FileNotFoundError:
        pass
    return words


def solve_for_display(
    solver: Solver, board: Board, exclude: Iterable[str] = ()
) -> List[Solution]:
    skip = set(exclude)
    return [s for s in solver.solve(board) if s.word not in skip]


def _clear_screen() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\033[2J\033[H")


def watch(
    client,
    solver: Solver,
    *,
    rows: int,
    cols: int,
    region=None,
    exclude: Iterable[str] = (),
    poll_seconds: float = 0.4,
    settle_seconds: float = 0.35,
    change_threshold: float = 8.0,
    duration: Optional[float] = None,
    once: bool = False,
    screenshot_quality: Optional[int] = 1,
    render_kwargs: Optional[dict] = None,
    out: Callable[[str], None] = print,
    clear_screen: bool = True,
) -> int:
    """Read the device screen and print words; reprint when the board changes.

    Only screenshots are requested from the device — no taps or drags. Returns
    the number of boards shown.
    """
    from .bot import WordLinkBot
    from .vision import detect_grid_region, read_board

    render_kwargs = render_kwargs or {}
    exclude = set(exclude)
    if screenshot_quality is not None:
        client.set_screenshot_quality(screenshot_quality)

    def show(board: Board) -> None:
        if clear_screen:
            _clear_screen()
        out(format_screen(board, solve_for_display(solver, board, exclude), **render_kwargs))
        if not once:
            out("\nWatching the screen for board changes (Ctrl-C to stop)...")

    image = client.screenshot()
    grid_region = region or detect_grid_region(image, rows, cols)
    board = read_board(image, grid_region)
    prev_crop = WordLinkBot._region_crop(image, grid_region)
    show(board)
    shown = 1
    if once:
        return shown

    deadline = time.monotonic() + duration if duration else None
    errors = 0
    try:
        while deadline is None or time.monotonic() < deadline:
            time.sleep(poll_seconds)
            try:
                image = client.screenshot()
                crop = WordLinkBot._region_crop(image, grid_region)
                if not WordLinkBot._regions_differ(prev_crop, crop, change_threshold):
                    errors = 0
                    continue
                # Something moved: let the refill animation finish, then re-read.
                time.sleep(settle_seconds)
                image = client.screenshot()
                prev_crop = WordLinkBot._region_crop(image, grid_region)
                new_board = read_board(image, grid_region)
                errors = 0
                if new_board.grid != board.grid:
                    board = new_board
                    show(board)
                    shown += 1
            except Exception as exc:  # transient WDA / USB hiccup
                errors += 1
                out(f"warning: {type(exc).__name__}: {exc} (retry {errors}/8)")
                if errors >= 8:
                    out("Too many consecutive errors; stopping.")
                    break
                client.reset_session()
                time.sleep(min(0.3 * (2 ** errors), 3.0))
    except KeyboardInterrupt:
        out("\nStopped.")
    return shown
