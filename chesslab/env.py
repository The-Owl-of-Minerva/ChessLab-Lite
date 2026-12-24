"""4x4 king-and-rook vs king environment, with no external dependencies."""
from functools import lru_cache
from random import Random
from typing import NamedTuple

SIZE = 4
LIMIT = 30

class State(NamedTuple):
    king: int
    rook: int           # -1 if captured
    black: int

class Action(NamedTuple):
    piece: str          # K or R (White)
    to: int

START = State(15, 13, 0)

def row(i): return i // SIZE
def col(i): return i % SIZE
def adjacent(a, b):
    return max(abs(row(a)-row(b)), abs(col(a)-col(b))) <= 1

def name(i):
    return chr(97+col(i))+str(SIZE-row(i))

@lru_cache(maxsize=None)
def neighbors(i):
    r, c = row(i), col(i)
    return tuple((r+dr)*SIZE+c+dc for dr in (-1,0,1) for dc in (-1,0,1)
                 if (dr or dc) and 0 <= r+dr < SIZE and 0 <= c+dc < SIZE)

def rook_attacks(rook, king, target):
    if rook < 0 or rook == target:
        return False
    if row(rook) == row(target):
        return not (row(king) == row(rook) and
                    min(col(rook), col(target)) < col(king) < max(col(rook), col(target)))
    if col(rook) == col(target):
        return not (col(king) == col(rook) and
                    min(row(rook), row(target)) < row(king) < max(row(rook), row(target)))
    return False

def in_check(s):
    return rook_attacks(s.rook, s.king, s.black)

@lru_cache(maxsize=None)
def white_moves(s):
    if s.rook < 0:
        return ()
    out = [Action("K", to) for to in neighbors(s.king)
           if to != s.rook and not adjacent(to, s.black)]
    for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
        r, c = row(s.rook)+dr, col(s.rook)+dc
        while 0 <= r < SIZE and 0 <= c < SIZE:
            to = r*SIZE+c
            if to in (s.king, s.black):
                break
            out.append(Action("R", to))
            r, c = r+dr, c+dc
    return tuple(out)

def play_white(s, a):
    if a not in white_moves(s):
        raise ValueError("Illegal White move")
    return State(a.to, s.rook, s.black) if a.piece == "K" else State(s.king, a.to, s.black)

@lru_cache(maxsize=None)
def black_moves(s):
    return tuple(to for to in neighbors(s.black) if not adjacent(to,s.king)
                 and (to == s.rook or not rook_attacks(s.rook,s.king,to)))

def play_black(s, to):
    if to not in black_moves(s):
        raise ValueError("Illegal Black move")
    return State(s.king, -1 if to == s.rook else s.rook, to)

def after_white(s):
    if black_moves(s):
        return None
    return "mate" if in_check(s) else "stalemate"

@lru_cache(maxsize=1)
def other_starts():
    """Legal White-to-move positions apart from START; may include visited training states."""
    return tuple(s for k in range(16) for r in range(16) for b in range(16)
                 if len({k,r,b}) == 3 and not adjacent(k,b)
                 and not in_check(s := State(k,r,b)) and s != START)

def initial_state(mode, rng):
    if mode == "fixed":
        return START
    if mode == "varied":
        return rng.choice(other_starts())
    raise ValueError(f"Unknown start mode: {mode}")

def choose_black(s, rng, opponent="random"):
    moves = black_moves(s)
    if opponent == "capture":
        # Simple stronger baseline: take an undefended rook whenever possible.
        if s.rook in moves:
            return s.rook
    elif opponent != "random":
        raise ValueError(f"Unknown opponent: {opponent}")
    return rng.choice(moves)

class Transition(NamedTuple):
    next_state: State
    reward: float
    outcome: str | None
    black_to: int | None

def step(s, a, rng: Random, opponent="random"):
    """One agent decision: White moves, then the opponent replies if possible."""
    w = play_white(s,a)
    outcome = after_white(w)
    if outcome:
        return Transition(w, float(outcome == "mate"), outcome, None)
    to = choose_black(w,rng,opponent)
    nxt = play_black(w,to)
    return Transition(nxt, 0.0, "capture" if nxt.rook < 0 else None, to)

def board(s):
    cells = ["."] * 16
    cells[s.king] = "K"
    if s.rook >= 0:
        cells[s.rook] = "R"
    cells[s.black] = "k"
    return "\n".join(f"{4-r}  " + " ".join(cells[4*r:4*r+4]) for r in range(4)) + "\n   a b c d"
