"""Full chess games, self-play rollouts, result conversion, and PGN export."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import chess
import chess.pgn
import numpy as np
from .encoding import material
from .model import choose_move

# Valid chess positions, including two simple near-mate positions.
ENDGAMES=(
    "7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
    "7k/R7/6K1/8/8/8/8/8 w - - 0 1",
    "8/8/8/8/8/2k5/5Q2/6K1 w - - 0 1",
    "6k1/8/8/8/8/5K2/2R5/8 w - - 0 1",
)

@dataclass
class Decision:
    state: np.ndarray
    legal: np.ndarray
    chosen: int                # local index into legal action IDs
    old_logp: float
    old_value: float
    color: bool
    ply: int
    target: float=0.0

@dataclass
class Game:
    initial_fen: str
    moves: list
    result: str
    reason: str
    white_score: float         # +1 White win, -1 Black win, 0 draw
    decisions: list
    start_kind: str

def start_board(rng,start="standard",endgame_prob=.5):
    if start=="standard" or (start=="mixed" and rng.random()>=endgame_prob):
        return chess.Board(),"standard"
    board=chess.Board(ENDGAMES[int(rng.integers(len(ENDGAMES)))])
    if rng.random()<.5:
        board=board.mirror()
    if not board.is_valid():
        raise ValueError("Invalid curriculum FEN")
    return board,"endgame"

def finish(board):
    """Auto-claim threefold/fifty-move draws; mandatory endings remain enforced."""
    outcome=board.outcome(claim_draw=True)
    if outcome is None:
        return None
    z=0.0 if outcome.winner is None else (1.0 if outcome.winner==chess.WHITE else -1.0)
    return outcome.result(),outcome.termination.name.lower(),z

def discounted_targets(rewards_white,decisions,gamma):
    """Return from each mover's perspective, including future moves by both colors."""
    returns=np.empty(len(rewards_white),np.float32)
    future=0.
    for ply in range(len(rewards_white)-1,-1,-1):
        future=float(rewards_white[ply])+gamma*future
        returns[ply]=future
    for d in decisions:
        d.target=float(returns[d.ply]*(1 if d.color==chess.WHITE else -1))
    return decisions

def play_game(white,black,device,rng,*,learner_colors=frozenset(),
              start="standard",endgame_prob=.5,max_plies=256,gamma=.997,
              material_weight=0.,temperature=1.,random_opening=0):
    """None policy = legal-uniform random. Collect learner decisions only.

    Learner colors must point to the current trainable policy, not snapshots.
    No optimizer update occurs until the entire collection batch is complete.
    """
    board,kind=start_board(rng,start,endgame_prob)
    initial=board.fen();moves=[];decisions=[];rewards=[]
    terminal=finish(board)
    for ply in range(max_plies):
        if terminal is not None:
            break
        color=board.turn;model=white if color else black
        if model is None or ply<random_opening:
            legal=list(board.legal_moves)
            move=legal[int(rng.integers(len(legal)))]
        else:
            move,state,ids,index,logp,v=choose_move(model,board,device,rng,temperature)
            if color in learner_colors:
                decisions.append(Decision(state,ids,index,logp,v,color,ply))
        before=material(board) if material_weight else 0.
        board.push(move);moves.append(move)
        rewards.append(material_weight*(material(board)-before) if material_weight else 0.)
        terminal=finish(board)
    if terminal is None:
        # A training rollout cap is an artificial draw, not an official chess rule.
        result,reason,z="1/2-1/2","ply_limit",0.0
    else:
        result,reason,z=terminal
    if rewards:
        rewards[-1]+=z
    discounted_targets(rewards,decisions,gamma)
    return Game(initial,moves,result,reason,z,decisions,kind)

def append_pgn(path,game,white_name="White",black_name="Black"):
    pgn=chess.pgn.Game()
    pgn.setup(chess.Board(game.initial_fen))
    pgn.headers["Event"]="ChessLab"
    pgn.headers["White"]=white_name
    pgn.headers["Black"]=black_name
    pgn.headers["Result"]=game.result
    pgn.headers["Termination"]=game.reason
    node=pgn
    for move in game.moves:
        node=node.add_variation(move)
    with Path(path).open("a",encoding="utf-8") as file:
        print(pgn,file=file,end="\n\n")
