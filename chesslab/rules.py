"""Shared starting positions and automatic draw claims."""
import chess

# Valid chess positions, including two simple near-mate positions.
ENDGAMES=(
    "7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
    "7k/R7/6K1/8/8/8/8/8 w - - 0 1",
    "8/8/8/8/8/2k5/5Q2/6K1 w - - 0 1",
    "6k1/8/8/8/8/5K2/2R5/8 w - - 0 1",
)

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

