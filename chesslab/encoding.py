"""Standard chess encoding. python-chess remains authoritative for legal rules."""
from __future__ import annotations
import chess
import numpy as np

# Piece planes: White P,N,B,R,Q,K, then Black P,N,B,R,Q,K.
# Additional planes: turn, KQkq castling, en passant, halfmove, repetition flags.
CHANNELS = 21
PAIR_ACTIONS = 64 * 64
PROMOTIONS = (None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
ACTION_SIZE = PAIR_ACTIONS * len(PROMOTIONS)

def encode(board: chess.Board) -> np.ndarray:
    x = np.zeros((CHANNELS, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        channel = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        x[channel, chess.square_rank(square), chess.square_file(square)] = 1.0
    x[12].fill(float(board.turn == chess.WHITE))
    x[13].fill(float(board.has_kingside_castling_rights(chess.WHITE)))
    x[14].fill(float(board.has_queenside_castling_rights(chess.WHITE)))
    x[15].fill(float(board.has_kingside_castling_rights(chess.BLACK)))
    x[16].fill(float(board.has_queenside_castling_rights(chess.BLACK)))
    if board.ep_square is not None and board.has_legal_en_passant():
        x[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0
    x[18].fill(min(150, board.halfmove_clock) / 150.0)
    x[19].fill(float(board.is_repetition(2)))
    x[20].fill(float(board.is_repetition(3)))
    # The tensor summarizes history; Board itself retains the full move stack.
    return x

def move_id(move: chess.Move) -> int:
    if not move or move.drop is not None:
        raise ValueError("Only normal standard-chess moves are supported")
    return (move.from_square * 64 + move.to_square) * len(PROMOTIONS) + PROMOTIONS.index(move.promotion)

def id_move(index: int) -> chess.Move:
    if not 0 <= index < ACTION_SIZE:
        raise ValueError("Invalid action index")
    pair, promo = divmod(int(index), len(PROMOTIONS))
    source, dest = divmod(pair, 64)
    return chess.Move(source, dest, promotion=PROMOTIONS[promo])

def legal_ids(board: chess.Board) -> np.ndarray:
    return np.asarray([move_id(m) for m in board.legal_moves], dtype=np.int64)

def material(board: chess.Board) -> float:
    """White-centric normalized material (roughly [-1,1]); kings excluded."""
    values={chess.PAWN:1, chess.KNIGHT:3, chess.BISHOP:3, chess.ROOK:5, chess.QUEEN:9}
    return sum(value*(len(board.pieces(piece,chess.WHITE))-len(board.pieces(piece,chess.BLACK)))
               for piece,value in values.items())/39.0

