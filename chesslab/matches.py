"""Self-play and color-paired independent evaluation, without training dependencies."""
import chess
import numpy as np
from .encoding import encode, move_id
from .search import search
from .rules import start_board, finish


def sample(board, root):
    # All 21 planes are multiples of 1/150, including the halfmove clock.
    x = np.rint(150 * encode(board)).astype(np.uint8)
    ids = np.array([move_id(m) for m in root.moves], np.int32)
    return x, ids, root.policy.astype(np.float32), board.turn


def self_play(evaluate, rng, cfg):
    """Yield one game at a time. Ply-capped positions have no value label."""
    remaining = cfg['games']
    while remaining:
        count = min(remaining, cfg['parallel'])
        remaining -= count
        active = [(*start_board(rng, cfg['start'], cfg['endgame_prob']), [])
                  for _ in range(count)]
        for ply in range(cfg['max_plies']):
            roots = search([g[0] for g in active], evaluate, cfg['simulations'],
                           cfg['cpuct'], noise_rng=rng)
            next_games = []
            for (board, kind, rows), root in zip(active, roots):
                rows.append(sample(board, root))
                idx = (rng.choice(len(root.moves), p=root.policy)
                       if ply < cfg['explore_plies'] else root.n.argmax())
                board.push(root.moves[idx])
                end = finish(board)
                if end is None and ply + 1 < cfg['max_plies']:
                    next_games.append((board, kind, rows))
                    continue
                result, reason, score = end or ('*', 'ply_limit', 0.)
                data = [(x, ids, pi, score if white else -score, end is not None)
                        for x, ids, pi, white in rows]
                yield kind, result, reason, data
            active = next_games
            if not active:
                break


def random_move(board, rng):
    moves = list(board.legal_moves)
    return moves[int(rng.integers(len(moves)))]


def paired_games(candidate, opponent, *, pairs, simulations, max_plies,
                 opening_plies, seed, cpuct=1.5, parallel=8):
    """One random prefix per pair. Swap colors and search greedily after it."""
    opening_rng, play_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    for offset in range(0, pairs, parallel):
        openings = []
        for _ in range(min(parallel, pairs-offset)):
            for attempt in range(100):
                b = chess.Board()
                for _ in range(opening_plies):
                    b.push(random_move(b, opening_rng))
                    if finish(b):
                        break
                else:
                    openings.append(b)
                    break
            else:
                raise ValueError("Unable to sample a non-terminal opening")
        for white in (True, False):
            active = [(i + offset, b.copy(), []) for i, b in enumerate(openings)]
            for ply in range(max_plies):
                actor = candidate if active[0][1].turn == white else opponent
                roots = (search([b for _, b, _ in active], actor, simulations, cpuct)
                         if actor is not None else [None] * len(active))
                ongoing = []
                for (i, board, trace), root in zip(active, roots):
                    if root is None:
                        move, choices = random_move(board, play_rng), []
                    else:
                        move = root.moves[root.n.argmax()]
                        choices = [[board.san(root.moves[j]), int(root.n[j])]
                                   for j in np.argsort(-root.n, kind='stable')[:4] if root.n[j]]
                    trace.append(choices)
                    board.push(move)
                    end = finish(board)
                    if end is None and ply + 1 < max_plies:
                        ongoing.append((i, board, trace))
                        continue
                    result, reason, score = end or ('*', 'ply_limit', 0.)
                    z = score if white else -score
                    status = ('cap' if end is None else 'win' if z > 0
                              else 'loss' if z < 0 else 'draw')
                    yield dict(pair=i+1, white=white, result=result, reason=reason,
                               status=status, moves=[m.uci() for m in board.move_stack],
                               choices=[[] for _ in range(opening_plies)] + trace)
                active = ongoing
                if not active:
                    break
