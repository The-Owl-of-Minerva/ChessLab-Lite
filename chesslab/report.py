"""Build an offline match report from evaluated moves. No weights or server paths."""
from collections import Counter
from pathlib import Path
import json
import chess

TEMPLATE = Path(__file__).resolve().parents[1] / 'web' / 'index.html'


def replay(game, candidate, opponent):
    board = chess.Board()
    frames = [dict(fen=board.board_fen(), san='', uci='', choices=[])]
    text = []
    for ply, (uci, choices) in enumerate(zip(game['moves'], game['choices'], strict=True)):
        move = board.parse_uci(uci)
        san = board.san(move)
        if ply % 2 == 0:
            text.append(f'{ply//2 + 1}.')
        text.append(san)
        board.push(move)
        frames.append(dict(fen=board.board_fen(), san=san, uci=uci, choices=choices))
    white, black = (candidate, opponent) if game['white'] else (opponent, candidate)
    headers = dict(Event='ChessLab evaluation', Site='?', Date='????.??.??',
                   Round=str(game['pair']), White=white, Black=black,
                   Result=game['result'], Termination=game['reason'])
    pgn = '\n'.join(f'[{k} "{v}"]' for k,v in headers.items()) + '\n\n'
    pgn += ' '.join(text + [game['result']]) + '\n\n'
    return {k: v for k, v in game.items() if k not in ('moves', 'choices')} | dict(frames=frames), pgn


def export(out, games, settings, history):
    out = Path(out)
    ordered = sorted(games, key=lambda g: (g['pair'], not g['white']))
    counts = Counter(g['status'] for g in ordered)
    if not ordered:
        raise ValueError('No games to export')
    score = (counts['win'] + .5 * (counts['draw'] + counts['cap'])) / len(ordered)
    counts = {k: counts[k] for k in ('win','draw','loss','cap')}
    frames, pgn = zip(*(replay(g, settings['candidate'], settings['opponent']) for g in ordered))
    report = dict(settings=settings, counts=counts, score=score, history=history, games=frames)
    data = json.dumps(report, separators=(',', ':'), allow_nan=False, ensure_ascii=True)
    marker = '/*CHESSLAB_REPORT*/null'
    template = TEMPLATE.read_text(encoding='utf8')
    if template.count(marker) != 1:
        raise RuntimeError('Missing report template marker')
    html = template.replace(marker, data.replace('<', r'\u003c'))
    out.mkdir(parents=True, exist_ok=False)
    (out/'games.pgn').write_text(''.join(pgn), encoding='utf8')
    (out/'results.json').write_text(data, encoding='utf8')
    (out/'index.html').write_text(html, encoding='utf8')
    return dict(**counts, score=score)
