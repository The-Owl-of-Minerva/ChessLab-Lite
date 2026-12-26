"""Evaluate two frozen policies with paired colors. Write a static report."""
import argparse
import json
from pathlib import Path
import torch
from chesslab.az import evaluator, SearchNet
from chesslab.checkpoint import choose_device, load_model
from chesslab.matches import paired_games
from chesslab.report import export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--opponent', type=Path, help='Frozen weights. Default: random legal moves')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--pairs', type=int, default=10)
    p.add_argument('--parallel', type=int, default=8)
    p.add_argument('--opening-plies', type=int, default=4)
    p.add_argument('--max-plies', type=int, default=320)
    p.add_argument('--simulations', type=int, default=64)
    p.add_argument('--cpuct', type=float, default=1.5)
    p.add_argument('--seed', type=int, default=2027)
    args = p.parse_args()
    if args.out.exists():
        p.error('Choose a new directory for this report')
    if (min(args.parallel, args.pairs, args.simulations, args.max_plies) < 1
            or not 0 <= args.opening_plies <= 32 or args.seed < 0 or not 0 < args.cpuct < 1e6):
        p.error('Invalid evaluation parameters')
    torch.set_num_threads(2)
    device = choose_device(args.device)

    def load(path):
        net, metadata = load_model(path, device)
        if not isinstance(net, SearchNet):
            p.error('Use v0.5 weights.pt or iter_NNNNN.pt with evaluate_az.py')
        return evaluator(net, device), metadata

    candidate, meta = load(args.model)
    opponent, label = None, 'Random'
    if args.opponent:
        opponent, ref = load(args.opponent)
        label = f"Reference #{ref['iteration']}"
    settings = {k:vars(args)[k] for k in ('pairs','parallel','opening_plies','max_plies',
                                          'simulations','cpuct','seed')}
    games = []
    for g in paired_games(candidate, opponent, **settings):
        games.append(g)
        print(f"{len(games)}/{2*args.pairs} pair {g['pair']}: {g['status']} ({g['reason']})",
              flush=True)
    settings.update(candidate=f"ChessLab #{meta['iteration']}", opponent=label)
    print(json.dumps(export(args.out, games, settings, meta['history'])))
    print(args.out / 'index.html')


if __name__ == '__main__':
    main()
