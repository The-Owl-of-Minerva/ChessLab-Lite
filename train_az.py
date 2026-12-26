"""Single-device, batched AlphaZero-style self-play. No HTTP or external engine."""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from chesslab.az import FORMAT, make_model, evaluator, update, pack, unpack
from chesslab.checkpoint import choose_device
from chesslab.matches import self_play

DEFAULT = dict(seed=42, games=16, parallel=8, simulations=48, cpuct=1.5, max_plies=256,
               explore_plies=24, start='mixed', endgame_prob=.25, channels=64, blocks=4,
               lr=.001, updates=32, batch=128, capacity=30000, snapshot_every=5)


def atomic(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    if path.suffix == '.pt':
        torch.save(data, temp)
    else:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def train(out, cfg, iterations, device, saved=None):
    rng = np.random.default_rng(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    model = make_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    replay = deque(maxlen=cfg['capacity'])
    history = []
    if saved is not None:
        model.load_state_dict(saved['state_dict'])
        opt.load_state_dict(saved['optimizer'])
        replay.extend(unpack(saved['replay']))
        history = saved['metadata']['history']
        rng.bit_generator.state = json.loads(saved['rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
    print(f"Device {device} | {out} | completed {len(history)} | target {iterations}", flush=True)
    atomic(out / 'config.json', cfg)

    def publish():
        n = len(history)
        weights = dict(format=FORMAT, config=cfg, state_dict=model.state_dict(),
                       metadata=dict(iteration=n, history=history))
        atomic(out / 'weights.pt', weights)
        if n == 1 or n % cfg['snapshot_every'] == 0:
            atomic(out / f'iter_{n:05d}.pt', weights)
        atomic(out / 'history.json', history)

    if saved is not None:
        publish()  # Also recovers a crash between committing latest.pt and exporting.
    for iteration in range(len(history)+1, iterations+1):
        start = time.monotonic()
        reasons, kinds = Counter(), Counter()
        positions = 0
        for kind, result, reason, rows in self_play(evaluator(model, device), rng, cfg):
            replay.extend(rows)
            reasons[reason] += 1
            kinds[kind] += 1
            positions += len(rows)
            print(f"iter {iteration} game {sum(kinds.values())}/{cfg['games']} "
                  f"{kind} {result} {reason} {len(rows)} plies", flush=True)
        pool = list(replay)
        losses = []
        for _ in range(cfg['updates']):
            indices = rng.integers(len(pool), size=cfg['batch'])
            losses.append(update(model, opt, [pool[i] for i in indices], device))
        loss = torch.stack(losses).cpu().numpy()
        mask = loss[:, 2] > 0
        metrics = dict(iteration=iteration, positions=positions, buffer=len(pool),
                       games=cfg['games'], starts=dict(kinds), reasons=dict(reasons),
                       policy_loss=float(loss[:, 0].mean()),
                       value_loss=float(loss[mask, 1].mean()) if mask.any() else None,
                       seconds=round(time.monotonic()-start, 2))
        history.append(metrics)
        atomic(out / 'latest.pt', dict(
            format=FORMAT + '-resume', config=cfg, metadata=dict(history=history),
            state_dict=model.state_dict(), optimizer=opt.state_dict(), replay=pack(pool),
            rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
        publish()
        print(json.dumps(metrics), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--iterations', type=int, required=True, help='Target total iterations')
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--resume', action='store_true')
    for k, v in DEFAULT.items():
        p.add_argument('--'+k.replace('_','-'), dest=k, type=type(v), help=f'default {v}')
    args = p.parse_args()
    if args.iterations < 1 or args.threads < 1:
        p.error('iterations and threads must be positive')
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    overrides = {k:vars(args)[k] for k in DEFAULT if vars(args)[k] is not None}
    saved = None
    if args.resume:
        saved = torch.load(args.out / 'latest.pt', map_location='cpu', weights_only=True)
        if saved.get('format') != FORMAT + '-resume':
            p.error('Expected v0.5 training checkpoint')
        cfg = saved['config']
        if any(cfg[k] != v for k,v in overrides.items()):
            p.error('Training settings cannot change on resume')
        if len(saved['metadata']['history']) > args.iterations:
            p.error('Target lower than completed iterations')
    else:
        cfg = {**DEFAULT, **overrides}
        if cfg['start'] not in ('standard','mixed','endgame') or cfg['channels'] % 8:
            p.error('Use standard/mixed/endgame and channels divisible by 8')
        if not 0 <= cfg['endgame_prob'] <= 1:
            p.error('endgame-prob outside [0,1]')
        for k, v in cfg.items():
            if k in ('start', 'endgame_prob'):
                continue
            if not math.isfinite(v) or v < 0 or (v == 0 and k not in ('seed','explore_plies')):
                p.error(f'Invalid {k}')
        if args.out.exists():
            p.error('Choose a new output directory or use --resume')
        args.out.mkdir(parents=True)
    train(args.out, cfg, args.iterations, device, saved)


if __name__ == '__main__':
    main()
