"""Residual policy/value model, compact replay serialization and updates."""
import numpy as np
import torch
from torch import nn
from .encoding import CHANNELS, PAIR_ACTIONS, PROMOTIONS, encode, move_id
from .model import batch_legal, masked_logits

FORMAT = 'chesslab-az-0.5'


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c))

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class SearchNet(nn.Module):
    def __init__(self, channels=64, blocks=4):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(CHANNELS, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels), nn.ReLU(),
            *(Residual(channels) for _ in range(blocks)))
        self.policy = nn.Sequential(nn.Conv2d(channels, 4, 1), nn.ReLU(),
                                    nn.Flatten(), nn.Linear(256, PAIR_ACTIONS + len(PROMOTIONS)))
        self.value = nn.Sequential(nn.Conv2d(channels, 2, 1), nn.ReLU(), nn.Flatten(),
                                   nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        h = self.trunk(x)
        logits = self.policy(h)
        return logits[:, :PAIR_ACTIONS], logits[:, PAIR_ACTIONS:], self.value(h).squeeze(-1)


def make_model(cfg):
    return SearchNet(cfg['channels'], cfg['blocks'])


def evaluator(model, device):
    @torch.inference_mode()
    def evaluate(inputs):
        model.eval()
        states = np.stack([encode(b) for b, _ in inputs])
        ids = [[move_id(m) for m in moves] for _, moves in inputs]
        idx, valid = batch_legal(ids, device)
        pair, promo, v = model(torch.as_tensor(states, device=device))
        p = masked_logits(pair, promo, idx, valid).softmax(1)
        out = torch.cat((v[:, None], p), 1).cpu().numpy()
        return [(r[1:len(a)+1], float(r[0])) for r, a in zip(out, ids)]
    return evaluate


def update(model, optimizer, rows, device):
    model.train()
    states, actions, policies, scores, known = zip(*rows)
    x = torch.as_tensor(np.stack(states), device=device).float() / 150.
    index, mask = batch_legal(actions, device)
    targets = np.zeros(tuple(index.shape), np.float32)
    for i, pi in enumerate(policies):
        targets[i, :len(pi)] = pi
    pi = torch.as_tensor(targets, device=device)
    z = torch.as_tensor(scores, dtype=torch.float32, device=device)
    valid = torch.as_tensor(known, dtype=torch.float32, device=device)
    pair, promo, value = model(x)
    logits = masked_logits(pair, promo, index, mask)
    # Avoid 0 * -inf on padded actions.
    logp = logits.log_softmax(1).masked_fill(~mask, 0.)
    policy_loss = -(pi * logp).sum(1).mean()
    value_loss = ((value - z).square() * valid).sum() / valid.sum().clamp_min(1.)
    optimizer.zero_grad(set_to_none=True)
    (policy_loss + value_loss).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.stack([policy_loss.detach(), value_loss.detach(), valid.sum()])


def pack(rows):
    states, ids, probs, scores, known = zip(*rows)
    return [torch.from_numpy(a) for a in (
        np.stack(states), np.concatenate(ids), np.concatenate(probs),
        np.cumsum([len(x) for x in ids]), np.array(scores, np.float32), np.array(known, bool))]


def unpack(tensors):
    states, ids, probs, ends, scores, known = [t.numpy() for t in tensors]
    start = 0
    for x, end, z, ok in zip(states, ends, scores, known):
        yield x, ids[start:end], probs[start:end], float(z), bool(ok)
        start = end
