"""Batched PUCT search. Each tree contributes at most one leaf per network call."""
from dataclasses import dataclass, field
import numpy as np
from .rules import finish


@dataclass
class Node:
    moves: list = field(default_factory=list)
    children: dict = field(default_factory=dict)
    terminal: float | None = None

    def expand(self, moves, priors):
        p = np.array(priors, dtype=np.float64, copy=True)
        if (p.shape != (len(moves),) or not np.isfinite(p).all()
                or (p < 0).any() or p.sum() <= 0):
            raise ValueError("Invalid network prior")
        self.moves = moves
        self.p = p / p.sum()
        self.n = np.zeros(len(p), np.int32)
        self.w = np.zeros_like(p)

    def select(self, cpuct):
        q = self.w / np.maximum(self.n, 1)
        u = cpuct * self.p * np.sqrt(max(1, self.n.sum())) / (1 + self.n)
        return int(np.argmax(q + u))

    @property
    def policy(self):
        return self.n / self.n.sum()


def backup(path, value):
    # Leaf evaluation belongs to its side to move. Edges store parent values.
    if not -1.000001 <= value <= 1.000001:
        raise ValueError("Invalid value estimate")
    for node, idx in reversed(path):
        value = -value
        node.n[idx] += 1
        node.w[idx] += value


def expand_batch(pending, evaluate):
    if not pending:
        return
    inputs = [(board, list(board.legal_moves)) for board, node, path in pending]
    for (_, node, path), (_, moves), (p, value) in zip(
            pending, inputs, evaluate(inputs), strict=True):
        node.expand(moves, p)
        backup(path, float(value))


def search(boards, evaluate, simulations, cpuct=1.5, noise_rng=None):
    """Return roots in input order. evaluate accepts [(board, moves)] and
    returns [(legal priors, side-to-move value)]. Inputs are never mutated.
    """
    if simulations < 1 or cpuct <= 0:
        raise ValueError("Positive simulations and cpuct required")
    copies = [b.copy(stack=True) for b in boards]
    if any(finish(b) for b in copies):
        raise ValueError("Cannot search a finished position")
    roots = [Node() for _ in copies]
    expand_batch([(b, r, []) for b, r in zip(copies, roots)], evaluate)
    if noise_rng is not None:
        for root in roots:
            noise = noise_rng.dirichlet(np.full(len(root.moves), 0.3))
            root.p = 0.75 * root.p + 0.25 * noise

    for _ in range(simulations):
        pending, depths = [], []
        for board, node in zip(copies, roots):
            path = []
            while node.moves:
                idx = node.select(cpuct)
                path.append((node, idx))
                board.push(node.moves[idx])
                if idx not in node.children:
                    child = node.children[idx] = Node()
                    end = finish(board)
                    if end is not None:
                        child.terminal = end[2] if board.turn else -end[2]
                node = node.children[idx]
            depths.append(len(path))
            if node.terminal is None:
                pending.append((board, node, path))
            else:
                backup(path, node.terminal)
        expand_batch(pending, evaluate)
        for board, depth in zip(copies, depths):
            for _ in range(depth):
                board.pop()
    return roots
