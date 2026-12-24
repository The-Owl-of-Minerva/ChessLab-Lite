"""Tabular Q-learning (off-policy), SARSA (on-policy) and random baseline."""
from random import Random
from .env import white_moves

ALGORITHMS = ("random", "qlearning", "sarsa")

class Agent:
    def __init__(self, algorithm="qlearning", alpha=0.2, gamma=0.95, epsilon=0.2):
        if algorithm not in ALGORITHMS:
            raise ValueError("Unsupported algorithm")
        if not (0 < alpha <= 1 and 0 <= gamma <= 1 and 0 <= epsilon <= 1):
            raise ValueError("Invalid alpha, gamma or epsilon")
        self.algorithm = algorithm
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.q = {}

    def value(self, s, a):
        # A read never adds a row; evaluation cannot modify the model.
        return self.q.get((s,a), 0.0)

    def choose(self, s, rng: Random, explore=False):
        actions = white_moves(s)
        if not actions:
            raise ValueError("No legal actions")
        if self.algorithm == "random" or (explore and rng.random() < self.epsilon):
            return rng.choice(actions)
        best = max(self.value(s,a) for a in actions)
        return rng.choice([a for a in actions if self.value(s,a) == best])

    def update(self, s, a, reward, next_s, terminal, next_a=None):
        if self.algorithm == "random":
            return
        old = self.value(s,a)
        if terminal:
            target = reward
        elif self.algorithm == "qlearning":
            target = reward + self.gamma*max(self.value(next_s,b) for b in white_moves(next_s))
        else:
            if next_a is None:
                raise ValueError("SARSA needs the actual next behavior action")
            target = reward + self.gamma*self.value(next_s,next_a)
        self.q[(s,a)] = old + self.alpha*(target-old)
