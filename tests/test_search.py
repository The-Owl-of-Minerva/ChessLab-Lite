"""These tests require only chess and NumPy."""
import json
from pathlib import Path
import tempfile
import unittest
import chess
import numpy as np
from chesslab.encoding import encode
from chesslab.matches import paired_games, sample, self_play
from chesslab.report import export
from chesslab.rules import ENDGAMES, finish
from chesslab.search import search


def uniform(inputs):
    return [(np.ones(len(moves)), 0.) for _, moves in inputs]


class SearchTests(unittest.TestCase):
    def test_mate_for_both_colors(self):
        b = chess.Board(ENDGAMES[0])
        boards = [b, b.mirror()]
        roots = search(boards, uniform, 64)
        for board, root in zip(boards, roots):
            best = root.n.argmax()
            self.assertTrue(board.san(root.moves[best]).endswith('#'))
            self.assertEqual(root.w[best], root.n[best])
            self.assertEqual(root.n.sum(), 64)
            self.assertAlmostEqual(root.policy.sum(), 1.)

    def test_batch_and_perspective(self):
        batches = []
        def evaluate(inputs):
            batches.append(len(inputs))
            return [(np.ones(len(moves)), .8) for _, moves in inputs]
        roots = search([chess.Board(), chess.Board()], evaluate, 1)
        self.assertEqual(batches, [2, 2])
        self.assertAlmostEqual(roots[0].w.sum(), -.8)

    def test_repetition_preserved(self):
        board = chess.Board()
        for uci in 'g1f3 g8f6 f3g1 f6g8 g1f3 g8f6'.split():
            board.push_uci(uci)
        original = board.fen(), board.move_stack[:]
        def evaluate(inputs):
            return [(np.array([float(m.uci() == 'f3g1') for m in moves]), .8)
                    for b, moves in inputs]
        root = search([board], evaluate, 1)[0]
        self.assertEqual((board.fen(), board.move_stack), original)
        self.assertEqual(root.w.sum(), 0.)
        board.push_uci('f3g1')
        self.assertEqual(finish(board)[1], 'threefold_repetition')
        with self.assertRaises(ValueError):
            search([board], uniform, 1)

    def test_self_play_masks_only_truncations(self):
        cfg = dict(games=3, parallel=2, start='standard', endgame_prob=0,
                   max_plies=2, simulations=4, cpuct=1.5, explore_plies=1)
        games = list(self_play(uniform, np.random.default_rng(0), cfg))
        self.assertEqual(len(games), 3)
        for _, result, reason, rows in games:
            self.assertEqual((result, reason), ('*','ply_limit'))
            self.assertTrue(all(not row[-1] for row in rows))
        cfg.update(start='endgame', simulations=64, games=12, explore_plies=0)
        games = list(self_play(uniform, np.random.default_rng(5), cfg))
        mates = [rows for _, _, reason, rows in games if reason == 'checkmate']
        self.assertTrue(mates)
        for rows in mates:
            self.assertTrue(rows[-1][-1])
            self.assertEqual(rows[-1][-2], 1.)

    def test_features_and_legal_policy(self):
        b = chess.Board()
        b.push_san('Nf3')
        root = search([b], uniform, 3)[0]
        x, ids, pi, white = sample(b, root)
        np.testing.assert_allclose(x.astype('float32')/150, encode(b))
        self.assertFalse(white)
        self.assertEqual(len(ids), b.legal_moves.count())
        self.assertAlmostEqual(float(pi.sum()), 1.)

    def test_pairs_and_report(self):
        settings = dict(pairs=3, parallel=2, simulations=4, max_plies=4,
                        opening_plies=2, seed=9)
        games = list(paired_games(uniform, None, **settings))
        self.assertEqual(len(games), 6)
        for i in (1, 2, 3):
            a, b = [g for g in games if g['pair'] == i]
            self.assertNotEqual(a['white'], b['white'])
            self.assertEqual(a['moves'][:2], b['moves'][:2])
            self.assertEqual(a['choices'][0], [])
            self.assertEqual(a['status'], 'cap')
        with tempfile.TemporaryDirectory() as path:
            out = Path(path)/'site'
            settings.update(candidate='ChessLab #1', opponent='Random')
            export(out, games, settings, [dict(iteration=1, policy_loss=2., value_loss=None)])
            self.assertEqual({p.name for p in out.iterdir()}, {'index.html','results.json','games.pgn'})
            data = json.loads((out/'results.json').read_text(encoding='utf8'))
            self.assertEqual(data['score'], .5)
            self.assertEqual(len(data['games'][0]['frames']), 7)
            self.assertNotIn('CHESSLAB_REPORT', (out/'index.html').read_text(encoding='utf8'))
            self.assertEqual((out/'games.pgn').read_text().count('[Result "*"]'), 6)
            with self.assertRaises(FileExistsError):
                export(out, games, settings, [])


if __name__ == '__main__':
    unittest.main()
