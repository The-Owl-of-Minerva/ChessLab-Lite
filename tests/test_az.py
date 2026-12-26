"""Small CPU integration tests. Run after installing the server dependencies."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import chess
import numpy as np
import torch
from chesslab.az import SearchNet, evaluator, pack, unpack, update
from chesslab.matches import sample
from chesslab.search import search
from chesslab.checkpoint import load_model

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def test_update_with_ragged_actions_and_replay(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = SearchNet(8, 1)
        boards = [chess.Board(), chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")]
        roots = search(boards, evaluator(model, 'cpu'), 2)
        rows = [(*sample(b, r)[:3], float(i), bool(i))
                for i, (b,r) in enumerate(zip(boards, roots))]
        restored = list(unpack(pack(rows)))
        for original, new in zip(rows, restored):
            for a,b in zip(original, new):
                np.testing.assert_array_equal(a,b)
        old = [p.detach().clone() for p in model.parameters()]
        losses = update(model, torch.optim.AdamW(model.parameters()), restored, 'cpu')
        self.assertTrue(torch.isfinite(losses).all())
        self.assertEqual(losses[-1].item(), 1.)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old, model.parameters())))

    def test_resume_matches_uninterrupted_and_export(self):
        def run(script, *args):
            subprocess.run([sys.executable, script, '--device', 'cpu', *map(str,args)],
                           cwd=ROOT, check=True, timeout=180)
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            direct, split = base/'direct', base/'split'
            cfg = ['--channels',8,'--blocks',1,'--max-plies',3,'--games',2,'--batch',4,
                   '--simulations',2,'--threads',1,'--updates',2,'--capacity',10]
            run('train_az.py','--out',direct,'--iterations',2,*cfg)
            run('train_az.py','--out',split,'--iterations',1,*cfg)
            run('train_az.py','--out',split,'--iterations',2,'--threads',1,'--resume')
            a, _ = load_model(direct/'weights.pt','cpu')
            b, meta = load_model(split/'weights.pt','cpu')
            self.assertEqual(meta['iteration'],2)
            for x,y in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(x,y)
            run('evaluate_az.py','--model',split/'weights.pt','--opponent',split/'iter_00001.pt',
                '--out',base/'site','--pairs',1,'--simulations',2,'--max-plies',4)
            data = json.loads((base/'site/results.json').read_text(encoding='utf8'))
            self.assertEqual(len(data['games']),2)
            self.assertEqual(len(data['history']),2)


if __name__ == '__main__':
    unittest.main()
