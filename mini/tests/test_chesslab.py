import unittest
import tempfile
from pathlib import Path
from random import Random
from chesslab.agents import Agent
from chesslab.env import (START,State,Action,play_white,white_moves,black_moves,
                          play_black,after_white,in_check,other_starts,adjacent,step)
from chesslab.experiment import episode,evaluate,save_model,load_model

class ChessLabTests(unittest.TestCase):
    def test_rook_blocked_and_kings_apart(self):
        self.assertNotIn(Action("R",14),white_moves(State(13,12,0)))
        self.assertNotIn(Action("K",5),white_moves(State(10,12,0)))
        with self.assertRaises(ValueError):
            play_white(START,Action("K",0))

    def test_capture(self):
        self.assertIn(1,black_moves(State(15,1,0)))
        self.assertNotIn(1,black_moves(State(6,1,0)))
        self.assertEqual(play_black(State(15,1,0),1).rook,-1)

    def test_mate_stalemate(self):
        self.assertTrue(in_check(State(9,3,0)))
        self.assertEqual(after_white(State(9,3,0)),"mate")
        self.assertEqual(after_white(State(1,4,3)),"stalemate")

    def test_start_positions(self):
        self.assertGreater(len(other_starts()),0)
        for s in other_starts():
            self.assertNotEqual(s,START)
            self.assertEqual(len(set(s)),3)
            self.assertFalse(adjacent(s.king,s.black))
            self.assertFalse(in_check(s))

    def test_update_formula(self):
        s=START
        a=white_moves(s)[0]
        nxt=step(s,a,Random(1)).next_state
        acts=white_moves(nxt)
        self.assertGreater(len(acts),1)
        for algo,expected in (("qlearning",.81),("sarsa",.18)):
            model=Agent(algo,alpha=1,gamma=.9)
            model.q[nxt,acts[0]]=.2
            model.q[nxt,acts[1]]=.9
            model.update(s,a,0,nxt,False,acts[0])
            self.assertAlmostEqual(model.value(s,a),expected)
            model.update(s,a,1,nxt,True)
            self.assertEqual(model.value(s,a),1)

    def test_learning_and_read_only_evaluation(self):
        for algo in ("qlearning","sarsa"):
            model=Agent(algo)
            baseline=evaluate(model,200,39001)["win_rate"]
            wr,br,sr=Random(42),Random(43),Random(44)
            for _ in range(5000):
                episode(model,wr,br,sr,train=True)
            before=model.q.copy()
            trained=evaluate(model,200,39001)["win_rate"]
            self.assertGreater(trained,baseline+.25)
            self.assertGreaterEqual(trained,.80)
            self.assertEqual(model.q,before)

    def test_model_roundtrip(self):
        model=Agent()
        a=white_moves(START)[0]
        model.q[START,a]=0.35
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"model.json"
            save_model(path,model,{"limit":30})
            restored,meta=load_model(path)
            self.assertEqual(restored.q,model.q)
            self.assertEqual(meta["limit"],30)

if __name__=="__main__":
    unittest.main()
