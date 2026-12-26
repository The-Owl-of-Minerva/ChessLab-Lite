import tempfile
import unittest
from pathlib import Path
import chess
import torch
import numpy as np
from chesslab.encoding import encode, move_id,id_move,legal_ids,CHANNELS
from chesslab.model import PolicyValueNet,choose_move,batch_legal,masked_logits
from chesslab.game import start_board,finish,Game,Decision,discounted_targets,play_game,ENDGAMES
from chesslab.learn import frozen,ppo_objective,update_policy,LearnConfig
from chesslab.checkpoint import save_model,load_model

class FullChessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device=torch.device("cpu")

    def test_initial_legal_actions(self):
        b=chess.Board()
        self.assertEqual(len(legal_ids(b)),20)
        self.assertEqual(encode(b).shape,(CHANNELS,8,8))
        self.assertEqual(encode(b)[:12].sum(),32)
        for move in b.legal_moves:
            self.assertEqual(id_move(move_id(move)),move)

    def test_castling_en_passant_and_promotions(self):
        cases=[
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",["e1g1","e1c1"]),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",["e5d6"]),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1",["a7a8q","a7a8r","a7a8b","a7a8n"])
        ]
        for fen,moves in cases:
            board=chess.Board(fen)
            self.assertTrue(board.is_valid())
            all_ids=set(legal_ids(board))
            for text in moves:
                move=chess.Move.from_uci(text)
                self.assertIn(move,board.legal_moves)
                self.assertIn(move_id(move),all_ids)
                self.assertEqual(id_move(move_id(move)),move)

    def test_curriculum_positions(self):
        for fen in ENDGAMES:
            b=chess.Board(fen)
            self.assertTrue(b.is_valid())
            self.assertFalse(b.is_game_over(claim_draw=True))
            self.assertTrue(b.mirror().is_valid())
        for i in range(10):
            b,_=start_board(np.random.default_rng(i),"mixed")
            self.assertTrue(b.is_valid())

    def test_mate_and_draw(self):
        b=chess.Board()
        for text in ["f2f3","e7e5","g2g4","d8h4"]:
            b.push_uci(text)
        self.assertEqual(finish(b),("0-1","checkmate",-1.))
        b=chess.Board("8/8/8/8/8/2k5/8/6K1 w - - 0 1")
        self.assertEqual(finish(b)[2],0.)
        b=chess.Board()
        for _ in range(2):
            for text in ["g1f3","g8f6","f3g1","f6g8"]:
                b.push_uci(text)
        self.assertEqual(finish(b)[0],"1/2-1/2")

    def test_zero_sum_targets(self):
        ds=[Decision(np.empty(0),np.empty(0),0,0.,0.,color,i)
            for i,color in enumerate([chess.WHITE,chess.BLACK,chess.WHITE])]
        discounted_targets([0.,0.,1.],ds,.9)
        np.testing.assert_allclose([d.target for d in ds],[.81,-.9,1.])

    def test_legal_mask_and_snapshot(self):
        model=PolicyValueNet(8,16)
        b=chess.Board();ids=legal_ids(b)
        padded,valid=batch_legal([ids,ids[:3]],self.device)
        out=masked_logits(torch.zeros(2,4096),torch.zeros(2,5),padded,valid)
        self.assertTrue(torch.isneginf(out[1,3:]).all())
        probs=torch.softmax(out,dim=1);self.assertEqual(float(probs[1,3:].sum()),0.)
        for i in range(5):
            move,*_=choose_move(model,b,self.device,np.random.default_rng(i),temperature=1.)
            self.assertIn(move,b.legal_moves)
        snapshot=frozen(model,self.device)
        self.assertFalse(any(p.requires_grad for p in snapshot.parameters()))
        with torch.no_grad():
            next(model.parameters()).add_(1)
        self.assertFalse(torch.equal(next(model.parameters()),next(snapshot.parameters())))

    def test_ppo_clipping(self):
        # Ratios above 1+clip for positive advantages and below 1-clip for negative advantages.
        logp=torch.log(torch.tensor([1.5,.5])).requires_grad_()
        loss,_=ppo_objective(logp,torch.zeros(2),torch.tensor([1.,-1.]),.2)
        loss.backward()
        torch.testing.assert_close(logp.grad,torch.zeros(2))

    def test_selfplay_and_checkpoint(self):
        model=PolicyValueNet(8,16)
        rng=np.random.default_rng(7)
        g=play_game(model,model,self.device,rng,learner_colors=frozenset((True,False)),max_plies=6)
        self.assertEqual(len(g.decisions),len(g.moves))
        b=chess.Board(g.initial_fen)
        for move in g.moves:
            self.assertIn(move,b.legal_moves)
            b.push(move)
        opponent=frozen(model,self.device)
        h=play_game(model,opponent,self.device,rng,learner_colors=frozenset((True,)),max_plies=6)
        self.assertTrue(all(d.color==chess.WHITE for d in h.decisions))
        opt=torch.optim.Adam(model.parameters(),lr=1e-3)
        for algorithm in ("ppo","reinforce"):
            # Fresh on-policy rollout per update.
            g=play_game(model,model,self.device,rng,learner_colors=frozenset((True,False)),max_plies=6)
            out=update_policy(model,opt,g.decisions,LearnConfig(algorithm,1,4),self.device,rng)
            self.assertGreater(out["updates"],0)
            self.assertTrue(np.isfinite(out["policy_loss"]))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.pt";save_model(path,model,{"iteration":1})
            restored,meta=load_model(path,self.device)
            self.assertEqual(meta["iteration"],1)
            x=torch.as_tensor(encode(chess.Board())).unsqueeze(0)
            for a,b in zip(model(x),restored(x)):
                torch.testing.assert_close(a,b)

if __name__=="__main__":
    unittest.main()

