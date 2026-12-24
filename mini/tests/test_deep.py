import unittest
import tempfile
from pathlib import Path
from random import Random
import numpy as np
from chesslab.env import START,white_moves
from chesslab.network import MLP,Adam
from chesslab.deep_agents import (DQN,PPO,Replay,action_id,decode,features,legal_mask,
    masked_probs,td_targets,gae,ppo_policy_loss_grad,save_deep,load_deep)
from chesslab.experiment import episode,evaluate

class DeepTests(unittest.TestCase):
    def test_features_actions_and_mask(self):
        self.assertEqual(features(START).shape,(48,))
        self.assertEqual(features(START).sum(),3)
        for a in white_moves(START):
            self.assertEqual(decode(action_id(a)),a)
            self.assertTrue(legal_mask(START)[action_id(a)])
        p=masked_probs(np.zeros((1,32)),legal_mask(START)[None])[0]
        self.assertAlmostEqual(float(p.sum()),1.)
        self.assertTrue(np.all(p[~legal_mask(START)]==0))

    def test_network_gradient(self):
        rng=np.random.default_rng(5)
        net=MLP((3,4,2),rng)
        x=np.array([[.2,.7,.3],[.1,-.4,.8]],np.float32)
        y,c=net.forward(x,True)
        gs=net.backward(c,y/len(x))
        for layer in range(len(net.params)):
            idx=np.unravel_index(np.argmax(np.abs(gs[layer])),gs[layer].shape)
            old=float(net.params[layer][idx]); h=1e-3
            net.params[layer][idx]=old+h
            plus=float(np.sum(net.forward(x)**2)/(2*len(x)))
            net.params[layer][idx]=old-h
            minus=float(np.sum(net.forward(x)**2)/(2*len(x)))
            net.params[layer][idx]=old
            self.assertAlmostEqual(float(gs[layer][idx]),(plus-minus)/(2*h),delta=2e-4)
        before=[p.copy() for p in net.params];Adam(net).step(gs)
        self.assertTrue(any(not np.array_equal(p,q) for p,q in zip(net.params,before)))

    def test_dqn_vs_double_and_terminal(self):
        r=np.array([0,1],np.float32);d=np.array([False,True])
        # Third action illegal; online prefers first, target prefers second.
        mask=np.array([[True,True,False],[False,False,False]])
        online=np.array([[7,3,99],[0,0,0]],np.float32)
        target=np.array([[2,5,99],[0,0,0]],np.float32)
        np.testing.assert_allclose(td_targets(r,d,mask,online,target,.9),[4.5,1.])
        np.testing.assert_allclose(td_targets(r,d,mask,online,target,.9,True),[1.8,1.])

    def test_replay_capacity(self):
        buf=Replay(3);a=white_moves(START)[0]
        for i in range(6):
            buf.add(START,a,i,START,False)
        self.assertEqual(buf.size,3)
        self.assertEqual(set(buf.sample(3,np.random.default_rng(1))[2]),{3.,4.,5.})

    def test_gae_terminal_and_truncation(self):
        # Last state terminal: no bootstrap even if next value is nonzero.
        adv,ret=gae(np.array([0.,1.]),np.array([.2,.4]),np.array([.4,9.]),
                    np.array([False,True]),gamma=.9,lam=1.)
        np.testing.assert_allclose(adv,[.7,.6])
        np.testing.assert_allclose(ret,[.9,1.])
        # Truncation retains next value, but never carries beyond collected rollout.
        adv,ret=gae(np.array([0.]),np.array([.2]),np.array([.5]),
                    np.array([False]),gamma=.9,lam=1.)
        np.testing.assert_allclose(ret,[.45])

    def test_ppo_gradient_and_clipping(self):
        logits=np.array([[.2,.5,8.],[.8,-.3,9.]],np.float64)
        mask=np.array([[True,True,False],[True,True,False]])
        actions=np.array([0,1]);adv=np.array([1.,-1.])
        old=np.log(masked_probs(logits,mask)[np.arange(2),actions])
        loss,grad=ppo_policy_loss_grad(logits,mask,actions,old,adv,.2,.01)
        for idx in np.ndindex(logits.shape):
            plus=logits.copy();minus=logits.copy();plus[idx]+=1e-5;minus[idx]-=1e-5
            lp,_=ppo_policy_loss_grad(plus,mask,actions,old,adv,.2,.01)
            lm,_=ppo_policy_loss_grad(minus,mask,actions,old,adv,.2,.01)
            self.assertAlmostEqual(grad[idx],(lp-lm)/2e-5,delta=1e-5)
        old=np.log(masked_probs(logits,mask)[np.arange(2),actions])-np.log([1.4,.6])
        _,clipped=ppo_policy_loss_grad(logits,mask,actions,old,adv,.2,0.)
        np.testing.assert_allclose(clipped,0.)

    def test_training_updates_checkpoint_and_readonly_evaluation(self):
        for agent in (DQN("dqn",hidden=16),DQN("ddqn",hidden=16),PPO(hidden=16,rollout_size=64)):
            wr,br,sr=Random(42),Random(43),Random(44)
            for _ in range(120):
                episode(agent,wr,br,sr,train=True)
            agent.flush()
            self.assertGreater(agent.updates,0)
            self.assertTrue(np.isfinite(agent.last_loss))
            updates=agent.updates
            before=[agent.value(START,a) for a in white_moves(START)]
            evaluate(agent,20,70001)
            self.assertEqual(agent.updates,updates)
            np.testing.assert_array_equal(before,[agent.value(START,a) for a in white_moves(START)])
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/"model.npz";save_deep(path,agent,{"limit":30})
                restored,meta=load_deep(path)
                np.testing.assert_allclose(before,[restored.value(START,a) for a in white_moves(START)])
                self.assertEqual(meta["limit"],30)
                self.assertEqual(restored.algorithm,agent.algorithm)
                for i in range(30):
                    self.assertIn(restored.choose(START,Random(i),True),white_moves(START))

if __name__=="__main__":
    unittest.main()
