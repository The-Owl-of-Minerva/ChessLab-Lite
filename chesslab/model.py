"""Compact PyTorch policy/value network, no MCTS or external chess engine."""
from __future__ import annotations
import chess
import numpy as np
import torch
from torch import nn
from .encoding import CHANNELS, PAIR_ACTIONS, PROMOTIONS, ACTION_SIZE, encode, legal_ids, id_move

class PolicyValueNet(nn.Module):
    """Convolutional trunk + factorized pair/promotion policy + scalar value.

    Action ID = (from_square * 64 + to_square)*5 + promotion_id.
    logit(move) = pair_logits[from,to] + promotion_logits[promotion].
    This is cheaper than a full 20,480-output affine head and still distinguishes
    every standard move, including the four promotion choices.
    """
    def __init__(self, channels: int=32, hidden: int=128):
        super().__init__()
        self.channels=channels
        self.hidden=hidden
        self.trunk=nn.Sequential(
            nn.Conv2d(CHANNELS,channels,3,padding=1),nn.ReLU(),
            nn.Conv2d(channels,channels,3,padding=1),nn.ReLU(),
            nn.Flatten(),nn.Linear(channels*8*8,hidden),nn.ReLU(),
        )
        self.pair=nn.Linear(hidden,PAIR_ACTIONS)
        self.promotion=nn.Linear(hidden,len(PROMOTIONS))
        self.value=nn.Sequential(nn.Linear(hidden,64),nn.ReLU(),nn.Linear(64,1))
        # Weak initial policy preference, so self-play starts near random.
        nn.init.normal_(self.pair.weight,std=.01)
        nn.init.zeros_(self.pair.bias)
        nn.init.normal_(self.promotion.weight,std=.01)
        nn.init.zeros_(self.promotion.bias)

    def forward(self, x):
        h=self.trunk(x)
        # Linear value: discounted returns may include optional material shaping.
        return self.pair(h),self.promotion(h),self.value(h).squeeze(-1)

def masked_logits(pair, promotion, action_ids, valid):
    """Gather legal IDs; padded IDs use index 0 but receive -inf thereafter."""
    chosen = pair.gather(1, action_ids // len(PROMOTIONS)) + promotion.gather(1, action_ids % len(PROMOTIONS))
    return chosen.masked_fill(~valid, -torch.inf)

def batch_legal(ids, device):
    """Pad ragged legal action lists and return validity mask."""
    width=max(map(len,ids))
    if width==0 or any(len(r)==0 for r in ids):
        raise ValueError("A policy batch cannot include a terminal position")
    padded=np.zeros((len(ids),width),dtype=np.int64)
    valid=np.zeros_like(padded,dtype=bool)
    for i,row in enumerate(ids):
        padded[i,:len(row)]=row
        valid[i,:len(row)]=True
    return torch.as_tensor(padded,device=device),torch.as_tensor(valid,device=device)

@torch.inference_mode()
def action_distribution(model,board,device,temperature=1.0):
    if temperature<=0:
        raise ValueError("Positive temperature required for distribution")
    state=encode(board)
    ids=legal_ids(board)
    if not len(ids):
        raise ValueError("Position has no legal moves")
    x=torch.as_tensor(state,device=device).unsqueeze(0)
    pair,promo,v=model(x)
    index=torch.as_tensor(ids,device=device).unsqueeze(0)
    logits=masked_logits(pair,promo,index,torch.ones_like(index,dtype=torch.bool))[0]
    log_probs=torch.log_softmax(logits/temperature,dim=0)
    return state,ids,log_probs.cpu().numpy(),float(v.item())

def choose_move(model,board,device,rng,temperature=1.0):
    # Eval may be greedy; rollout training uses temperature=1 for exact PPO ratios.
    state,ids,logp,value=action_distribution(model,board,device,temperature if temperature>0 else 1.0)
    if temperature==0:
        # Sample ties only; reconstruct argmax directly from scaled log-probs.
        best=np.flatnonzero(logp==logp.max())
        i=int(rng.choice(best))
    else:
        weights=np.exp(logp.astype(np.float64));weights/=weights.sum()
        i=int(rng.choice(len(ids),p=weights))
    move=id_move(int(ids[i]))
    if move not in board.legal_moves:
        raise RuntimeError("Legal-action encoder produced an invalid move")
    return move,state,ids,i,float(logp[i]),value

