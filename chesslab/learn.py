"""Outcome-based REINFORCE and PPO-style self-play (Monte Carlo returns)."""
from __future__ import annotations
import copy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from .model import batch_legal,masked_logits

@dataclass
class LearnConfig:
    algorithm: str="ppo"
    epochs: int=4
    batch_size: int=128
    clip: float=.2
    value_coef: float=.5
    entropy_coef: float=.01
    max_grad_norm: float=1.0

def frozen(model,device):
    opponent=copy.deepcopy(model).to(device).eval()
    opponent.requires_grad_(False)
    return opponent

def ppo_objective(new_logp,old_logp,advantage,clip):
    ratio=torch.exp((new_logp-old_logp).clamp(-20,20))
    surrogate=torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage)
    return -surrogate.mean(),float(((ratio-1).abs()>clip).float().mean().detach())

def update_policy(model,optimizer,decisions,config,device,rng):
    """PPO uses a fixed old-policy rollout; REINFORCE takes one batch gradient step.

    Targets are discounted White-centric rewards converted to each mover's
    perspective. Advantages use rollout-time value estimates as a baseline.
    No opponent/snapshot decisions are supplied to this function.
    """
    if not decisions:
        return {"policy_loss":None,"value_loss":None,"entropy":None,"clip_fraction":None,"updates":0}
    old_value=np.array([d.old_value for d in decisions],dtype=np.float32)
    returns=np.array([d.target for d in decisions],dtype=np.float32)
    advantages=returns-old_value
    # PPO advantage normalization is optional in theory, useful for stability.
    # REINFORCE uses the unnormalized advantage to retain its MC gradient.
    if config.algorithm=="ppo":
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
    model.train()
    count=len(decisions);epochs=config.epochs if config.algorithm=="ppo" else 1
    totals=np.zeros(4,dtype=np.float64);seen=0;updates=0
    if config.algorithm=="reinforce":
        optimizer.zero_grad(set_to_none=True)
    for _ in range(epochs):
        order=rng.permutation(count)
        for start in range(0,count,config.batch_size):
            ix=order[start:start+config.batch_size]
            batch=[decisions[i] for i in ix]
            x=torch.as_tensor(np.stack([d.state for d in batch]),device=device)
            legal,valid=batch_legal([d.legal for d in batch],device)
            chosen=torch.as_tensor([d.chosen for d in batch],device=device,dtype=torch.long)
            old=torch.as_tensor([d.old_logp for d in batch],device=device,dtype=torch.float32)
            adv=torch.as_tensor(advantages[ix],device=device)
            target=torch.as_tensor(returns[ix],device=device)
            pair,promo,value=model(x)
            logits=masked_logits(pair,promo,legal,valid)
            log_probs=F.log_softmax(logits,dim=-1)
            selected=log_probs.gather(1,chosen.unsqueeze(1)).squeeze(1)
            # Explicit invalid-action handling avoids 0 * -inf NaNs.
            logp_safe=log_probs.masked_fill(~valid,0.0)
            entropy=-(log_probs.exp()*logp_safe).sum(dim=1).mean()
            if config.algorithm=="ppo":
                policy_loss,clip_frac=ppo_objective(selected,old,adv,config.clip)
            else:
                policy_loss=-(selected*adv).mean();clip_frac=0.
            value_loss=.5*F.mse_loss(value,target)
            loss=policy_loss+config.value_coef*value_loss-config.entropy_coef*entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite policy/value loss")
            if config.algorithm=="ppo":
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm,error_if_nonfinite=True)
                optimizer.step();updates+=1
            else:
                # Accumulate the exact weighted full-rollout gradient before stepping.
                (loss*len(ix)/count).backward()
            totals+=len(ix)*np.array([policy_loss.item(),value_loss.item(),entropy.item(),clip_frac])
            seen+=len(ix)
    if config.algorithm=="reinforce":
        torch.nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm,error_if_nonfinite=True)
        optimizer.step();updates=1
    model.eval()
    result=dict(zip(("policy_loss","value_loss","entropy","clip_fraction"),(totals/seen).tolist()))
    result["updates"]=updates
    return result

