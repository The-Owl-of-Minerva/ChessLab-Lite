"""DQN, Double DQN and PPO with explicit legal-action masking."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .env import State,Action,white_moves
from .network import MLP,Adam

DEEP_ALGOS=("dqn","ddqn","ppo")
N_FEATURES=48
N_ACTIONS=32

def action_id(a):
    return a.to+(16 if a.piece=="R" else 0)

def decode(i):
    return Action("K" if i<16 else "R",int(i%16))

@lru_cache(maxsize=8192)
def features(s):
    x=np.zeros(N_FEATURES,dtype=np.float32)
    x[s.king]=1
    if s.rook>=0:
        x[16+s.rook]=1
    x[32+s.black]=1
    x.flags.writeable=False
    return x

@lru_cache(maxsize=8192)
def legal_mask(s):
    mask=np.zeros(N_ACTIONS,dtype=bool)
    mask[[action_id(a) for a in white_moves(s)]]=True
    mask.flags.writeable=False
    return mask

def masked_probs(logits,mask):
    """Numerically stable softmax over legal actions only (nonempty mask)."""
    if not np.all(mask.any(axis=-1)):
        raise ValueError("Cannot sample from an empty legal action set")
    masked=np.where(mask,logits,-np.inf)
    exp=np.exp(masked-np.max(masked,axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)

def greedy_id(values,s,rng):
    mask=legal_mask(s)
    mx=np.max(values[mask])
    best=np.flatnonzero(mask & (values==mx))
    return int(rng.choice(best.tolist()))

class Replay:
    """Fixed-capacity circular experience replay buffer."""
    def __init__(self,capacity):
        self.capacity=capacity;self.size=0;self.pos=0
        self.s=np.empty((capacity,N_FEATURES),np.float32)
        self.a=np.empty(capacity,np.int64)
        self.r=np.empty(capacity,np.float32)
        self.next=np.empty_like(self.s)
        self.terminal=np.empty(capacity,bool)
        self.mask=np.empty((capacity,N_ACTIONS),bool)

    def add(self,s,a,reward,nxt,terminal):
        i=self.pos
        self.s[i]=features(s);self.a[i]=action_id(a);self.r[i]=reward
        self.next[i]=features(nxt);self.terminal[i]=terminal
        self.mask[i]=legal_mask(nxt) if not terminal else False
        self.pos=(i+1)%self.capacity
        self.size=min(self.size+1,self.capacity)

    def sample(self,batch,rng):
        i=rng.choice(self.size,batch,replace=False)
        return self.s[i],self.a[i],self.r[i],self.next[i],self.terminal[i],self.mask[i]

def td_targets(r,terminal,mask,q_online,q_target,gamma,double=False):
    """Terminal rows have zero bootstrap. Illegal actions are never selected."""
    y=r.copy()
    active=np.flatnonzero(~terminal)
    if active.size:
        if double:
            action=np.argmax(np.where(mask[active],q_online[active],-np.inf),axis=1)
            bootstrap=q_target[active,action]
        else:
            bootstrap=np.max(np.where(mask[active],q_target[active],-np.inf),axis=1)
        y[active]+=gamma*bootstrap
    return y

class DQN:
    def __init__(self,algorithm="dqn",seed=42,hidden=64,lr=.001,gamma=.95,
                 epsilon=.5,epsilon_min=.05,batch_size=64,capacity=20000,
                 train_every=4,target_every=100):
        self.algorithm=algorithm;self.rng=np.random.default_rng(seed)
        self.hidden=hidden;self.lr=lr;self.gamma=gamma;self.epsilon=epsilon
        self.epsilon_min=min(epsilon,epsilon_min)
        self.batch_size=batch_size;self.train_every=train_every;self.target_every=target_every
        self.net=MLP((N_FEATURES,hidden,hidden,N_ACTIONS),self.rng)
        self.target=MLP(self.net.sizes,self.rng);self.target.copy_from(self.net)
        self.optimizer=Adam(self.net,lr)
        self.replay=Replay(capacity)
        self.env_steps=0;self.updates=0;self.last_loss=None;self.progress=0.0

    @property
    def n_params(self):
        return self.net.n_params

    @property
    def exploration(self):
        # Linear decay over the first 80% of episodes.
        return self.epsilon_min+(self.epsilon-self.epsilon_min)*max(0.,1.-self.progress/.8)

    def choose(self,s,rng,explore=False):
        if explore and rng.random()<self.exploration:
            return rng.choice(white_moves(s))
        return decode(greedy_id(self.net.forward(features(s)[None])[0],s,rng))

    def value(self,s,a):
        return float(self.net.forward(features(s)[None])[0,action_id(a)])

    def observe(self,s,a,reward,nxt,terminal):
        self.replay.add(s,a,reward,nxt,terminal);self.env_steps+=1
        if self.replay.size<max(self.batch_size,256) or self.env_steps%self.train_every:
            return
        x,a,r,nxt,d,mask=self.replay.sample(self.batch_size,self.rng)
        q,cache=self.net.forward(x,True)
        tq=self.target.forward(nxt)
        oq=self.net.forward(nxt) if self.algorithm=="ddqn" else tq
        y=td_targets(r,d,mask,oq,tq,self.gamma,self.algorithm=="ddqn")
        err=q[np.arange(len(a)),a]-y
        # Huber loss, delta=1: less sensitive to large TD errors.
        self.last_loss=float(np.mean(np.where(abs(err)<=1,.5*err*err,abs(err)-.5)))
        grad=np.zeros_like(q)
        grad[np.arange(len(a)),a]=np.clip(err,-1,1)/len(a)
        self.optimizer.step(self.net.backward(cache,grad))
        self.updates+=1
        if self.updates%self.target_every==0:
            self.target.copy_from(self.net)

    def finish_episode(self):
        pass

    def flush(self):
        pass

def gae(rewards,values,next_values,terminals,gamma=.95,lam=.95):
    """One trajectory only: terminal suppresses bootstrap; truncation preserves it."""
    delta=rewards+gamma*(~terminals)*next_values-values
    advantages=np.empty_like(delta)
    carry=0.
    for i in reversed(range(len(delta))):
        carry=float(delta[i])+gamma*lam*(not terminals[i])*carry
        advantages[i]=carry
    return advantages,advantages+values

def ppo_policy_loss_grad(logits,mask,actions,old_logp,adv,clip,entropy_coef):
    probs=masked_probs(logits,mask)
    rows=np.arange(len(actions))
    logp=np.log(np.maximum(probs,1e-30))
    ratio=np.exp(np.clip(logp[rows,actions]-old_logp,-20,20))
    clipped=np.clip(ratio,1-clip,1+clip)
    surrogate=np.minimum(ratio*adv,clipped*adv)
    entropy=-np.sum(probs*logp,axis=1)
    active=~(((adv>0)&(ratio>1+clip))|((adv<0)&(ratio<1-clip)))
    grad=-probs.copy();grad[rows,actions]+=1
    grad*=(-ratio*adv*active/len(actions))[:,None]
    grad+=entropy_coef*probs*(logp+entropy[:,None])/len(actions)
    return float(-surrogate.mean()-entropy_coef*entropy.mean()),grad

class PPO:
    """Clipped PPO, separate actor and critic, GAE and on-policy rollout batches."""
    algorithm="ppo"
    def __init__(self,seed=42,hidden=64,lr=.001,gamma=.95,
                 batch_size=64,rollout_size=256,epochs=4,clip=.2,
                 lam=.95,entropy_coef=.01):
        self.rng=np.random.default_rng(seed);self.hidden=hidden;self.lr=lr
        self.gamma=gamma;self.batch_size=batch_size;self.rollout_size=rollout_size
        self.epochs=epochs;self.clip=clip;self.lam=lam;self.entropy_coef=entropy_coef
        self.actor=MLP((N_FEATURES,hidden,hidden,N_ACTIONS),self.rng)
        self.critic=MLP((N_FEATURES,hidden,hidden,1),self.rng)
        self.actor_opt=Adam(self.actor,lr)
        self.critic_opt=Adam(self.critic,lr)
        self.trajectory=[];self.rollout=[]
        self.updates=0;self.last_loss=None;self.env_steps=0;self.progress=0.

    @property
    def n_params(self):
        return self.actor.n_params+self.critic.n_params

    def policy(self,s):
        return masked_probs(self.actor.forward(features(s)[None]),legal_mask(s)[None])[0]

    def choose(self,s,rng,explore=False):
        p=self.policy(s)
        if not explore:
            return decode(greedy_id(p,s,rng))
        ids=np.flatnonzero(legal_mask(s)).tolist()
        return decode(rng.choices(ids,weights=p[ids].tolist(),k=1)[0])

    def value(self,s,a):
        """Policy probability, not a Q-value."""
        return float(self.policy(s)[action_id(a)])

    def observe(self,s,a,reward,nxt,terminal):
        self.env_steps+=1
        x=features(s);a=action_id(a)
        old_logp=float(np.log(max(float(self.policy(s)[a]),1e-30)))
        v=float(self.critic.forward(x[None])[0,0])
        next_v=0. if terminal else float(self.critic.forward(features(nxt)[None])[0,0])
        self.trajectory.append((x,legal_mask(s),a,old_logp,reward,v,next_v,terminal))

    def finish_episode(self):
        if not self.trajectory:
            return
        x,mask,a,logp,r,v,nv,d=zip(*self.trajectory)
        adv,returns=gae(np.array(r,np.float32),np.array(v,np.float32),
                        np.array(nv,np.float32),np.array(d,bool),self.gamma,self.lam)
        self.rollout.extend(zip(x,mask,a,logp,adv,returns))
        self.trajectory=[]
        if len(self.rollout)>=self.rollout_size:
            self.flush()

    def flush(self):
        if not self.rollout:
            return
        x,mask,a,logp,adv,returns=zip(*self.rollout)
        x=np.array(x,np.float32);mask=np.array(mask,bool);a=np.array(a,np.int64)
        logp=np.array(logp,np.float32);adv=np.array(adv,np.float32)
        returns=np.array(returns,np.float32)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        losses=[]
        for _ in range(self.epochs):
            order=self.rng.permutation(len(x))
            for start in range(0,len(x),self.batch_size):
                i=order[start:start+self.batch_size]
                logits,cache=self.actor.forward(x[i],True)
                loss,grad=ppo_policy_loss_grad(logits,mask[i],a[i],logp[i],adv[i],
                                               self.clip,self.entropy_coef)
                self.actor_opt.step(self.actor.backward(cache,grad))
                v,cache=self.critic.forward(x[i],True)
                err=v[:,0]-returns[i]
                self.critic_opt.step(self.critic.backward(cache,(err/len(i))[:,None]))
                losses.append(loss+.5*float(np.mean(err*err)))
                self.updates+=1
        self.last_loss=float(np.mean(losses))
        self.rollout=[]

def save_deep(path,agent,metadata):
    """Portable weight-only NPZ: no pickle, optimizer state or replay buffer."""
    config={"format":"chesslab-0.3-neural","algorithm":agent.algorithm,
            "hidden":agent.hidden,"gamma":agent.gamma,"metadata":metadata}
    arrays={"config":np.array(json.dumps(config))}
    nets={"actor":agent.actor,"critic":agent.critic} if agent.algorithm=="ppo" else {"net":agent.net}
    for name,net in nets.items():
        for i,p in enumerate(net.params):
            arrays[f"{name}_{i}"]=p
    np.savez_compressed(Path(path),**arrays)

def load_deep(path):
    with np.load(path,allow_pickle=False) as data:
        conf=json.loads(data["config"].item())
        if conf["format"]!="chesslab-0.3-neural":
            raise ValueError("Unknown model format")
        settings=dict(hidden=conf["hidden"],gamma=conf["gamma"])
        if conf["algorithm"]=="ppo":
            agent=PPO(**settings);nets={"actor":agent.actor,"critic":agent.critic}
        elif conf["algorithm"] in ("dqn","ddqn"):
            agent=DQN(conf["algorithm"],**settings);nets={"net":agent.net}
        else:
            raise ValueError("Unknown neural algorithm")
        for name,net in nets.items():
            for i,p in enumerate(net.params):
                stored=data[f"{name}_{i}"]
                if stored.shape!=p.shape:
                    raise ValueError("Incompatible weight shapes")
                p[...] = stored
        if conf["algorithm"]!="ppo":
            agent.target.copy_from(agent.net)
        return agent,conf["metadata"]
