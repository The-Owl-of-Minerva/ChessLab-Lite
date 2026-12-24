"""Training and independent evaluation; no model updates during evaluation."""
from collections import Counter
from pathlib import Path
from random import Random
import csv
import json
from .agents import Agent,ALGORITHMS
from .deep_agents import DEEP_ALGOS,DQN,PPO,save_deep,load_deep
from .env import Action, State, LIMIT, initial_state, step

OUTCOMES = ("mate", "stalemate", "capture", "timeout")

def episode(agent, white_rng, black_rng, start_rng, *, train=False,
            start_mode="fixed", opponent="random", limit=LIMIT):
    s=initial_state(start_mode,start_rng)
    a=agent.choose(s,white_rng,explore=train)
    neural=agent.algorithm in DEEP_ALGOS
    for t in range(1,limit+1):
        nxt,reward,outcome,_=step(s,a,black_rng,opponent)
        terminal=bool(outcome)
        if neural:
            if train:
                agent.observe(s,a,reward,nxt,terminal)
            if terminal or t==limit:
                if train:
                    agent.finish_episode()
                return outcome or "timeout",t
            next_a=agent.choose(nxt,white_rng,explore=train)
        else:
            # Carry the actual next behavior action for SARSA.
            next_a=None if terminal else agent.choose(nxt,white_rng,explore=train)
            if train:
                agent.update(s,a,reward,nxt,terminal,next_a)
            if terminal:
                return outcome,t
        s,a=nxt,next_a
    return "timeout",limit

def evaluate(agent, games, seed, start_mode="fixed", opponent="random", limit=LIMIT):
    counts, lengths = Counter(), []
    # Independent seed streams for policy ties, Black responses and starts.
    # Reset on each checkpoint so methods use the same evaluation protocol.
    for i in range(games):
        base=seed+10007*i
        outcome,length=episode(agent,Random(base),Random(base+1),Random(base+2),
                               start_mode=start_mode,opponent=opponent,limit=limit)
        counts[outcome]+=1
        lengths.append(length)
    return {"games":games, "win_rate":counts["mate"]/games,
            "mean_reward":counts["mate"]/games,
            "mean_steps":sum(lengths)/games,
            **{k:counts[k]/games for k in OUTCOMES if k != "mate"}}

def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def save_model(path,agent,metadata):
    data={"format":"chesslab-0.2", "algorithm":agent.algorithm,
          "alpha":agent.alpha,"gamma":agent.gamma,"epsilon":agent.epsilon,
          "metadata":metadata,
          "q":[[list(s),list(a),v] for (s,a),v in sorted(agent.q.items())]}
    Path(path).write_text(json.dumps(data,indent=2),encoding="utf-8")

def load_model(path):
    if Path(path).suffix == ".npz":
        return load_deep(path)
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data["format"] != "chesslab-0.2":
        raise ValueError("Unknown model format")
    agent=Agent(data["algorithm"],data["alpha"],data["gamma"],data["epsilon"])
    agent.q={(State(*s),Action(*a)):float(v) for s,a,v in data["q"]}
    return agent,data["metadata"]

def model_stats(agent):
    return {"q_entries":len(agent.q) if hasattr(agent,"q") else 0,
            "parameters":getattr(agent,"n_params",0),
            "gradient_updates":getattr(agent,"updates",0),
            "last_loss":getattr(agent,"last_loss",None)}

def train_run(algorithm,seed,episodes,eval_every,eval_games,out,alpha,gamma,epsilon,
              start_mode,limit,*,lr=.001,hidden=64,batch_size=64,capacity=20000,
              train_every=4,target_every=100,rollout_size=256,epochs=4,
              clip=.2,lam=.95,entropy_coef=.01,epsilon_min=.05,
              train_opponent="random"):
    if algorithm in ALGORITHMS:
        agent=Agent(algorithm,alpha,gamma,epsilon)
    elif algorithm in ("dqn","ddqn"):
        agent=DQN(algorithm,seed,hidden,lr,gamma,epsilon,epsilon_min,batch_size,
                  capacity,train_every,target_every)
    else:
        agent=PPO(seed,hidden,lr,gamma,batch_size,rollout_size,epochs,clip,lam,entropy_coef)
    neural=algorithm in DEEP_ALGOS
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    white_rng,black_rng,start_rng=Random(seed),Random(seed+1),Random(seed+2)
    config={"algorithm":algorithm,"seed":seed,"episodes":episodes,
            "eval_every":eval_every,"eval_games":eval_games,"alpha":alpha,
            "gamma":gamma,"epsilon":epsilon,"train_start":start_mode,"limit":limit,
            "train_opponent":train_opponent,"checkpoint_eval_seed":810001,"final_test_seed":910001,
            "lr":lr,"hidden":hidden,"batch_size":batch_size,"capacity":capacity,
            "train_every":train_every,"target_every":target_every,"rollout_size":rollout_size,
            "epochs":epochs,"clip":clip,"gae_lambda":lam,"entropy_coef":entropy_coef,
            "epsilon_min":epsilon_min}
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    rows=[]
    block_wins=block_games=train_steps=0
    def checkpoint(n):
        stats=evaluate(agent,eval_games,config["checkpoint_eval_seed"],start_mode,train_opponent,limit)
        row={"algorithm":algorithm,"seed":seed,"episode":n,
             "train_win_rate":block_wins/block_games if block_games else "",
             "train_steps":train_steps,
             **stats,**model_stats(agent)}
        rows.append(row)
        print(f"{algorithm:10s} seed={seed:3d} episode={n:6d} validation win={stats['win_rate']:6.1%} updates={row['gradient_updates']}",flush=True)
    checkpoint(0)
    for n in range(1,episodes+1):
        if neural:
            agent.progress=(n-1)/max(1,episodes-1)
        outcome,length=episode(agent,white_rng,black_rng,start_rng,train=True,
                          start_mode=start_mode,opponent=train_opponent,limit=limit)
        train_steps+=length
        block_wins+=outcome=="mate"
        block_games+=1
        if n==episodes and neural:
            agent.flush()
        if n%eval_every==0 or n==episodes:
            checkpoint(n)
            block_wins=block_games=0
    write_csv(out/"history.csv",rows)
    if neural:
        save_deep(out/"model.npz",agent,config)
    else:
        save_model(out/"model.json",agent,config)
    final=[]
    for mode in ("fixed","varied"):
        for opponent in ("random","capture"):
            final.append({"algorithm":algorithm,"seed":seed,"episodes":episodes,
                          "start_mode":mode,"opponent":opponent,"train_steps":train_steps,
                          **evaluate(agent,eval_games,config["final_test_seed"],mode,opponent,limit),
                          **model_stats(agent)})
    write_csv(out/"test.csv",final)
    return final
