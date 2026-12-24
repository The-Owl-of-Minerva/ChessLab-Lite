"""Training and independent evaluation; no model updates during evaluation."""
from collections import Counter
from pathlib import Path
from random import Random
import csv
import json
from .agents import Agent
from .env import Action, State, LIMIT, initial_state, step

OUTCOMES = ("mate", "stalemate", "capture", "timeout")

def episode(agent, white_rng, black_rng, start_rng, *, train=False,
            start_mode="fixed", opponent="random", limit=LIMIT):
    s = initial_state(start_mode,start_rng)
    a = agent.choose(s,white_rng,explore=train)
    for t in range(1,limit+1):
        nxt,reward,outcome,_ = step(s,a,black_rng,opponent)
        # Terminal chess outcomes have zero bootstrap. Time cap is truncation:
        # bootstrap from next state (and next behavior action for SARSA).
        next_a = None if outcome else agent.choose(nxt,white_rng,explore=train)
        if train:
            agent.update(s,a,reward,nxt,bool(outcome),next_a)
        if outcome:
            return outcome,t
        s,a = nxt,next_a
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
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data["format"] != "chesslab-0.2":
        raise ValueError("Unknown model format")
    agent=Agent(data["algorithm"],data["alpha"],data["gamma"],data["epsilon"])
    agent.q={(State(*s),Action(*a)):float(v) for s,a,v in data["q"]}
    return agent,data["metadata"]

def train_run(algorithm,seed,episodes,eval_every,eval_games,out,alpha,gamma,epsilon,start_mode,limit):
    agent=Agent(algorithm,alpha,gamma,epsilon)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    white_rng,black_rng,start_rng=Random(seed),Random(seed+1),Random(seed+2)
    config={"algorithm":algorithm,"seed":seed,"episodes":episodes,
            "eval_every":eval_every,"eval_games":eval_games,"alpha":alpha,
            "gamma":gamma,"epsilon":epsilon,"train_start":start_mode,"limit":limit,
            "train_opponent":"random","checkpoint_eval_seed":810001,"final_test_seed":910001}
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    rows=[]
    block_wins=block_games=0
    def checkpoint(n):
        stats=evaluate(agent,eval_games,config["checkpoint_eval_seed"],start_mode,limit=limit)
        row={"algorithm":algorithm,"seed":seed,"episode":n,
             "train_win_rate":block_wins/block_games if block_games else "",
             **stats,"q_entries":len(agent.q)}
        rows.append(row)
        print(f"{algorithm:10s} seed={seed:3d} episode={n:6d} validation win={stats['win_rate']:6.1%} Q={len(agent.q)}",flush=True)
    checkpoint(0)
    for n in range(1,episodes+1):
        outcome,_=episode(agent,white_rng,black_rng,start_rng,train=True,
                          start_mode=start_mode,limit=limit)
        block_wins+=outcome=="mate"
        block_games+=1
        if n%eval_every==0 or n==episodes:
            checkpoint(n)
            block_wins=block_games=0
    write_csv(out/"history.csv",rows)
    save_model(out/"model.json",agent,config)
    # Fresh evaluation seeds not used in checkpoint reporting.
    # "varied" = other starting positions, not provably unseen states.
    final=[]
    for mode in ("fixed","varied"):
        for opponent in ("random","capture"):
            final.append({"algorithm":algorithm,"seed":seed,"episodes":episodes,
                          "start_mode":mode,"opponent":opponent,
                          **evaluate(agent,eval_games,config["final_test_seed"],mode,opponent,limit),
                          "q_entries":len(agent.q)})
    write_csv(out/"test.csv",final)
    return final
