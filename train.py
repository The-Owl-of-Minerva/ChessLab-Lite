"""Train on full 8x8 chess by self-play with a pool of frozen past opponents."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from collections import Counter,deque
import numpy as np
import torch
import chess
from chesslab.model import PolicyValueNet
from chesslab.checkpoint import choose_device,save_model,load_model
from chesslab.game import play_game,append_pgn
from chesslab.learn import LearnConfig,update_policy,frozen

def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo",choices=("ppo","reinforce"),default="ppo")
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--games-per-iter",type=int,default=8)
    p.add_argument("--max-plies",type=int,default=256,help="Artificial draw cap for rollouts")
    p.add_argument("--start",choices=("standard","mixed","endgame"),default="standard")
    p.add_argument("--endgame-prob",type=float,default=.5)
    p.add_argument("--history-prob",type=float,default=.5,help="Fraction of games against a frozen snapshot")
    p.add_argument("--pool-size",type=int,default=4)
    p.add_argument("--snapshot-every",type=int,default=1)
    p.add_argument("--gamma",type=float,default=.997)
    p.add_argument("--material-weight",type=float,default=0.,
                   help="Optional white-centric material-change shaping; zero = pure results")
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--hidden",type=int,default=128)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--clip",type=float,default=.2)
    p.add_argument("--entropy-coef",type=float,default=.01)
    p.add_argument("--value-coef",type=float,default=.5)
    p.add_argument("--eval-games",type=int,default=4,help="0 disables random-opponent validation")
    p.add_argument("--eval-every",type=int,default=1)
    p.add_argument("--eval-temperature",type=float,default=.5)
    p.add_argument("--eval-opening-plies",type=int,default=2)
    p.add_argument("--save-every",type=int,default=5)
    p.add_argument("--save-pgn",action="store_true")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0, mps")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--init-checkpoint",type=Path,help="Warm start weights (not exact resume)")
    p.add_argument("--output",type=Path,default=Path("runs/selfplay"))
    return p

def validate(p,a):
    positive=(a.iterations,a.games_per_iter,a.max_plies,a.pool_size,a.snapshot_every,
              a.channels,a.hidden,a.batch_size,a.epochs,a.eval_every,a.save_every,a.threads)
    if min(positive)<=0 or a.eval_games<0 or a.eval_opening_plies<0 or a.seed<0:
        p.error("Invalid count, seed, or model dimension")
    if not (0<=a.endgame_prob<=1 and 0<=a.history_prob<=1 and 0<=a.gamma<=1
            and a.lr>0 and 0<a.clip<1 and a.material_weight>=0 and a.entropy_coef>=0
            and a.value_coef>=0 and a.eval_temperature>=0):
        p.error("Invalid probability or hyperparameter")
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        p.error("Choose a fresh output directory; refusing to overwrite existing results")

def evaluate_random(model,args,device):
    # Independent validation RNG, reset each validation for repeated comparison.
    wins=draws=losses=0
    for i in range(args.eval_games):
        rng=np.random.default_rng(2000001+i)
        white=(i%2==0)
        game=play_game(model if white else None,None if white else model,device,rng,
                       max_plies=args.max_plies,temperature=args.eval_temperature,
                       random_opening=args.eval_opening_plies)
        z=game.white_score*(1 if white else -1)
        wins+=z>0;draws+=z==0;losses+=z<0
    n=args.eval_games
    return {"eval_win_rate":wins/n,"eval_draw_rate":draws/n,"eval_loss_rate":losses/n,
            "eval_score":(wins+.5*draws)/n}

def dump_row(path,row):
    exists=path.exists()
    with path.open("a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def main():
    p=build_parser();args=p.parse_args();validate(p,args)
    device=choose_device(args.device)
    torch.manual_seed(args.seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    rng=np.random.default_rng(args.seed)
    if args.init_checkpoint:
        model,_=load_model(args.init_checkpoint,device)
    else:
        model=PolicyValueNet(args.channels,args.hidden).to(device).eval()
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    learn=LearnConfig(args.algo,args.epochs,args.batch_size,args.clip,args.value_coef,args.entropy_coef)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update({"actual_device":str(device),"channels":model.channels,"hidden":model.hidden,
                   "torch_version":str(torch.__version__),"params":sum(p.numel() for p in model.parameters())})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    save_model(args.output/"initial.pt",model,{"iteration":0,"config":config})
    pool=deque(maxlen=args.pool_size)
    pool.append((0,frozen(model,device)))
    total_plies=0;total_decisions=0;history_games_seen=0
    print(f"Device: {device}; parameters: {config['params']:,}",flush=True)
    for iteration in range(1,args.iterations+1):
        # During all games in this iteration the current policy remains unchanged.
        model.eval()
        decisions=[];outcomes=Counter();reasons=Counter();historical=0
        hist_score=0.;hist_wins=hist_draws=0;endgames=0;plies=0
        for i in range(args.games_per_iter):
            use_history=bool(pool and rng.random()<args.history_prob)
            if use_history:
                version,opponent=pool[int(rng.integers(len(pool)))]
                # Alternate the learner's color across historical games.
                learner_white=(history_games_seen%2==0)
                history_games_seen+=1
                colors=frozenset((chess.WHITE if learner_white else chess.BLACK,))
                white=model if learner_white else opponent
                black=opponent if learner_white else model
                names=("learner",f"snapshot_{version}") if learner_white else (f"snapshot_{version}","learner")
            else:
                colors=frozenset((chess.WHITE,chess.BLACK))
                white=black=model;names=("learner","learner")
            game=play_game(white,black,device,rng,learner_colors=colors,
                           start=args.start,endgame_prob=args.endgame_prob,
                           max_plies=args.max_plies,gamma=args.gamma,
                           material_weight=args.material_weight,temperature=1.)
            decisions.extend(game.decisions)
            outcomes[game.result]+=1;reasons[game.reason]+=1
            plies+=len(game.moves);endgames+=game.start_kind=="endgame"
            if use_history:
                historical+=1
                z=game.white_score*(1 if learner_white else -1)
                hist_score+=(z+1)/2
                hist_wins+=z>0;hist_draws+=z==0
            if args.save_pgn:
                append_pgn(args.output/"selfplay.pgn",game,*names)
        stats=update_policy(model,optimizer,decisions,learn,device,rng)
        total_plies+=plies;total_decisions+=len(decisions)
        n=args.games_per_iter
        val={"eval_win_rate":None,"eval_draw_rate":None,"eval_loss_rate":None,"eval_score":None}
        if args.eval_games and (iteration%args.eval_every==0 or iteration==args.iterations):
            val=evaluate_random(model,args,device)
        row={"iteration":iteration,"games":n,"white_win_rate":outcomes["1-0"]/n,
             "black_win_rate":outcomes["0-1"]/n,"draw_rate":outcomes["1/2-1/2"]/n,
             "ply_limit_rate":reasons["ply_limit"]/n,"checkmate_rate":reasons["checkmate"]/n,
             "mean_plies":plies/n,"learner_decisions":len(decisions),
             "total_plies":total_plies,"total_learner_decisions":total_decisions,
             "endgame_games":endgames,"historical_games":historical,
             "historical_score":hist_score/historical if historical else None,
             "historical_win_rate":hist_wins/historical if historical else None,
             "historical_draw_rate":hist_draws/historical if historical else None,**stats,**val}
        dump_row(args.output/"history.csv",row)
        print(f"iter {iteration:03d} | plies {plies:5d} | learner decisions {len(decisions):5d} "
              f"| mate {row['checkmate_rate']:.1%} | draw {row['draw_rate']:.1%} "
              f"| eval score {val['eval_score'] if val['eval_score'] is not None else '-'}",flush=True)
        if iteration%args.snapshot_every==0:
            pool.append((iteration,frozen(model,device)))
        if iteration%args.save_every==0 or iteration==args.iterations:
            save_model(args.output/f"iter_{iteration:04d}.pt",model,{"iteration":iteration,"config":config})
    save_model(args.output/"final.pt",model,{"iteration":args.iterations,"config":config})
    print(f"Saved: {args.output/'final.pt'}")

if __name__=="__main__":
    main()

