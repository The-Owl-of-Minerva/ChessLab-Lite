"""Evaluate a checkpoint against random play or another checkpoint."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from collections import Counter
import numpy as np
from chesslab.checkpoint import choose_device,load_model
from chesslab.game import play_game,append_pgn

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--opponent",default="random",help="random or path to another .pt checkpoint")
    p.add_argument("--games",type=int,default=20)
    p.add_argument("--max-plies",type=int,default=256)
    p.add_argument("--temperature",type=float,default=.5)
    p.add_argument("--opening-plies",type=int,default=2,help="Uniform legal random opening plies")
    p.add_argument("--start",choices=("standard","endgame","mixed"),default="standard")
    p.add_argument("--seed",type=int,default=39001)
    p.add_argument("--device",default="auto")
    p.add_argument("--pgn",type=Path)
    p.add_argument("--json",type=Path)
    args=p.parse_args()
    if min(args.games,args.max_plies)<=0 or args.seed<0 or args.temperature<0 or args.opening_plies<0:
        p.error("Invalid arena setting")
    device=choose_device(args.device)
    model,_=load_model(args.model,device)
    opponent=None if args.opponent=="random" else load_model(args.opponent,device)[0]
    results=Counter();reasons=Counter();plies=0
    for i in range(args.games):
        # Alternate colors. Both games in each pair share initial random stream
        # (including the opening moves and curriculum draw).
        rng=np.random.default_rng(args.seed+i//2)
        as_white=(i%2==0)
        game=play_game(model if as_white else opponent,opponent if as_white else model,device,rng,
                       start=args.start,max_plies=args.max_plies,temperature=args.temperature,
                       random_opening=args.opening_plies)
        z=game.white_score*(1 if as_white else -1)
        result="win" if z>0 else ("loss" if z<0 else "draw")
        results[result]+=1;reasons[game.reason]+=1;plies+=len(game.moves)
        print(f"{i+1:03d} model {'White' if as_white else 'Black'}: {result} ({game.reason}, {len(game.moves)} plies)",flush=True)
        if args.pgn:
            args.pgn.parent.mkdir(parents=True,exist_ok=True)
            names=("model","opponent") if as_white else ("opponent","model")
            append_pgn(args.pgn,game,*names)
    summary={"model":str(args.model),"opponent":args.opponent,"games":args.games,
             "seed":args.seed,"start":args.start,"temperature":args.temperature,
             "opening_plies":args.opening_plies,"max_plies":args.max_plies,
             "wins":results["win"],"draws":results["draw"],"losses":results["loss"],
             "win_rate":results["win"]/args.games,
             "score":(results["win"]+.5*results["draw"])/args.games,
             "mean_plies":plies/args.games,"terminations":dict(reasons)}
    print(json.dumps(summary,indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(json.dumps(summary,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

