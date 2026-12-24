"""Play Black in a terminal against a trained White agent."""
import argparse
from random import Random
from chesslab.experiment import load_model
from chesslab.env import (START,board,name,white_moves,play_white,black_moves,
                          after_white,play_black,choose_black)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--auto",action="store_true",help="Use random Black moves instead of human input")
    p.add_argument("--seed",type=int,default=2027)
    args=p.parse_args()
    agent,config=load_model(args.model)
    rng=Random(args.seed)
    s=START
    print(board(s))
    for ply in range(1,config["limit"]+1):
        a=agent.choose(s,rng)
        src=s.king if a.piece=="K" else s.rook
        score="P" if agent.algorithm=="ppo" else "Q"
        print(f"\nWhite: {a.piece}{name(src)} -> {name(a.to)} ({score}={agent.value(s,a):.3f})")
        s=play_white(s,a)
        print(board(s))
        outcome=after_white(s)
        if outcome:
            print("Checkmate: White wins." if outcome=="mate" else "Stalemate: draw.")
            return
        legal=black_moves(s)
        choices={name(i):i for i in legal}
        if args.auto:
            to=choose_black(s,rng)
        else:
            while True:
                value=input(f"Black move ({', '.join(choices)}; q quits): ").strip().lower()
                if value=="q":
                    return
                if value in choices:
                    to=choices[value]
                    break
                print("Illegal move. Select one of the listed squares.")
        print(f"Black: {name(s.black)} -> {name(to)}")
        s=play_black(s,to)
        print(board(s))
        if s.rook<0:
            print("Rook captured: draw.")
            return
    print("Move limit: draw.")
if __name__=="__main__":
    main()
