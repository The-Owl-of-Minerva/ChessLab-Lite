"""Play standard chess against a saved neural policy in a terminal."""
import argparse
import chess
import numpy as np
from chesslab.checkpoint import choose_device,load_model
from chesslab.model import choose_move
from chesslab.game import finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--human-color",choices=("white","black","none"),default="white")
    p.add_argument("--fen",help="Optional valid standard chess FEN")
    p.add_argument("--temperature",type=float,default=.5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-plies",type=int,default=512)
    p.add_argument("--device",default="auto")
    args=p.parse_args()
    if args.temperature<0 or args.max_plies<=0 or args.seed<0:
        p.error("Invalid play settings")
    device=choose_device(args.device)
    model,_=load_model(args.model,device)
    board=chess.Board(args.fen) if args.fen else chess.Board()
    if not board.is_valid():
        p.error("Invalid standard chess position")
    rng=np.random.default_rng(args.seed)
    for ply in range(args.max_plies+1):
        print("\n"+str(board))
        print("  a b c d e f g h")
        end=finish(board)
        if end:
            print(f"{end[0]} ({end[1]})")
            return
        if ply==args.max_plies:
            print("Stopped at the configured ply limit (rollout draw, not an official rule).")
            return
        side="white" if board.turn else "black"
        if args.human_color==side:
            while True:
                value=input(f"{side.title()} move (SAN e.g. Nf3, UCI e.g. g1f3, q to quit): ").strip()
                if value.lower()=="q":
                    return
                try:
                    try:
                        move=board.parse_san(value)
                    except ValueError:
                        move=board.parse_uci(value.lower())
                    if move not in board.legal_moves:
                        raise ValueError("Illegal move")
                    break
                except ValueError:
                    print("Illegal or ambiguous move; please retry.")
        else:
            move,_,_,_,_,v=choose_move(model,board,device,rng,args.temperature)
            print(f"AI {side}: {board.san(move)} (value {v:+.3f}, mover perspective)")
        board.push(move)

if __name__=="__main__":
    main()

