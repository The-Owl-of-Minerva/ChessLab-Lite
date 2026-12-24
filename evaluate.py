"""Evaluate a saved model without updating it."""
import argparse
import json
from chesslab.experiment import evaluate,load_model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--games",type=int,default=1000)
    p.add_argument("--seed",type=int,default=1200001)
    p.add_argument("--start",choices=("fixed","varied"),default="fixed")
    p.add_argument("--opponent",choices=("random","capture"),default="random")
    args=p.parse_args()
    if args.games<=0:
        p.error("--games must be positive")
    agent,metadata=load_model(args.model)
    result=evaluate(agent,args.games,args.seed,args.start,args.opponent,metadata["limit"])
    print(json.dumps({"algorithm":agent.algorithm,"seed":args.seed,"start":args.start,
                      "opponent":args.opponent,**result},indent=2))
if __name__=="__main__":
    main()
