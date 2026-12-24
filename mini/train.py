"""CPU experiment runner; all learning happens in Python."""
import argparse
from pathlib import Path
from statistics import mean, stdev
from chesslab.agents import ALGORITHMS as TABULAR
from chesslab.deep_agents import DEEP_ALGOS
ALGORITHMS=TABULAR+DEEP_ALGOS
from chesslab.experiment import train_run,write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo",choices=(*ALGORITHMS,"all","deep","tabular"),default="dqn")
    p.add_argument("--episodes",type=int,default=2000)
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--eval-every",type=int,default=1000)
    p.add_argument("--eval-games",type=int,default=200)
    p.add_argument("--alpha",type=float,default=0.2)
    p.add_argument("--gamma",type=float,default=0.95)
    p.add_argument("--epsilon",type=float,default=None,help="Default 0.2 for tabular, 0.5 for DQN/DDQN")
    p.add_argument("--epsilon-min",type=float,default=.05)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--capacity",type=int,default=20000)
    p.add_argument("--train-every",type=int,default=4)
    p.add_argument("--target-every",type=int,default=100)
    p.add_argument("--rollout-size",type=int,default=256)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--clip",type=float,default=.2)
    p.add_argument("--gae-lambda",type=float,default=.95)
    p.add_argument("--entropy-coef",type=float,default=.01)
    p.add_argument("--opponent",choices=("random","capture"),default="random")
    p.add_argument("--start",choices=("fixed","varied"),default="fixed")
    p.add_argument("--limit",type=int,default=30)
    p.add_argument("--output",type=Path,default=Path("runs/demo"))
    args=p.parse_args()
    if min(args.episodes,args.eval_every,args.eval_games,args.limit)<=0:
        p.error("Episode counts, evaluation interval, and move limit must be positive.")
    if min(args.seeds)<0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Seeds must be non-negative and distinct.")
    if not (0<args.alpha<=1 and 0<=args.gamma<=1 and (args.epsilon is None or 0<=args.epsilon<=1)):
        p.error("Invalid alpha, gamma, or epsilon.")
    if min(args.hidden,args.batch_size,args.capacity,args.train_every,args.target_every,args.rollout_size,args.epochs)<=0 or args.capacity<max(args.batch_size,256):
        p.error("Invalid neural dimensions, update frequencies, or replay capacity.")
    if not (args.lr>0 and 0<=args.epsilon_min<=1 and 0<args.clip<1 and 0<=args.gae_lambda<=1 and args.entropy_coef>=0):
        p.error("Invalid neural hyperparameters.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("Output directory is not empty; choose a fresh --output directory.")
    args.output.mkdir(parents=True,exist_ok=True)
    algorithms={"all":ALGORITHMS,"deep":DEEP_ALGOS,"tabular":TABULAR}.get(args.algo,(args.algo,))
    results=[]
    for algo in algorithms:
        for seed in args.seeds:
            results.extend(train_run(algo,seed,args.episodes,args.eval_every,args.eval_games,
                                     args.output/f"{algo}_seed{seed}",args.alpha,args.gamma,
                                     (args.epsilon if args.epsilon is not None else (.5 if algo in DEEP_ALGOS else .2)),args.start,args.limit,
                                     lr=args.lr,hidden=args.hidden,batch_size=args.batch_size,
                                     capacity=args.capacity,train_every=args.train_every,target_every=args.target_every,
                                     rollout_size=args.rollout_size,epochs=args.epochs,clip=args.clip,
                                     lam=args.gae_lambda,entropy_coef=args.entropy_coef,
                                     epsilon_min=args.epsilon_min,train_opponent=args.opponent))
    write_csv(args.output/"all_tests.csv",results)
    summary=[]
    for algo in algorithms:
        for mode in ("fixed","varied"):
            for opponent in ("random","capture"):
                group=[r for r in results if r["algorithm"]==algo and
                       r["start_mode"]==mode and r["opponent"]==opponent]
                scores=[r["win_rate"] for r in group]
                summary.append({"algorithm":algo,"start_mode":mode,"opponent":opponent,
                                "seeds":len(scores),"mean_win_rate":mean(scores),
                                "sd_win_rate":stdev(scores) if len(scores)>1 else "",
                                "mean_steps":mean(r["mean_steps"] for r in group),
                                "mean_train_steps":mean(r["train_steps"] for r in group)})
    write_csv(args.output/"summary.csv",summary)
    print(f"\nSaved experiment to {args.output.resolve()}")
if __name__=="__main__":
    main()
