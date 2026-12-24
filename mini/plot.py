"""Optional learning-curve visualization (requires matplotlib)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",type=Path)
    args=p.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        p.error("Install the optional plotting dependency: python -m pip install matplotlib")
    groups=defaultdict(lambda:defaultdict(list))
    for path in sorted(args.experiment.glob("*/history.csv")):
        with path.open(newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                groups[r["algorithm"]][int(r["episode"])].append(float(r["win_rate"]))
    if not groups:
        p.error("No history.csv files found")
    fig,ax=plt.subplots(figsize=(8,4.8))
    colors={"random":"#8c9694","qlearning":"#286d90","sarsa":"#bd713e","dqn":"#c74b48","ddqn":"#8c55a0","ppo":"#28846f"}
    labels={"random":"Random","qlearning":"Q-learning","sarsa":"SARSA","dqn":"DQN","ddqn":"Double DQN","ppo":"PPO"}
    for algo,series in groups.items():
        x=sorted(series)
        y=[mean(series[n]) for n in x]
        sd=[stdev(series[n]) if len(series[n])>1 else 0 for n in x]
        color=colors[algo]
        ax.plot(x,[v*100 for v in y],label=labels[algo],color=color,marker="o",ms=3)
        if any(sd):
            ax.fill_between(x,[max(0,m-d)*100 for m,d in zip(y,sd)],
                            [min(1,m+d)*100 for m,d in zip(y,sd)],color=color,alpha=.15)
    ax.set(xlabel="Training episodes",ylabel="Validation checkmate rate (%)",
           title="ChessLab v0.3 · learning curves",ylim=(-2,102))
    ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.tight_layout()
    target=args.experiment/"learning_curves.png"
    fig.savefig(target,dpi=160)
    plt.close(fig)
    print(target)
if __name__=="__main__":
    main()
