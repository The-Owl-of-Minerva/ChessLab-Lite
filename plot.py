"""Plot training history without claiming that self-play win rates equal strength."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    with (args.run/"history.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    x=[int(r["iteration"]) for r in rows]
    def series(key):
        return [float(r[key]) if r.get(key) not in (None,"") else float("nan") for r in rows]
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    ax=axes[0,0]
    for key,name in [("checkmate_rate","Checkmate"),("draw_rate","Draw"),("ply_limit_rate","Rollout cap (subset of draws)")]:
        ax.plot(x,series(key),label=name)
    ax.set(ylabel="Game fraction",title="Self-play outcomes",ylim=(-.03,1.03));ax.legend(fontsize=8)
    ax=axes[0,1]
    ax.plot(x,series("eval_score"),label="Score vs random",marker=".")
    ax.plot(x,series("eval_win_rate"),label="Win rate vs random",marker=".")
    ax.set(title="Standard-start validation",ylim=(-.03,1.03));ax.legend(fontsize=8)
    ax=axes[1,0]
    for key,label in [("policy_loss","Policy"),("value_loss","Value")]:
        ax.plot(x,series(key),label=label)
    ax.set(title="Training objectives");ax.legend(fontsize=8)
    ax=axes[1,1];ax.plot(x,series("entropy"),label="Policy entropy")
    ax.set(title="Policy entropy")
    for ax in axes.flat:
        ax.set_xlabel("Iteration");ax.grid(alpha=.2)
    fig.tight_layout()
    out=args.run/"learning_curves.png";fig.savefig(out,dpi=160);plt.close(fig)
    print(out)

if __name__=="__main__":
    main()

