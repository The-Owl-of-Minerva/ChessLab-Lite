# ChessLab v0.4

**Standard chess, PyTorch, and self-play reinforcement learning.**  
**完整国际象棋、PyTorch 与自我对弈强化学习实验平台。**

ChessLab v0.4 introduces an 8 × 8 standard-chess environment powered by
`python-chess`, a convolutional policy/value network implemented in PyTorch,
and self-play against the current policy or frozen past checkpoints.
The previous miniature benchmark remains available in `mini/`.

ChessLab v0.4 使用 `python-chess` 构建标准 8 × 8 国际象棋环境，以 PyTorch 实现卷积策略价值网络，并通过当前策略自我对弈或与冻结历史模型对弈进行训练。上一版 4 × 4 残局的六种算法源码保留在 `mini/` 目录下。

This is a deliberately small self-play learning project, not AlphaZero or a competitive chess engine. It does not use Monte Carlo Tree Search (MCTS), Stockfish, or supervised chess data.

本项目是用于学习与实验的轻量级自我对弈框架，不是 AlphaZero 或竞技棋力引擎。不使用蒙特卡洛树搜索（MCTS）、Stockfish 或监督学习棋谱。

## 1. Quick Start | 快速开始

Python 3.10+ and PyTorch are required. Install the dependencies in a virtual
environment. If you already installed a compatible CUDA-enabled PyTorch build,
the standard Python dependencies can be installed without reinstalling Torch.

需要 Python 3.10 或更高版本及 PyTorch。建议使用虚拟环境。如果本机已安装兼容 CUDA 的 PyTorch，可只安装其余依赖，无需重新安装 Torch。

```bash
python -m pip install -r requirements.txt
```

Or if PyTorch is already installed / 若已安装 PyTorch：

```bash
python -m pip install python-chess numpy matplotlib
```

### Local smoke test | 本地冒烟测试

The following command exercises the full training pipeline with a tiny budget.
It is not intended to produce a strong model.

以下命令仅用很少的计算量验证完整训练流程，并不用于训练强模型。

```bash
python -m unittest discover -s tests -v
python train.py --algo ppo --iterations 1 --games-per-iter 2 --max-plies 32 --eval-games 0 --device cpu --output runs/smoke
```

### Standard chess self-play | 标准国际象棋自我对弈

```bash
python train.py --algo ppo --iterations 50 --games-per-iter 16 --max-plies 256 --history-prob 0.5 --device auto --save-pgn --output runs/standard_ppo
```

This example collects 800 full-chess rollouts (early game termination or artificial
ply-limit draw). The exact duration depends on hardware and game lengths.
`--device auto` selects CUDA, MPS, or CPU in that order when available.

此示例采集 800 局标准国际象棋轨迹（实际终局或人工步数上限和棋），训练时间取决于本机硬件和每局长度。`--device auto` 按 CUDA、MPS、CPU 的顺序选择可用设备。

### Optional mixed curriculum | 可选混合课程学习

Full chess is difficult to learn from sparse win/loss rewards. `--start mixed`
samples standard initial boards and several legal king/queen or king/rook endgames.
Mirrored positions exchange the colors. The rules remain those of standard chess.

完整国际象棋胜负奖励非常稀疏，随机初始策略可能长期无法学到将死。`--start mixed` 在标准开局与若干合法的王后对单王、王车对单王残局之间抽样，并随机交换双方颜色。棋盘规则仍为标准国际象棋。

```bash
python train.py --algo ppo --start mixed --endgame-prob 0.5 --iterations 50 --games-per-iter 16 --max-plies 256 --device auto --output runs/mixed_ppo
```

Train a second stage initialized from the mixed curriculum weights:

以混合课程训练的权重初始化第二阶段，并切换至标准初始局面：

```bash
python train.py --algo ppo --init-checkpoint runs/mixed_ppo/final.pt --start standard --iterations 50 --games-per-iter 16 --device auto --output runs/standard_stage2
```

`--init-checkpoint` is a weights-only warm start, not an exact resume. The optimizer
and opponent pool are recreated. Each experiment needs a fresh output directory.

`--init-checkpoint` 只加载已有权重，并非严格意义上的断点续训；优化器和历史对手池会重新创建。每次实验需要使用新的输出目录。

## 2. Environment | 标准国际象棋环境

| Component 组成 | Implementation 实现 |
|---|---|
| Board 棋盘 | Standard 8 × 8, 32 initial pieces / 标准棋盘与 32 枚初始棋子 |
| Legal moves 合法走法 | `python-chess` authoritative legal move generator / 使用规则引擎生成合法行动 |
| Specials 特殊规则 | Castling, en passant, queen/rook/bishop/knight promotion / 王车易位、吃过路兵、四种升变 |
| Terminal outcomes 终局 | Checkmate, stalemate, insufficient material, official automatic draw rules / 将死、逼和、子力不足与法定自动和棋 |
| Claimable draws 可申请和棋 | Automatically claims threefold and fifty-move draws / 自动申请三次重复和五十步规则和棋 |
| Input 输入 | 21 × 8 × 8 board/history summary tensor / 棋盘及历史摘要张量 |
| Action space 行动空间 | 64 × 64 × 5 = 20,480 unique move IDs before masking / 掩码前的固定走法编号 |
| Rollout limit 训练步数限制 | Default 256 half-moves (plies); capped games counted as artificial draws / 默认 256 个半回合，人工截断记作和棋 |

The model's history tensor is a summary, not a complete move history. The
environment retains the actual board move stack for rule adjudication. The
automatic claim policy and artificial ply limit are training conventions,
not additional official chess rules. No reinforcement learning code
reimplements chess legality.

模型输入仅包含历史摘要，并非完整历史棋谱。环境保留实际棋局的行动栈，用于规则判定。自动申请可申请和棋与人工步数截断属于训练约定，并非新增的正式国际象棋规则。强化学习部分不重新实现棋规。

### State and action encoding | 状态与行动编码

The 21 input planes include twelve piece-type/color planes, side to move,
four castling rights, legal en passant square, halfmove-clock normalization,
and indicators of the current position's twofold/threefold repetition.

21 个输入通道包括 12 个棋子类型与颜色通道、行动方、四种王车易位权、合法吃过路兵方格、归一化半回合钟，以及当前局面二次和三次重复的标记。

```text
action_id = (from_square * 64 + to_square) * 5 + promotion_id
promotion_id = {none: 0, queen: 1, rook: 2, bishop: 3, knight: 4}
```

All network action probabilities are computed over the board's legal moves only.
Illegal moves are never sampled or included in the policy normalization.

所有策略概率只在当前棋局的合法走法上归一化，非法走法不会被采样。

## 3. Policy/Value Network | 策略价值网络

```text
Board (21 × 8 × 8)
    └─ Conv(32) + ReLU
        └─ Conv(32) + ReLU
            └─ Flatten → Linear(128) + ReLU
                ├─ Move-pair head (4,096 logits)
                ├─ Promotion head (5 logits)
                └─ Value head (64 → 1)
```

The legal-move logit is the sum of its source-destination pair logit and
promotion logit. This factorized head distinguishes all legal moves without
a full 20,480-dimensional affine output layer. The value head estimates
the discounted return from the side-to-move's perspective.

合法行动的 logit 等于起点—终点组合的分数与升变分数之和。一种行动对应唯一编号，这样无需构建 20,480 维全连接输出层。Value 网络预测当前行动方视角的折扣累计回报。

### Self-play loop | 自我对弈流程

```
Current policy / 当前策略
         │
         ├── vs itself (train decisions from both sides)
         │   与自身对弈，收集双方学习决策
         │
         └── vs frozen past policy (train current side only)
             与冻结历史版本对弈，仅收集当前模型决策
                         │
                         ▼
                 Complete game / 完成一局
                         │
                         ▼
                Discounted targets / 计算回报
                         │
                         ▼
             Policy/value update / 更新策略价值网络
                         │
                         ▼
                  Snapshot pool / 历史对手池
```

The network is held fixed throughout each rollout collection iteration.
By default, roughly half the sampled games use a historical checkpoint
(`--history-prob 0.5`), and the current learner alternates colors across
historical-opponent games. The rest are symmetric self-play; both sides'
decisions are used. The pool keeps the most recent four frozen snapshots by
default. Frozen opponent actions are never directly included in training.

在每轮对弈轨迹收集过程中，网络权重保持不变。默认约一半棋局采用历史模型对手（`--history-prob 0.5`），当前学习方在历史模型棋局之间交替执白、执黑；其余棋局由当前模型双方自我对弈，并收集双方决策。对手池默认保留最近 4 个冻结快照，历史对手的行动不会直接纳入学习样本。

## 4. Learning Algorithms | 学习算法

### Outcome-based Monte Carlo targets | 基于胜负结果的蒙特卡洛回报

At the end of a game, White's terminal reward is $+1$ for a White win, $-1$
for a Black win, and $0$ for a draw (including rollout cap). Each learner
decision receives the discounted future reward from its own color's perspective.

棋局结束时，以白方为基准，白胜奖励 $+1$，黑胜奖励 $-1$，和棋（含人工截断）奖励 $0$。
将后续白方奖励转换至该决策方自身颜色的视角。

$$
G_t = c_t \sum_{k=t}^{T-1}\gamma^{k-t}r_k^{\text{White}},
\qquad c_t=\begin{cases}+1 & \text{White}\\-1 & \text{Black}\end{cases}
$$

An optional `--material-weight` adds a zero-sum normalized material-change
reward. It is disabled by default. Shaping changes the training objective and
is not equivalent to pure win/loss optimization.

可通过 `--material-weight` 添加零和归一化子力变化奖励，默认关闭。启用奖励塑形会改变训练目标，并不等价于纯粹的胜负优化。

### REINFORCE with a learned baseline | 带学习基线的 REINFORCE

The policy loss uses rollout-time value estimates as a baseline:
$A_t = G_t - V_{old}(s_t)$.

使用轨迹收集阶段的价值估计作为基线：$A_t = G_t - V_{old}(s_t)$。

$$
L_\pi=-\mathbb{E}[A_t\log \pi_\theta(a_t\mid s_t)]
$$

One weighted full-rollout gradient step is applied per iteration, with a separate
value loss and entropy bonus. The gradients are accumulated over mini-batches
before the optimizer step.

每轮迭代执行一次整批轨迹的策略梯度更新，同时优化价值损失并使用熵奖励。通过小批量梯度累积后统一更新模型参数。

```bash
python train.py --algo reinforce --start standard --iterations 30 --games-per-iter 16 --output runs/reinforce
```

### PPO-style clipped policy optimization | PPO 裁剪策略优化

PPO is the default algorithm. This implementation uses outcome-based Monte
Carlo returns and a learned critic baseline, rather than GAE. The rollout contains
only actions sampled by the current policy, at temperature 1.0. Old action
log-probabilities are retained for the probability ratio.

默认使用 PPO。本实现采用基于棋局结果的蒙特卡洛回报与学习得到的价值基线，而非 GAE。每批轨迹只包含当前策略在温度 1.0 下采样的学习行动，并保存旧策略的行动对数概率计算重要性比率。

$$
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{old}(a_t\mid s_t)}
$$

$$
L_\pi=-\mathbb{E}\left[
\min(\rho_t A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon) A_t)
\right]
$$

The critic fits $G_t$. The full loss is policy loss + weighted value loss
− weighted policy entropy. PPO performs four shuffled mini-batch epochs by
default, then discards the old-policy rollout.

Critic 拟合 $G_t$。完整损失为策略损失加权价值损失再减去加权策略熵。PPO 默认对每批轨迹进行四轮随机小批量优化，完成更新后丢弃旧策略轨迹。

## 5. Arena and Human Play | 竞技场与人机对弈

**Evaluate against a random opponent / 与随机对手评估**

```bash
python arena.py --model runs/standard_ppo/final.pt --opponent random --games 20 --pgn runs/standard_ppo/arena_random.pgn --json runs/standard_ppo/arena_random.json
```

**Compare initial and final checkpoints / 比较初始权重与最终权重**

```bash
python arena.py --model runs/standard_ppo/final.pt --opponent runs/standard_ppo/initial.pt --games 20 --pgn runs/standard_ppo/arena_initial.pgn
```

The arena alternates the model's colors, uses optional random opening plies
(default 2), and reports wins, draws, losses, win rate, score (win=1, draw=0.5,
loss=0), game lengths, and termination reasons. Two games in a pair share
the starting RNG seed. No weights change during evaluation. It does not estimate
official Elo or prove competitive playing strength.

竞技场交替安排模型执白、执黑，可使用随机开局半回合（默认 2），并统计胜、和、负、胜率、得分率（胜=1、和=0.5、负=0）、棋局长度及终局原因。同一配对的两局共享初始随机种子。评估过程中不改变模型权重；不估算正式 Elo，也不据此声称具备竞技棋力。

**Play against the model / 人机对弈**

```bash
python play.py --model runs/standard_ppo/final.pt --human-color white
```

Enter SAN (e.g. `Nf3`) or UCI (e.g. `g1f3`). Use `--human-color black` or
`--human-color none` to choose sides or watch the model play itself. An optional
`--fen` sets a valid starting board.

输入 SAN 棋谱（如 `Nf3`）或 UCI 走法（如 `g1f3`）。使用 `--human-color black` 执黑，
或使用 `--human-color none` 观看模型自我对弈。`--fen` 可指定合法初始局面。

## 6. Configuration and Outputs | 配置与输出

| Argument 参数 | Default 默认值 | Meaning 含义 |
|---|---:|---|
| `--algo` | ppo | PPO or REINFORCE |
| `--iterations` | 20 | Update iterations / 更新轮次 |
| `--games-per-iter` | 8 | Games collected per policy update / 每轮采集棋局数 |
| `--max-plies` | 256 | Artificial draw cap / 人工步数上限 |
| `--start` | standard | standard, mixed, endgame / 开局课程 |
| `--endgame-prob` | 0.5 | Endgame fraction when mixed / 混合课程中残局概率 |
| `--history-prob` | 0.5 | Probability of historical opponent / 历史对手概率 |
| `--pool-size` | 4 | Frozen opponent pool capacity / 冻结对手池容量 |
| `--snapshot-every` | 1 | Snapshot interval / 快照间隔（轮） |
| `--gamma` | 0.997 | Discount per half-move / 每半回合折扣率 |
| `--lr` | 0.0003 | Adam learning rate / 学习率 |
| `--epochs` | 4 | PPO update epochs / PPO 优化轮数 |
| `--batch-size` | 128 | Mini-batch size / 小批量 |
| `--clip` | 0.2 | PPO ratio clipping / PPO 比率裁剪 |
| `--entropy-coef` | 0.01 | Entropy bonus / 熵奖励 |
| `--value-coef` | 0.5 | Value-loss weight / 价值损失权重 |
| `--material-weight` | 0.0 | Optional material shaping / 可选子力塑形 |
| `--eval-games` | 4 | Validation games vs random / 随机对手验证局数 |
| `--eval-every` | 1 | Validation interval / 验证间隔（轮） |
| `--device` | auto | CUDA, MPS, or CPU |

```bash
python train.py --help
python plot.py runs/standard_ppo
```

| Output 文件 | Contents 内容 |
|---|---|
| `config.json` | Hyperparameters, actual device, seed / 超参数、设备、种子 |
| `history.csv` | Outcomes, lengths, caps, historical opponent score, policy/value loss, entropy, validation metrics / 对弈、损失、对手得分及评估指标 |
| `initial.pt` | Initial model weights / 初始权重 |
| `iter_*.pt` / `final.pt` | Periodic and final weights / 周期与最终权重 |
| `selfplay.pgn` | Optional PGN games (`--save-pgn`) / 可选自我对弈棋谱 |
| `learning_curves.png` | Plots produced from history.csv / 实验曲线图 |

Because self-play uses a changing opponent, White/Black win rates alone do
not measure skill improvement. Compare a fixed external baseline or fixed
checkpoint in the arena, and inspect cap-draw frequency.

由于自我对弈的对手持续变化，白方或黑方胜率本身无法衡量棋力提升。应通过竞技场与固定基线或固定模型进行对比，并关注人工截断和棋比例。

## 7. Repository Structure | 项目结构

```text
chesslab/
  encoding.py    Board tensor, action IDs / 状态与行动编码
  model.py       PyTorch policy and value network / 神经网络
  game.py        Standard rules, rollouts, PGN / 棋规、棋局与棋谱
  learn.py       PPO and REINFORCE updates / 策略更新
  checkpoint.py  Weight checkpoints / 模型保存加载
train.py         Self-play training / 自我对弈训练
arena.py         Model comparison / 模型竞技场
play.py          Human play / 人机对弈
plot.py          Experiment plots / 实验绘图
tests/           Standard-chess and learning tests / 自动化测试
mini/            Legacy v0.3 miniature benchmark source / v0.3 旧版源码
```
