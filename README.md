# ChessLab v0.5

**Standard chess, PyTorch, and search-guided self-play reinforcement learning.**  
**完整国际象棋、PyTorch 与搜索引导的自我对弈强化学习。**

How does a chess agent improve after a game? ChessLab compares two answers on the same 8 × 8 board. REINFORCE and PPO use the outcome to adjust the probability of moves played. The AlphaZero-style learner also records how often tree search explored **each legal move**, so one position can teach the network about several alternatives.

一局棋结束后，模型能从中学到什么？ChessLab 在同一套标准棋规下比较两条路线。REINFORCE 和 PPO 根据棋局回报调整实战走法的概率。AlphaZero 风格的训练还会记录搜索对**每个合法走法**的访问次数，让模型从一个局面中学习多个候选方案的相对优先级。

| Method 方法 | Decision 走子依据 | Policy target 策略学习信号 | Entry 入口 |
|---|---|---|---|
| REINFORCE | Sample a legal move / 策略采样 | Raw advantage / 原始优势 | `train.py --algo reinforce` |
| PPO | Sample a legal move / 策略采样 | Clipped surrogate / 裁剪代理目标 | `train.py --algo ppo` |
| AlphaZero-style | PUCT tree search / 树搜索 | Root visit distribution / 根节点访问分布 | `train_az.py` |

All three train in Python on a local machine or server. The search learner starts from random weights and uses no external chess engine or human game database. The static viewer replays exported evaluations offline. The [4 × 4 benchmark](mini/README.md) remains available separately.

三种方法都在本地或服务器的 Python 环境中训练。搜索模型从随机权重出发，无需外部棋力引擎或人类棋谱。网页离线回放评估结果。早期的六种小棋盘算法保留在 [4 × 4 残局实验](mini/README.md) 中。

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

### Search-guided self-play | 搜索引导的自我对弈

These commands work in PowerShell and Bash. Use a fresh output directory, then resume the same run. Each pair in the last command plays both colors. Open `runs/first/site/index.html` after evaluation.

以下命令可在 PowerShell 或 Bash 中逐行执行。先用新目录训练三轮，再续训到第五轮，最后与第一轮模型换色对局。评估完成后直接打开 `runs/first/site/index.html`。

```bash
python -u train_az.py --device auto --out runs/first --iterations 3 --games 8 --parallel 8 --simulations 32 --start mixed --endgame-prob 0.25 --max-plies 256 --updates 16 --batch 64
python -u train_az.py --device auto --out runs/first --resume --iterations 5
python evaluate_az.py --device auto --model runs/first/weights.pt --opponent runs/first/iter_00001.pt --pairs 2 --simulations 32 --out runs/first/site
```

For a tiny end-to-end check under Bash, run `bash smoke.sh cuda` or `bash smoke.sh cpu`. The eight-ply cap tests the pipeline only. A repeat run needs a new path such as `bash smoke.sh cuda runs/smoke2`.

在 Bash 中可执行 `bash smoke.sh cuda` 或 `bash smoke.sh cpu`，检查训练、恢复、评估和导出。该脚本只走 8 个半步，不能用来判断棋力。重复运行请指定新目录。

### Local smoke test | 本地冒烟测试

The following commands exercise the full training pipeline with a tiny budget.
The PPO run checks the training path only.

以下命令仅用很少的计算量验证完整训练流程，并不用于训练强模型。

```bash
python -m unittest discover -s tests -v
python train.py --algo ppo --iterations 1 --games-per-iter 2 --max-plies 32 --eval-games 0 --device cpu --output runs/ppo_smoke
```

### PPO · Standard chess self-play | 标准国际象棋自我对弈

```bash
python train.py --algo ppo --iterations 50 --games-per-iter 16 --max-plies 256 --history-prob 0.5 --device auto --save-pgn --output runs/standard_ppo
```

This example collects 800 full-chess rollouts (early game termination or artificial
ply-limit draw). The exact duration depends on hardware and game lengths.
`--device auto` selects CUDA, MPS, or CPU in that order when available.

此示例采集 800 局标准国际象棋轨迹（实际终局或人工步数上限和棋），训练时间取决于本机硬件和每局长度。`--device auto` 按 CUDA、MPS、CPU 的顺序选择可用设备。

### PPO · Optional mixed curriculum | 可选混合课程学习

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
| Rollout limit 训练步数限制 | 256 plies by default / 默认 256 个半步。PPO 与 REINFORCE 记人工和棋，搜索训练屏蔽价值标签 |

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

For a halfmove clock $h$ and source, destination and promotion indices $f,d,u$, the clock plane and action identifier are

半回合钟 $h$ 记录自上次兵移动或吃子以来的半步数。设起点和终点编号为 $f,d$，升变编号为 $u$，则时钟通道和走法编号为

$$
x_{18}=\frac{\min(h,150)}{150},\qquad a=5(64f+d)+u.
$$

Squares run from a1 = 0 to h8 = 63. For example, `e2e4` has $f=12$, $d=28$, $u=0$, hence $a=3980$. Dividing the ID by five recovers the square pair and leaves the promotion as the remainder.

格子从 a1 的 0 编到 h8 的 63。例如 `e2e4` 的编号为 $5(64\times12+28)=3980$。将编号除以 5 取整可恢复起终点组合，余数就是升变类型。因此同一对格子上的升后与升马有不同编号。

## 3. Policy/Value Network | 策略价值网络

### CNN · PPO and REINFORCE | 卷积基线

Default architecture / 默认网络结构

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

### Shared legal policy | 共享的合法走法概率

Let $j=64f+d$. Both models combine the square-pair score $b_j$ and the promotion score $q_u$. The legal set $\mathcal{A}(s)$ is generated before normalization.

两种网络都把起终点组合分数 $b_j$ 与升变分数 $q_u$ 相加，再在当前局面 $s$ 的合法走法集合 $\mathcal{A}(s)$ 上应用 softmax。

$$
\ell_\theta(s,a)=b_j(s)+q_u(s)
$$

$$
p_\theta(a\mid s)=
\frac{\exp(\ell_\theta(s,a))}
{\sum_{b\in\mathcal{A}(s)}\exp(\ell_\theta(s,b))},
\qquad a\in\mathcal{A}(s).
$$

Illegal moves receive zero probability. Two legal scores differing by $\log 2$ have probability ratio 2. The compact head shares promotion preferences across square pairs. PPO and REINFORCE call this policy $\pi_\theta$. Search uses it as a prior.

非法走法概率为零。两个合法动作的分数相差 $\log 2$，概率就相差一倍。分解输出头节省参数，但同一局面下不同升变格共享升变偏好。PPO 与 REINFORCE 直接用这个分布走子，记为 $\pi_\theta$。搜索模型把它作为先验。

### Residual network · SearchNet | 搜索模型的残差网络

```text
21 × 8 × 8 → Conv 3×3 → GroupNorm → ReLU
           → 4 residual blocks (64 channels by default)
             ├─ Conv 1×1 → 4 planes → ReLU → Flatten → 4,096 + 5 logits
             └─ Conv 1×1 → 2 planes → ReLU → Flatten → 64 → ReLU → 1 → tanh
```

With $\sigma(x)=\max(0,x)$ and $C_1,C_2$ denoting convolution followed by eight-group normalization, one block computes

记 $\sigma(x)=\max(0,x)$ 为 ReLU，$C_1,C_2$ 各表示一次 3×3 卷积和八组 GroupNorm。每个残差块计算

$$
h_{k+1}=\sigma\left(h_k+C_2(\sigma(C_1(h_k)))\right).
$$

The skip path carries existing features forward. The two convolutions learn a correction. GroupNorm normalizes each sample within channel groups, so a search batch can shrink as games end.

跳跃连接把已有特征直接传给下一层，两层卷积学习需要补充的部分。GroupNorm 在单个样本内部按通道分组归一化，适合多局并行搜索时随棋局陆续结束而缩小的推理批次。

$$
v_\theta(s)=\tanh(g_\theta(s)),\qquad -1\leq v_\theta(s)\leq 1.
$$

The scalar $g_\theta$ is the value head's raw output. The target is the expected result for the player to move. Under win/draw/loss labels of $+1,0,-1$, an estimate of 0.3 represents a predicted win probability minus loss probability of 0.3.

$g_\theta$ 是价值头的原始分数。用 tanh 将它限制到胜负标签的范围。胜、和、负分别记为 $+1,0,-1$，所以价值估计 0.3 对应预计胜率减负率为 0.3。仅凭这个数无法区分高和棋率和低和棋率的局面。

### PPO & REINFORCE · Self-play loop | 自我对弈流程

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
G_t = c_t \sum_{k=t}^{T-1}\gamma^{k-t}r_k^{W},
\qquad c_t=\begin{cases}+1 & \text{White}\\-1 & \text{Black}\end{cases}
$$

An optional `--material-weight` adds a zero-sum normalized material-change
reward. It is disabled by default. Shaping changes the training objective and
is not equivalent to pure win/loss optimization.

可通过 `--material-weight` 添加零和归一化子力变化奖励，默认关闭。启用奖励塑形会改变训练目标，并不等价于纯粹的胜负优化。

Here $T$ counts plies, $t$ starts at zero, and $c_t$ is fixed by the mover at time $t$. With only the terminal result $z_W$, the expression simplifies to

$T$ 是总半步数，$t$ 从 0 开始。$c_t$ 由做出该决策的棋手颜色决定。只有末步获得白方视角的终局奖励 $z_W$ 时，原公式化简为

$$
G_t=c_t\gamma^{T-1-t}z_W.
$$

If White wins on the third ply, the three targets are $\gamma^2,-\gamma,1$. Both players' moves advance the discount clock, even when a frozen opponent supplies some moves.

例如白方在第三个半步获胜，三步对应的目标依次是 $\gamma^2,-\gamma,1$。对手每走一步也会增加折扣距离。冻结对手的行动不进入更新批次，但仍影响后续回报。

**Material shaping / 子力塑形**

$$
M(s)=\frac{1}{39}\sum_i w_i(n_i^W-n_i^B),\qquad
w=(1,3,3,5,9).
$$

$$
r_t^W=\lambda[M(s_{t+1})-M(s_t)]+\mathbf{1}_{t=T-1}z_W.
$$

The counts $n_i$ cover pawns, knights, bishops, rooks and queens in that order. Each side starts with 39 points. A free rook capture by White adds $5\lambda/39$. The indicator adds the result only on the last ply.

$n_i$ 依次统计兵、马、象、车、后，单方初始总分为 39。白方净吃一车，额外奖励为 $5\lambda/39$。指示函数只在最后一步加入胜负奖励。$\lambda$ 由 `--material-weight` 控制，默认值 0。

### REINFORCE with a learned baseline | 带学习基线的 REINFORCE

The policy loss uses rollout-time value estimates as a baseline:
$A_t = G_t - V_{old}(s_t)$.

使用轨迹收集阶段的价值估计作为基线：$A_t = G_t - V_{old}(s_t)$。

$$
L_\pi=-\mathbb{E}[A_t\log \pi_\theta(a_t\mid s_t)]
$$

$V_{\mathrm{old}}$ is frozen at collection time. For $G_t=0.8$ and a baseline of 0.3, the advantage is 0.5. Minimizing the policy term favors that sampled move. A negative advantage reverses the direction. The baseline reduces the influence of positions that were already favorable.

基线取自收集棋局时的网络，更新时视作常数。若实际回报为 0.8，原估计为 0.3，优势就是 0.5，策略项会鼓励这一走法。若结果低于预期，优势为负，即使最终赢棋，策略项也可能降低该走法的概率。

One weighted full-rollout gradient step is applied per iteration, with a separate
value loss and entropy bonus. The gradients are accumulated over mini-batches
before the optimizer step.

每轮迭代执行一次整批轨迹的策略梯度更新，同时优化价值损失并使用熵奖励。通过小批量梯度累积后统一更新模型参数。

```bash
python train.py --algo reinforce --start standard --iterations 30 --games-per-iter 16 --output runs/reinforce
```

### PPO-style clipped policy optimization | PPO 裁剪策略优化

PPO is the default in `train.py`. This implementation uses outcome-based Monte
Carlo returns and a learned critic baseline, rather than GAE. The rollout contains
only actions sampled by the current policy, at temperature 1.0. Old action
log-probabilities are retained for the probability ratio.

`train.py` 默认使用 PPO。本实现采用基于棋局结果的蒙特卡洛回报与学习得到的价值基线，而非 GAE。每批轨迹只包含当前策略在温度 1.0 下采样的学习行动，并保存旧策略的行动对数概率计算重要性比率。

$$
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{old}(a_t\mid s_t)}
$$

$$
L_\pi=-\mathbb{E}\left[
\min(\rho_t A_t,
\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon) A_t)
\right]
$$

For PPO only, the $A_t$ used in the clipped objective is standardized across the learner's rollout. The implementation computes the ratio from log probabilities and bounds the exponent for numerical stability.

仅 PPO 会将整批学习方的优势标准化。上式的 $A_t$ 实际代入下面的 $\hat A_t$。代码用对数概率之差计算比率，先限制指数范围以避免数值溢出。

$$
\hat A_t=\frac{A_t-\mu_A}{\sigma_A+10^{-8}},\qquad
\rho_t=\exp\left(\mathrm{clip}(\log\pi_\theta-\log\pi_{\mathrm{old}},-20,20)\right).
$$

Here $\mu_A$ and $\sigma_A$ are the rollout mean and population standard deviation. For $\epsilon=0.2$, a positive advantage stops earning extra credit above a ratio of 1.2. For a negative advantage the corresponding threshold is 0.8. Clipping shapes the incentive without imposing a hard bound on the updated policy.

$\mu_A$ 和 $\sigma_A$ 分别为整批优势的均值和总体标准差。例如旧概率为 0.20，新概率为 0.30，比率为 1.5。当标准化优势为 1、$\epsilon=0.2$ 时，代理目标取 1.5 与 1.2 中较小的 1.2。负优势时，抑制过度更新的阈值在 0.8 一侧。这个裁剪作用于目标函数，更新后的实际概率比仍可能越界。

### Shared actor–critic objective | 两种策略梯度方法的联合损失

$$
L_V=\frac{1}{2}\mathbb{E}_t[(V_\theta(s_t)-G_t)^2]
$$

$$
H=-\mathbb{E}_t\left[\sum_{a\in\mathcal{A}(s_t)}
\pi_\theta(a\mid s_t)\log\pi_\theta(a\mid s_t)\right]
$$

$$
L=L_\pi+c_V L_V-c_H H.
$$

$L_\pi$ is the selected algorithm's policy loss. Value regression fits the observed return. Higher entropy means less concentrated move probabilities, so subtracting entropy encourages exploration. Defaults are $c_V=0.5$ and $c_H=0.01$.

$L_\pi$ 取对应算法的策略损失，$L_V$ 衡量回报预测误差，$H$ 衡量合法走法概率分布的分散程度。最小化损失时，减去熵会鼓励探索。默认系数分别为 0.5 和 0.01。注意 $L_V$ 本身还包含一个 1/2，因此均方误差的总系数为 0.25。

PPO performs four shuffled mini-batch epochs by
default, then discards the old-policy rollout.

PPO 默认对每批轨迹进行四轮随机小批量优化，完成更新后丢弃旧策略轨迹。

### Search-guided policy improvement | 搜索引导的策略改进

```text
SearchNet → legal priors and value → PUCT simulations → root visits
    ↑                                                       │
    │                                             play a move and repeat
    │                                                       ↓
 AdamW ← sample replay positions ← attach outcomes at game end
```

One network plays both colors and stays fixed while games are collected. Each real move starts a fresh tree. Each simulation selects one leaf per active game. Nonterminal leaves share a forward pass, while terminal leaves use the exact result. Root expansion happens before the simulation budget starts.

同一网络执黑白双方，当轮收集棋局期间权重固定。每走一步实战棋都重新建树。每次模拟从每个活跃对局选出一个叶节点，非终局叶节点一起送入网络，终局直接读取棋规判定结果。根节点的首次展开不占模拟预算。

#### 1. Root exploration | 根节点探索

$$
\eta\sim\mathrm{Dirichlet}(0.3,\ldots,0.3),\qquad
P(s,a)=0.75p_\theta(a\mid s)+0.25\eta_a.
$$

One noise vector is drawn per self-play root, with one component per legal move. Both distributions sum to one, so the mixture is normalized. Internal nodes and evaluation roots use the network prior directly.

自我对弈时，每个根节点只抽一次噪声向量，每个合法动作对应一个分量。0.3 控制噪声分布的集中程度，0.25 控制混入比例。两者含义不同。树的内部节点和评估时的根节点直接使用网络先验。

#### 2. Selection | PUCT 选择

At a node $s$, $N_a$ counts traversals of edge $a$ and $W_a$ sums values from the parent player's perspective. Unvisited edges start at zero.

对局面 $s$，$N_a$ 记录走法 $a$ 被访问的次数，$W_a$ 累积父节点行棋方视角的价值。两者初始均为零。

$$
Q_a=\frac{W_a}{\max(1,N_a)},\qquad
U_a=c_{\mathrm{puct}}P(s,a)
\frac{\sqrt{\max(1,\sum_b N_b)}}{1+N_a}.
$$

$$
a^*=\arg\max_{a\in\mathcal{A}(s)}(Q_a+U_a).
$$

$Q_a$ rewards moves that have scored well. $U_a$ gives priority to plausible moves with fewer visits. The lower bound of one inside the square root lets priors guide the first simulation. The default exploration constant is 1.5.

$Q_a$ 表示该走法过去的平均表现。$U_a$ 鼓励搜索先验较高、访问次数较少的走法。根号内部至少取 1，使第一次模拟也能依据先验选点。探索常数默认为 1.5。

**Worked example / 手算示例**

Suppose a node has only two moves and 16 visits in total. / 假设某节点只有两个合法走法，累计访问 16 次。

| Move 走法 | Prior 先验 | Visits 次数 | $Q$ | $U$ | $Q+U$ |
|---|---:|---:|---:|---:|---:|
| A | 0.60 | 12 | 0.40 | 0.277 | 0.677 |
| B | 0.40 | 4 | 0.25 | 0.480 | 0.730 |

The next simulation selects B. If search stopped here, greedy play would select A because it has more visits. / 下一次模拟会探索 B。若此时结束搜索，贪心走子会选择访问次数更多的 A。搜索过程中的选边规则与最终走子规则各有用途。

#### 3. Expansion and backup | 展开与价值回传

Let $s_L$ be the leaf. Use its network value for a live position. At a terminal leaf use $v_L=c_L z_W$, where $c_L$ denotes the side to move. A draw has value zero.

设叶节点为 $s_L$。若尚未终局，使用网络预测 $v_L=v_\theta(s_L)$ 并展开合法走法。若已终局，则用 $v_L=c_L z_W$ 将白方结果转换到叶节点行棋方视角。和棋价值为零。

$$
v_i=-v_{i+1},\qquad
N_{a_i}\leftarrow N_{a_i}+1,\qquad
W_{a_i}\leftarrow W_{a_i}+v_i.
$$

Each edge changes the side to move. If White delivers checkmate, Black is to move at the leaf and receives −1. The winning White move receives +1 after one sign flip. No discount is used during search.

回传每经过一条边，行棋方就交换一次，因此价值逐层变号。例如白方一步将死后，叶节点轮到黑方，价值为 −1。回传到白方刚才选择的边时变成 +1。搜索回传不使用折扣因子。

#### 4. Visit targets and move choice | 访问分布与实际走子

$$
\pi^{\mathrm{search}}(a\mid s)=\frac{N_a}{\sum_b N_b}.
$$

The denominator equals the simulation budget. Counts of 12 and 4 give a target of (0.75, 0.25). During the first 24 self-play plies the agent samples from this distribution. Later it plays the most visited move. Evaluation always chooses the most visited move after the random opening.

分母等于模拟次数。沿用上例，12 次与 4 次访问对应策略标签 (0.75, 0.25)。默认自我对弈前 24 个半步按该分布采样，之后取访问次数最多的走法。评估在随机开局后始终取访问次数最多的走法。即使实战只走了 A，训练也保留 B 的 0.25 权重。

#### 5. Replay and masked value regression | 经验回放与价值掩码

The replay buffer stores encoded positions, legal IDs, visit targets, player-relative outcomes and label masks. It evicts the oldest positions when full. Each update samples positions uniformly with replacement.

经验池保存编码局面、合法走法编号、访问分布、当前行棋方视角的结果及标签掩码。容量满时淘汰最早的局面，每次更新均匀有放回抽取。长对局贡献的局面更多，因此按局面采样与按棋局采样的权重不同。

$$
z_i=c_i z_W,\qquad
m_i=\begin{cases}
1 & \text{rule-based ending} \\
0 & \text{ply limit}
\end{cases}
$$

A real draw supplies a zero target with $m_i=1$. An unfinished game has $m_i=0$ and contributes only to the policy term. For a batch of $B$ positions, the losses are

规则和棋有明确的零标签，$m_i=1$。人为截断的局面取 $m_i=0$，只参与策略学习。对含 $B$ 个局面的批次，损失为

$$
L_p=-\frac{1}{B}\sum_{i=1}^{B}\sum_{a\in\mathcal{A}(s_i)}
\pi^{\mathrm{search}}(a\mid s_i)\log p_\theta(a\mid s_i).
$$

$$
L_v=\frac{\sum_{i=1}^{B}m_i(v_\theta(s_i)-z_i)^2}
{\max(1,\sum_{i=1}^{B}m_i)},\qquad L_{\mathrm{search}}=L_p+L_v.
$$

Cross-entropy trains the network to reproduce the search distribution. Value regression averages only over labeled positions. With 128 positions and 32 known outcomes, the two denominators are 128 and 32. With no valid labels, the value term is zero. The log reports `null` if every batch in the iteration lacks labels.

交叉熵让网络拟合搜索后的走法分布。价值均方误差只在有标签的局面上求平均。若 128 个局面中仅 32 个有真实结果，两项的分母分别是 128 和 32。整批没有有效标签时价值项为零。若整轮都没有标签，日志中的价值损失为 `null`，并不表示预测完全准确。

#### 6. Optimization | 参数更新

$$
g=\nabla_\theta L_{\mathrm{search}},\qquad
g_{\mathrm{clip}}=g\min\left(1,\frac{1}{\Vert g\Vert_2+10^{-6}}\right).
$$

The global gradient norm is capped at one before AdamW. The default learning rate is 0.001 and decoupled weight decay is 0.0001. A gradient of norm 5 is scaled to approximately one, preserving direction. Weight decay is applied by the optimizer, outside the two reported losses.

AdamW 更新前对全局梯度做范数裁剪。若梯度范数为 5，各分量约缩小至原来的五分之一，方向保持不变。默认学习率为 0.001，解耦权重衰减为 0.0001。权重衰减由优化器执行，不计入日志中的两项损失。

## 5. Arena and Human Play | 竞技场与人机对弈

### Search arena | 搜索模型换色评估

Compare the latest weights with random legal play or the frozen first iteration. Each command writes to a fresh directory. The first checkpoint has already received one round of updates.

将最新权重与随机合法走子或第一轮冻结模型比较。每条命令使用独立目录。第一轮快照已经更新过一次，与随机初始化的权重有区别。

```bash
python evaluate_az.py --device auto --model runs/first/weights.pt --pairs 10 --simulations 64 --seed 2027 --out runs/first/vs-random
python evaluate_az.py --device auto --model runs/first/weights.pt --opponent runs/first/iter_00001.pt --pairs 20 --simulations 64 --seed 2027 --out runs/first/vs-first
```

Each pair starts from the same standard-board random opening (default four plies) and swaps model colors. Both neural players choose the most visited move without root noise. Each game is capped at 320 additional plies by default. The fixed seed reproduces the opening suite. Reserve another seed for a final test if this suite informed model selection.

每组开局交换黑白下两局，20 组共 40 局。评估使用标准棋盘，不混入训练残局。模型走子关闭根节点噪声并取访问量最高的动作。胜、和、负、截断分别计数，得分率为（胜局数 + 0.5 × 和局数 + 0.5 × 截断局数）/ 总局数。截断以 PGN 的 `*` 标记。大量截断会把得分率拉向 50%，请结合实际胜局数判断。这不是 Elo 估计。固定开局适合对比实验，调参后请更换种子做最终测试。

Let $W,D,L,C$ be wins, rule draws, losses and unfinished games from the candidate's perspective. With $K$ opening pairs and $n=2K=W+D+L+C$,

记待测模型的胜、规则和棋、负和截断局数为 $W,D,L,C$。开局组数为 $K$，总局数为 $n=2K=W+D+L+C$。

$$
\mathrm{WinRate}=\frac{W}{n},\qquad
\mathrm{Score}=\frac{W+0.5(D+C)}{n},\qquad
\mathrm{CapRate}=\frac{C}{n}.
$$

For example, 8 wins, 4 draws, 2 losses and 6 caps in 20 games yield 40% wins, a 65% score and 30% caps. If every game is capped, the score is still 50%. Inspect counts before interpreting the score.

例如 20 局中胜 8、和 4、负 2、截断 6，胜率为 40%，得分率为 65%，截断率为 30%。即使所有棋局都被截断，得分率仍有 50%。评估的半分约定只用于汇总成绩，不会回写成训练标签。

### Static replay | 离线棋局回放

**Publish just the report directory / 只发布评估导出目录**

- `index.html` contains all replay data and charts. Open it locally without a server. / 数据已内嵌，可离线双击打开。
- `games.pgn` is the downloadable game record. / 网页下载棋谱时需要这个同目录文件。
- `results.json` is the machine-readable evaluation. / 供独立统计分析使用。

To preview a copied report locally / 把报告复制到本地后也可预览。

```bash
python -m http.server 8080 --bind 127.0.0.1 --directory runs/first/vs-first
```

Only the generated report is needed for static hosting. Keep training files private. The source template `web/index.html` is empty until exported. The repository ignores `runs/`, weights and PGN files by default. When publishing via Git, explicitly include the exported PGN in your static directory so the download link works.

不要把项目根目录或整个实验目录作为网页发布目录。网页不提供训练按钮、推理接口或文件上传。模板没有演示成绩。要更新网页，请将新模型评估到新目录，再替换静态站点的三个文件。


### Policy arena | 直接策略评估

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

```bash
python play.py --model runs/first/weights.pt --human-color white --temperature 0
```

`play.py` uses the policy head directly for both architectures. Only `evaluate_az.py` runs the search arena, which expects v0.5 search weights. Load only trusted checkpoints.

`play.py` 对两种网络都直接读取策略头。要评估树搜索后的表现，请用 `evaluate_az.py` 并传入 v0.5 搜索权重。只加载可信来源的检查点。

## 6. Configuration and Outputs | 配置与输出

### Search training | 搜索训练与断点恢复

```bash
python train_az.py --help
python evaluate_az.py --help
```

Continue the same experiment in the background on Linux / Linux 后台续训到总计 50 轮。

```bash
nohup python -u train_az.py --device cuda --out runs/first --resume \
  --iterations 50 > first-resume.log 2>&1 &
tail -f first-resume.log
```

The run directory must be new for initial training. Use durable storage. One process writes each run directory. Resume from the last **completed** iteration with the original settings. Changing the device, CPU thread count or target total is supported. Starting a different experiment requires a new directory. A crash before the first checkpoint requires a fresh directory.

请使用持久化存储，每个实验目录只运行一个训练进程。每轮完成后原子替换完整检查点，恢复时未完成的一轮会重跑。第一轮尚未写出检查点就中断时，换新目录重新启动。续训使用原超参数，`--iterations` 指累计目标轮数。跨硬件和 PyTorch 版本的结果可能有差异。

| Option / 参数 | Default / 默认 | Meaning / 用途 |
|---|---:|---|
| `--games` | 16 | Self-play games per iteration / 每轮自我对弈局数 |
| `--parallel` | 8 | Concurrent games per inference batch / 共同推理的对局数上限 |
| `--simulations` | 48 | PUCT simulations per move / 每步模拟次数 |
| `--cpuct` | 1.5 | Search exploration weight / 搜索探索强度 |
| `--start` | mixed | standard, mixed, endgame / 标准开局、混合、残局 |
| `--endgame-prob` | 0.25 | Endgame fraction in mixed mode / 混合训练的残局抽样概率 |
| `--explore-plies` | 24 | Sample from visits before switching to argmax / 前若干半步按访问频率采样 |
| `--max-plies` | 256 | One ply is a move by one side / 单局半步上限 |
| `--channels`, `--blocks` | 64, 4 | Residual trunk width and depth / 残差网络宽度与块数 |
| `--capacity` | 30000 | Maximum replay positions / 经验池局面数上限 |
| `--updates`, `--batch` | 32, 128 | Gradient steps per round and batch size / 每轮更新次数与批大小 |
| `--lr`, `--seed` | 0.001, 42 | AdamW learning rate and seed / 学习率与随机种子 |
| `--snapshot-every` | 5 | Keep first and periodic weights / 第 1 轮及定期权重快照 |

The GPU serves batched neural inference and learning. Python manages the chess trees on CPU in a single process. Search cost can dominate. Increase parallel games gradually up to the game count if GPU utilization is low. Reduce simulations for faster diagnostics. Use a new output directory for each configuration.

GPU 负责网络推理与更新，CPU 负责棋规和树搜索。此版为单进程单设备，未实现多卡分布式训练。可先调大并行局数观察吞吐量，注意并行数不会超过每轮局数。诊断时可以减少模拟次数。训练输出不包含外部棋谱或预训练权重。


| Output 文件 | Contents 内容 |
|---|---|
| `config.json` | Training settings / 训练参数 |
| `history.json` | Per-iteration positions, buffer size, starts, endings, losses and seconds / 逐轮局面数、经验池容量占用、开局、终局、损失和耗时 |
| `latest.pt` | Resume state including model, AdamW, replay, history and random states / 续训状态 |
| `weights.pt` | Latest model, settings and history for evaluation / 当前评估权重、配置与历史 |
| `iter_00001.pt`, `iter_00005.pt`, … | First and periodic snapshots / 第一轮及周期快照 |

The iteration timer covers self-play and updates, excluding checkpoint writes. The replay buffer holds positions, while the PPO opponent pool holds frozen networks. The two training paths use different model architectures and checkpoint formats.

每轮计时包含自我对弈与梯度更新，未计入保存检查点的耗时。搜索训练的经验池保存局面，PPO 的对手池保存冻结网络。两条路线的网络结构和检查点格式不同，无法跨路线续训。

### PPO and REINFORCE | 策略梯度训练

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
  rules.py       Starting positions and results / 开局与终局判定
  search.py      Batched PUCT / 多局树搜索
  az.py          SearchNet, replay and losses / 残差网络、回放与损失
  matches.py     Self-play and paired matches / 自我对弈与换色评估
  report.py      Static report export / 静态报告导出
  encoding.py    Board tensor, action IDs / 状态与行动编码
  model.py       PyTorch policy and value network / 神经网络
  game.py        Standard rules, rollouts, PGN / 棋规、棋局与棋谱
  learn.py       PPO and REINFORCE updates / 策略更新
  checkpoint.py  Weight checkpoints / 模型保存加载
train_az.py      Search-guided training / 搜索引导训练
evaluate_az.py   Search arena and export / 搜索评估与导出
web/index.html   Offline viewer template / 离线回放模板
smoke.sh         Bash integration test / 端到端测试
train.py         Self-play training / 自我对弈训练
arena.py         Model comparison / 模型竞技场
play.py          Human play / 人机对弈
plot.py          Experiment plots / 实验绘图
tests/           Standard-chess and learning tests / 自动化测试
mini/            Legacy v0.3 miniature benchmark source / v0.3 旧版源码
evaluate.py      Legacy 4×4 model evaluation / 旧版 4×4 模型评估
docs/
  README-v0.4.md Previous release documentation / v0.4 说明
legacy/
  browser/       Standalone browser demo / 早期浏览器试玩版
  example_results/  Archived 4×4 experiments / 早期 4×4 实验结果
```

Run the browser demo from `legacy/browser/` with `npm run dev`. Run the Python commands above from the repository root.

早期试玩版请在 `legacy/browser/` 中执行 `npm run dev`。上文的 Python 命令仍在仓库根目录执行。
