# ChessLab Mini (v0.3 legacy)

The previous 4 × 4 benchmark remains available here: Random, tabular Q-Learning, SARSA, NumPy DQN, Double DQN, and PPO. This legacy benchmark does **not** train on standard chess.

此目录保留 v0.3 的 4 × 4 简化残局基准实验源码：随机策略、Q-Learning、SARSA、NumPy DQN、Double DQN 和 PPO。其环境与 v0.4 的标准国际象棋独立。旧版权重与实验结果见原先的 v0.3 压缩包。

```bash
cd mini
python -m pip install -r requirements.txt
python train.py --algo all --episodes 2000 --seeds 42 43 --eval-every 250 --eval-games 200 --output runs/benchmark
python plot.py runs/benchmark
python -m unittest discover -s tests -v
```
