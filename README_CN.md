# UEDQN：基于目标网络的深度强化学习高效不确定性估计

ICIP 录用论文 **"Time-efficient Uncertainty Estimation Based on Target Networks in Deep Reinforcement Learning"**（基于目标网络的深度强化学习高效不确定性估计）的代码实现。

## 概述

本文提出 **UEDQN（Uncertainty-Estimate DQN）**，一种面向深度强化学习的高效不确定性估计方法。该方法分别量化**偶然不确定性**（环境固有随机性）和**认知不确定性**（模型认知不足），并通过 Thompson 采样利用两者指导探索。核心创新在于：利用 DQN 中已有的**周期性更新的目标网络**来估计认知不确定性，无需像 UA-DQN 那样训练额外的辅助网络，也无需像 Bootstrapped DQN 那样维护多分支集成。

## 实现的智能体

| 智能体 | 探索策略 | 不确定性估计 | 说明 |
|--------|---------|-------------|------|
| **DQN** | ε-greedy | 无 | 标准深度 Q 网络（基线） |
| **QR-DQN** | ε-greedy | 偶然（隐式） | 基于分位数回归的分布型 RL |
| **Bootstrapped DQN** | ε-greedy | 认知（集成） | Bootstrap 多头集成 |
| **UA-DQN** | Thompson | 两者（锚定正则化） | 协同训练两个后验网络 + 锚定损失 |
| **UEDQN**（本文） | Thompson | 两者（目标网络） | 利用周期性更新的目标网络 — 无需额外训练 |

UEDQN 通过两个目标网络输出的协方差估计偶然不确定性，通过两者的均方差估计认知不确定性，对应论文公式 (10) 的分解。

## 项目结构

```
Uncertainty/
├── agents/                          # 所有智能体实现
│   ├── base.py                      # BaseAgent 抽象基类（模板方法 + 8 个钩子）
│   ├── dqn.py                       # DQN
│   ├── qrdqn.py                     # QR-DQN
│   ├── bootstrapped.py              # Bootstrapped DQN
│   ├── uedqn.py                     # UncertaintyAgent + UEDQN（含 UEDQN2 变体）
│   ├── uadqn.py                     # UA-DQN
│   └── common/                      # 共享基础设施
│       ├── replay_buffer.py         # 经验回放缓冲区
│       ├── logger.py                # 指标日志与绘图
│       ├── utils.py                 # 随机种子、分位数 Huber 损失、GPU 选择
│       └── networks/                # 神经网络架构
│           ├── cnn_minatar.py       # MinAtar CNN（标准版 + 多头版）
│           └── mlp.py               # 网格世界 / Cartpole MLP
├── environments/
│   └── minatar_wrappers.py          # MinAtar Gym 风格包装器
├── scripts/                         # 入口脚本
│   ├── train.py                     # 统一训练入口
│   └── eval.py                      # 统一评估与绘图（5 个子命令）
├── results/                         # 训练输出
├── backup_original/                 # 原始代码备份
└── requirements.txt
```

## 类继承层次

```
BaseAgent                         # 模板方法 learn()，含 8 个可覆写的钩子
├── DQN                           # ε-greedy，标量 Q 值
│   └── QRDQN                     # 分位数分布，分位数 Huber 损失
│       └── UncertaintyAgent      # 共享的 Thompson 采样 + 双不确定性估计
│           ├── UEDQN             # 基于目标网络（sigma_mode="parallel"|"staggered"）
│           └── UADQN             # 基于锚定（后验网络 + 锚定损失）
└── BootstrappedDQN               # 多头集成，多数投票
```

**关于 UEDQN2**：代码中包含 `UEDQN2` 变体（通过 `sigma_mode="staggered"` 启用），两个目标网络以交错方式更新。这是代码层面的消融实验，论文中未单独报告。

## 关键超参数

| 参数 | 论文搜索范围 | 默认值 | 说明 |
|------|------------|--------|------|
| `update_sigma_frequency` | {250, 500, 1000, 2500, 5000, 10000} | 250 | 目标网络更新间隔 |
| `aleatoric_factor` | {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} | 0.6 | 偶然不确定性风险规避系数 |
| `epistemic_factor` | — | 0.2 | 认知不确定性探索系数 |
| `n_quantiles` | — | 50 | 分位数数量 |
| `kappa` | — | 0 | Huber 损失平滑参数（0 即不平滑） |

## 环境安装

```bash
conda create -n Un python=3.8
conda activate Un
pip install -r requirements.txt
conda install -c conda-forge box2d-py atari_py
```

## 使用方式

### 训练

```bash
# 在单个游戏上训练 UEDQN
python -m scripts.train --agent uedqn --game seaquest

# 在所有游戏上训练所有智能体（各 10 个随机种子，与论文设置一致）
python -m scripts.train --agent all --game all --n_seeds 10

# 消融实验：交错目标网络更新
python -m scripts.train --agent uedqn2 --game asterix
```

### 评估

```bash
# 学习曲线（论文 Fig. 1）
python -m scripts.eval learning-curve --game all

# 最佳模型评估（论文 Table I）
python -m scripts.eval best-model --game seaquest --n_episodes 50

# 分数-墙钟时间曲线（论文 Fig. 2）
python -m scripts.eval time-curve --game asterix

# 目标网络更新间隔调参（论文 Fig. 3）
python -m scripts.eval tune-sweep --param sigma_freq --game breakout

# 偶然不确定性系数调参（论文 Fig. 4）
python -m scripts.eval tune-sweep --param aleatoric_factor --game breakout

# 推理耗时统计（论文 Table II）
python -m scripts.eval reasoning-time --game all
```

### Python API

```python
from agents import DQN, QRDQN, UEDQN, UADQN, BootstrappedDQN
from agents.common.networks import CNNMinAtar
from environments.minatar_wrappers import MinatarWrapper
from minatar import Environment

env = MinatarWrapper(Environment("seaquest"))
agent = UEDQN(env, CNNMinAtar,
    n_quantiles=50, noise_scale=1,
    epistemic_factor=0.2, aleatoric_factor=0.6,
    kappa=0, replay_start_size=5000, replay_buffer_size=100000,
    gamma=0.99, update_target_frequency=1000,
    update_sigma_frequency=250, minibatch_size=32,
    learning_rate=1e-4, update_frequency=1,
    logging=True, log_folder_details="seaquest-UEDQN",
    save_period=10000)
agent.learn(timesteps=5_000_000, verbose=True)
```

## 依赖

- Python 3.8+
- PyTorch 2.4+
- MinAtar 1.0+
- 完整列表见 [requirements.txt](requirements.txt)

## 引用

Li X., Wang Y., Sun L., Chen Y. "Time-efficient Uncertainty Estimation Based on Target Networks in Deep Reinforcement Learning." ICIP, accepted.
