# UEDQN: Time-efficient Uncertainty Estimation Based on Target Networks in DRL

Code for the ICIP-accepted paper **"Time-efficient Uncertainty Estimation Based on Target Networks in Deep Reinforcement Learning"**.

## Overview

This paper proposes **UEDQN (Uncertainty-Estimate DQN)**, a time-efficient method for uncertainty estimation in deep reinforcement learning. It separately quantifies **aleatoric uncertainty** (inherent environment stochasticity) and **epistemic uncertainty** (model ignorance), then uses both to guide exploration via Thompson sampling. The key innovation is using **periodically-updated target networks** — a standard component already present in DQN — to estimate epistemic uncertainty, avoiding the need to train additional auxiliary networks (as in UADQN) or ensemble heads (as in Bootstrapped DQN).

## Agents Implemented

| Agent | Exploration | Uncertainty Estimation | Description |
|-------|------------|----------------------|-------------|
| **DQN** | ε-greedy | None | Standard Deep Q-Network (baseline) |
| **QR-DQN** | ε-greedy | Aleatoric (implicit) | Distributional RL with quantile regression |
| **Bootstrapped DQN** | ε-greedy | Epistemic (ensemble) | Bootstrap-based multi-head ensemble |
| **UA-DQN** | Thompson | Both (anchor regularization) | Co-trains two posterior networks with anchor loss |
| **UEDQN** (ours) | Thompson | Both (target network) | Uses periodically-updated target networks — no extra training |

UEDQN estimates aleatoric uncertainty from the covariance of two target network outputs, and epistemic uncertainty from their squared difference, following the decomposition in Eq. (10) of the paper.

## Project Structure

```
Uncertainty/
├── agents/                          # All agent implementations
│   ├── base.py                      # BaseAgent (template method + 8 hooks)
│   ├── dqn.py                       # DQN
│   ├── qrdqn.py                     # QR-DQN
│   ├── bootstrapped.py              # Bootstrapped DQN
│   ├── uedqn.py                     # UncertaintyAgent + UEDQN (+ UEDQN2 variant)
│   ├── uadqn.py                     # UA-DQN
│   └── common/                      # Shared infrastructure
│       ├── replay_buffer.py         # Experience replay buffer
│       ├── logger.py                # Metric logging & plotting
│       ├── utils.py                 # Seeds, quantile Huber loss, GPU selection
│       └── networks/                # Neural network architectures
│           ├── cnn_minatar.py       # CNN for MinAtar (standard + multi-head)
│           └── mlp.py               # MLP for gridworld / Cartpole
├── environments/
│   └── minatar_wrappers.py          # MinAtar Gym-like wrapper
├── scripts/                         # Entry points
│   ├── train.py                     # Unified training
│   └── eval.py                      # Unified evaluation & plotting (5 subcommands)
├── results/                         # Training output
├── backup_original/                 # Original code backup
└── requirements.txt
```

## Class Hierarchy

```
BaseAgent                         # Template method learn() with 8 hooks
├── DQN                           # ε-greedy, scalar Q-values
│   └── QRDQN                     # Quantile distribution, quantile Huber loss
│       └── UncertaintyAgent      # Shared Thompson sampling + dual uncertainty
│           ├── UEDQN             # Target-network-based (sigma_mode="parallel"|"staggered")
│           └── UADQN             # Anchor-based (posterior networks + anchor loss)
└── BootstrappedDQN               # Multi-head ensemble, majority vote
```

**Note on UEDQN2**: The code includes a `UEDQN2` variant (activated by `sigma_mode="staggered"`) where the two target networks are updated in a staggered fashion. This is a code-level ablation not separately reported in the paper.

## Key Hyperparameters

| Parameter | Paper Range | Default | Description |
|-----------|-----------|---------|-------------|
| `update_sigma_frequency` | {250, 500, 1000, 2500, 5000, 10000} | 250 | Target network update interval |
| `aleatoric_factor` | {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} | 0.6 | Aleatoric risk-aversion multiplier |
| `epistemic_factor` | — | 0.2 | Epistemic exploration multiplier |
| `n_quantiles` | — | 50 | Number of quantiles for distribution |
| `kappa` | — | 0 | Huber loss smoothing (0 = no smoothing) |

## Installation

```bash
conda create -n Un python=3.8
conda activate Un
pip install -r requirements.txt
conda install -c conda-forge box2d-py atari_py
```

## Usage

### Training

```bash
# Train UEDQN on a single game
python -m scripts.train --agent uedqn --game seaquest

# Train all agents on all games (10 seeds each, matching paper setup)
python -m scripts.train --agent all --game all --n_seeds 10

# Ablation: staggered target network update
python -m scripts.train --agent uedqn2 --game asterix
```

### Evaluation

```bash
# Learning curves (Fig. 1 in paper)
python -m scripts.eval learning-curve --game all

# Best model evaluation (Table I in paper)
python -m scripts.eval best-model --game seaquest --n_episodes 50

# Score vs wall-clock time (Fig. 2 in paper)
python -m scripts.eval time-curve --game asterix

# Update interval tuning (Fig. 3 in paper)
python -m scripts.eval tune-sweep --param sigma_freq --game breakout

# Aleatoric factor tuning (Fig. 4 in paper)
python -m scripts.eval tune-sweep --param aleatoric_factor --game breakout

# Reasoning time statistics (Table II in paper)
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

## Requirements

- Python 3.8+
- PyTorch 2.4+
- MinAtar 1.0+
- See [requirements.txt](requirements.txt) for full list

## Citation

Li X., Wang Y., Sun L., Chen Y. "Time-efficient Uncertainty Estimation Based on Target Networks in Deep Reinforcement Learning." ICIP, accepted.
