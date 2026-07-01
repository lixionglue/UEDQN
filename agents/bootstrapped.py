"""
Bootstrapped DQN: Ensemble of Q-value heads with shared feature extraction.
Bootstrap DQN：共享特征提取的多头 Q 值集成。

Reference: Osband et al., "Deep Exploration via Bootstrapped DQN".

Each head sees a different bootstrap sample of the data (via independent
random initialisation and shared replay buffer).  At evaluation time, heads
vote on the best action by majority rule.
每个头部通过独立的随机初始化和共享的回放缓冲区看到不同的 Bootstrap 数据子集。
评估时，所有头部通过多数表决选择最优动作。

Network architecture / 网络架构:
- Shared CNN feature extractor / 共享的 CNN 特征提取器
- n_heads independent output heads (implemented via grouped Conv1d)
  n_heads 个独立的输出分支（通过分组 Conv1d 实现）
"""

import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from agents.base import BaseAgent


class BootstrappedDQN(BaseAgent):
    """Bootstrapped DQN with n_heads independent Q-functions.
    具有 n_heads 个独立 Q 函数的 Bootstrap DQN。

    Each episode randomly selects one head for exploration.  Evaluation uses
    majority vote across all heads.
    每个 episode 随机选择一个头部进行探索。评估时所有头部多数表决。
    """

    def __init__(
        self,
        env,
        network,
        gamma=0.99,
        replay_start_size=50000,
        replay_buffer_size=1000000,
        n_heads=10,                         # number of bootstrap heads / Bootstrap 头部数量
        update_target_frequency=10000,
        minibatch_size=32,
        update_frequency=1,
        learning_rate=1e-3,
        loss="huber",
        seed=None,
        adam_epsilon=1e-8,
        initial_exploration_rate=1,
        final_exploration_rate=0.1,
        final_exploration_step=1000000,
        logging=False,
        log_folder_details=None,
        save_period=250000,
        notes=None,
        render=False,
    ):
        if callable(loss):
            self._loss_fn = loss
        else:
            try:
                self._loss_fn = {'huber': F.smooth_l1_loss, 'mse': F.mse_loss}[loss]
            except KeyError:
                raise ValueError("loss must be 'huber', 'mse' or a callable")

        self.n_heads = n_heads
        self.initial_exploration_rate = initial_exploration_rate
        self.final_exploration_rate = final_exploration_rate
        self.final_exploration_step = final_exploration_step

        super().__init__(
            env, network,
            gamma=gamma, replay_start_size=replay_start_size,
            replay_buffer_size=replay_buffer_size,
            update_target_frequency=update_target_frequency,
            minibatch_size=minibatch_size, update_frequency=update_frequency,
            learning_rate=learning_rate, seed=seed, adam_epsilon=adam_epsilon,
            logging=logging, log_folder_details=log_folder_details,
            save_period=save_period, notes=notes, render=render,
        )

        self.epsilon = self.initial_exploration_rate
        self.current_head = None            # active head for this episode / 当前 episode 的活跃头部
        self._init_network(network)

        self.train_parameters = {
            'Notes': notes, 'env': str(env), 'network': str(self.network),
            'replay_start_size': replay_start_size, 'replay_buffer_size': replay_buffer_size,
            'gamma': gamma, 'n_heads': n_heads,
            'update_target_frequency': update_target_frequency,
            'minibatch_size': minibatch_size, 'learning_rate': learning_rate,
            'update_frequency': update_frequency,
            'initial_exploration_rate': initial_exploration_rate,
            'final_exploration_rate': final_exploration_rate,
            'weight_scale': self.network.weight_scale,
            'final_exploration_step': final_exploration_step,
            'adam_epsilon': adam_epsilon, 'loss': loss, 'seed': self.seed,
        }

    def _init_network(self, network_cls):
        """Build multi-head Q-network. / 构建多头 Q 网络。

        Output shape: (batch, n_heads, n_actions). / 输出形状：(batch, n_heads, n_actions)。
        Uses grouped Conv1d so each head has independent parameters.
        使用分组 Conv1d 使得每个头部有独立参数。
        """
        n_outputs = self.env.action_space.n
        self.network = network_cls(self.env.observation_space, n_outputs, self.n_heads).to(self.device)
        self.target_network = network_cls(self.env.observation_space, n_outputs, self.n_heads).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate, eps=self.adam_epsilon)

    # ==================================================================
    # Hooks / 钩子
    # ==================================================================

    def _pre_step(self, timestep):
        """Linear epsilon decay (same as DQN). / 线性 ε 衰减（同 DQN）。"""
        self.update_epsilon(timestep)

    def _on_episode_start(self, state):
        """Randomly select the active head for this episode.
        随机选择当前 episode 的活跃头部。"""
        self.current_head = np.random.randint(self.n_heads)
        if self.logging:
            self.logger.add_scalar('Acting_Head', self.current_head, self.timestep)
            # Log Q-value at episode start for monitoring / 记录 episode 起始 Q 值用于监控
            self.logger.add_scalar('Q_at_start', self.get_max_q(state.to(self.device).float()), self.timestep)

    def _update_auxiliary_networks(self, timestep):
        """Sync target network (same as DQN). / 同步目标网络（同 DQN）。"""
        if timestep % self.update_target_frequency == 0:
            self.target_network.load_state_dict(self.network.state_dict())

    # ==================================================================
    # Core RL / 核心强化学习
    # ==================================================================

    def train_step(self, transitions):
        """Multi-head TD-learning step. / 多头时序差分学习。

        Each head computes its own TD target and loss independently.
        每个头部独立计算自己的 TD 目标和损失。

        Output shape: (batch, n_heads, n_actions). / 输出形状：(batch, n_heads, n_actions)。
        """
        states, actions, rewards, states_next, dones = transitions

        # TD target per head / 每个头部的 TD 目标
        with torch.no_grad():
            targets = self.target_network(states_next.float())         # (B, n_heads, n_actions)
            q_value_target = targets.max(2, True)[0]                   # (B, n_heads, 1)

        td_target = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.gamma * q_value_target

        output = self.network(states.float())                          # (B, n_heads, n_actions)
        q_value = output.gather(2, actions.unsqueeze(1).repeat(1, self.n_heads, 1))

        loss = self._loss_fn(q_value, td_target, reduction='mean')

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def act(self, state, is_training_ready=True):
        """ε-greedy using the current head. / 基于当前头部的 ε-greedy。"""
        if is_training_ready and random.uniform(0, 1) >= self.epsilon:
            return self.predict(state)                                  # greedy / 贪心
        return np.random.randint(0, self.env.action_space.n)            # random / 随机

    @torch.no_grad()
    def predict(self, state, train=True):
        """Action selection. / 动作选择。

        - ``train=True``:  use current head's argmax / 使用当前头部的 argmax
        - ``train=False``: majority vote across all heads / 所有头部多数表决
        """
        out = self.network(state).squeeze()                             # (n_heads, n_actions) or (B, ...)
        if train:
            return out[self.current_head, :].argmax().item()            # single head / 单头部
        else:
            actions, counts = torch.unique(out.argmax(1), return_counts=True)
            return actions[counts.argmax().item()].item()               # majority vote / 多数表决

    @torch.no_grad()
    def get_max_q(self, state):
        """Max Q across all heads and actions. / 所有头部和动作的最大 Q 值。"""
        return self.network(state).max().item()

    # ==================================================================
    # Epsilon decay / ε 衰减
    # ==================================================================

    def update_epsilon(self, timestep):
        """Linear decay ε = max(ε_final, ε_init - (ε_init-ε_final)·t/T).
        线性衰减。"""
        eps = self.initial_exploration_rate - (
            self.initial_exploration_rate - self.final_exploration_rate
        ) * (timestep / self.final_exploration_step)
        self.epsilon = max(eps, self.final_exploration_rate)
