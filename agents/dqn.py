"""
Standard DQN with epsilon-greedy exploration.
标准 DQN，使用 ε-greedy 探索策略。

Reference: Mnih et al., "Human-level control through deep reinforcement learning".
"""

import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from agents.base import BaseAgent


class DQN(BaseAgent):
    """DQN with scalar Q-values and epsilon-greedy exploration.
    使用标量 Q 值和 ε-greedy 探索的 DQN。

    Hooks overridden / 覆写的钩子:
    - ``_pre_step``: epsilon decay / ε 衰减
    - ``_update_auxiliary_networks``: target network sync / 目标网络同步
    - ``_log_train_loss``: logs Huber/MSE loss / 记录损失
    """

    def __init__(
        self,
        env,
        network,
        gamma=0.99,
        replay_start_size=50000,
        replay_buffer_size=1000000,
        update_target_frequency=10000,
        minibatch_size=32,
        update_frequency=1,
        learning_rate=1e-3,
        loss="huber",                       # "huber" | "mse" | callable
        seed=None,
        adam_epsilon=1e-8,
        initial_exploration_rate=1,         # starting ε / 初始 ε
        final_exploration_rate=0.1,         # minimum ε / 最小 ε
        final_exploration_step=1000000,     # steps to reach min ε / 达到最小 ε 的步数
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
        self._init_network(network)

        # Metadata saved alongside logs / 随日志保存的元数据
        self.train_parameters = {
            'Notes': notes, 'env': str(env), 'network': str(self.network),
            'replay_start_size': replay_start_size, 'replay_buffer_size': replay_buffer_size,
            'gamma': gamma, 'update_target_frequency': update_target_frequency,
            'minibatch_size': minibatch_size, 'learning_rate': learning_rate,
            'update_frequency': update_frequency,
            'initial_exploration_rate': initial_exploration_rate,
            'final_exploration_rate': final_exploration_rate,
            'weight_scale': self.network.weight_scale,
            'final_exploration_step': final_exploration_step,
            'adam_epsilon': adam_epsilon, 'loss': loss, 'seed': self.seed,
        }

    def _init_network(self, network_cls):
        """Build main and target Q-networks. / 构建主 Q 网络和目标 Q 网络。"""
        n_outputs = self.env.action_space.n                        # scalar Q per action / 每动作一个标量 Q
        self.network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate, eps=self.adam_epsilon)

    # ==================================================================
    # Hooks / 钩子
    # ==================================================================

    def _pre_step(self, timestep):
        """Linear epsilon decay. / 线性 ε 衰减。"""
        self.update_epsilon(timestep)

    def _update_auxiliary_networks(self, timestep):
        """Periodically sync target network ← main network.
        定期将目标网络同步为当前主网络的参数。
        """
        if timestep % self.update_target_frequency == 0:
            self.target_network.load_state_dict(self.network.state_dict())

    def _log_train_loss(self, loss, timestep):
        if self.logging and timestep < 100000:
            self.logger.add_scalar('Loss', loss, timestep)

    # ==================================================================
    # Core RL / 核心强化学习
    # ==================================================================

    def train_step(self, transitions):
        """Standard DQN TD-learning step. / 标准 DQN 时序差分学习。

        loss = Huber(Q(s,a), r + γ·max_{a'} Q_target(s', a'))
        """
        states, actions, rewards, states_next, dones = transitions

        # TD target: r + γ·max Q_target(s', ·) / 时序差分目标
        with torch.no_grad():
            q_value_target = self.target_network(states_next.float()).max(1, True)[0]
        td_target = rewards + (1 - dones) * self.gamma * q_value_target

        # Current Q(s, a) / 当前 Q 值
        q_value = self.network(states.float()).gather(1, actions)

        loss = self._loss_fn(q_value, td_target, reduction='mean')

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def act(self, state, is_training_ready=True):
        """ε-greedy action selection. / ε-greedy 动作选择。"""
        if is_training_ready and random.uniform(0, 1) >= self.epsilon:
            return self.predict(state)                              # greedy / 贪心
        return np.random.randint(0, self.env.action_space.n)        # random / 随机

    @torch.no_grad()
    def predict(self, state):
        """Greedy action (argmax Q). / 贪心动作（Q 值最大）。"""
        return self.network(state).argmax().item()

    @torch.no_grad()
    def get_max_q(self, state):
        """Return max_a Q(s,a). / 返回 max_a Q(s,a)。"""
        return self.network(state).max().item()

    # ==================================================================
    # Epsilon decay / ε 衰减
    # ==================================================================

    def update_epsilon(self, timestep):
        """Linear decay: ε = max(ε_final, ε_init - (ε_init-ε_final)·t/T).
        线性衰减。
        """
        eps = self.initial_exploration_rate - (
            self.initial_exploration_rate - self.final_exploration_rate
        ) * (timestep / self.final_exploration_step)
        self.epsilon = max(eps, self.final_exploration_rate)
