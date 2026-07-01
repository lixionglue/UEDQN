"""
QR-DQN: Distributional RL with Quantile Regression.
QR-DQN：基于分位数回归的分布型强化学习。

Reference: Dabney et al., "Distributional Reinforcement Learning with Quantile Regression".

Extends DQN by replacing scalar Q(s,a) with a quantile distribution over N quantiles.
将标量 Q(s,a) 替换为 N 个分位点上的分位数分布。

Key differences from DQN / 与 DQN 的关键区别:
- Network output: n_actions × n_quantiles (not n_actions scalars)
  网络输出：n_actions × n_quantiles（而非 n_actions 个标量）
- Loss: quantile Huber loss / 分位数 Huber 损失
- predict(): argmax of mean quantiles / 分位数均值的 argmax
"""

import torch
import torch.optim as optim

from agents.dqn import DQN
from agents.common.utils import quantile_huber_loss


class QRDQN(DQN):
    """Distributional DQN with quantile regression. / 分位数回归分布型 DQN。

    The Q-network outputs N quantile values per action.  The expected Q is
    the mean across quantiles.  Training uses the quantile Huber loss which
    penalises each quantile asymmetrically based on its target τ.
    Q 网络为每个动作输出 N 个分位点值。期望 Q 是分位点的均值。
    训练使用分位数 Huber 损失，根据目标 τ 对每个分位点进行非对称惩罚。
    """

    def __init__(
        self,
        env,
        network,
        gamma=0.99,
        replay_start_size=50000,
        replay_buffer_size=1000000,
        n_quantiles=50,                     # number of quantile points / 分位点数量
        kappa=1,                            # Huber loss smoothing / Huber 损失平滑参数
        weight_scale=3,                     # orthogonal init gain / 正交初始化增益
        update_target_frequency=10000,
        minibatch_size=32,
        update_frequency=1,
        learning_rate=1e-3,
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
        self.n_quantiles = n_quantiles
        self.kappa = kappa
        self._weight_scale = weight_scale

        super().__init__(
            env, network,
            gamma=gamma, replay_start_size=replay_start_size,
            replay_buffer_size=replay_buffer_size,
            update_target_frequency=update_target_frequency,
            minibatch_size=minibatch_size, update_frequency=update_frequency,
            learning_rate=learning_rate, seed=seed, adam_epsilon=adam_epsilon,
            initial_exploration_rate=initial_exploration_rate,
            final_exploration_rate=final_exploration_rate,
            final_exploration_step=final_exploration_step,
            logging=logging, log_folder_details=log_folder_details,
            save_period=save_period, notes=notes, render=render,
        )

        # Override DQN's Huber/MSE loss with quantile Huber loss
        # 覆盖 DQN 的 Huber/MSE 损失为分位数 Huber 损失
        self._loss_fn = quantile_huber_loss

        self.train_parameters.update({
            'n_quantiles': n_quantiles, 'kappa': kappa,
            'weight_scale': self._weight_scale,
        })

    def _init_network(self, network_cls):
        """Output dim = n_actions × n_quantiles. / 输出维度 = 动作数 × 分位数数。"""
        n_outputs = self.env.action_space.n * self.n_quantiles
        # Main network uses scaled init; target uses default / 主网络用缩放初始化，目标网络用默认
        self.network = network_cls(self.env.observation_space, n_outputs, weight_scale=self._weight_scale).to(self.device)
        self.target_network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate, eps=self.adam_epsilon)

    def train_step(self, transitions):
        """Quantile TD-learning step. / 分位数时序差分学习。

        1. Compute TD-target quantiles for the best action.
           计算最优动作的分位数 TD 目标。
        2. Gather predicted quantiles for the taken action.
           收集所执行动作的预测分位数。
        3. Compute quantile Huber loss.
           计算分位数 Huber 损失。
        """
        states, actions, rewards, states_next, dones = transitions

        # --- TD target quantiles / TD 目标分位数 ---
        with torch.no_grad():
            target = self.target_network(states_next.float())
            target = target.view(self.minibatch_size, self.env.action_space.n, self.n_quantiles)

        # Best action = argmax of mean quantiles / 最优动作 = 分位数均值的 argmax
        best_action_idx = torch.mean(target, dim=2).max(1, True)[1].unsqueeze(2)
        q_value_target = target.gather(1, best_action_idx.repeat(1, 1, self.n_quantiles))

        rewards = rewards.unsqueeze(2).repeat(1, 1, self.n_quantiles)
        dones = dones.unsqueeze(2).repeat(1, 1, self.n_quantiles)
        td_target = rewards + (1 - dones) * self.gamma * q_value_target

        # --- Predicted quantiles for taken action / 所执行动作的预测分位数 ---
        outputs = self.network(states.float())
        outputs = outputs.view(self.minibatch_size, self.env.action_space.n, self.n_quantiles)
        actions = actions.unsqueeze(2).repeat(1, 1, self.n_quantiles)
        q_value = outputs.gather(1, actions)

        loss = self._loss_fn(q_value.squeeze(), td_target.squeeze(), self.device, kappa=self.kappa)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def predict(self, state):
        """Argmax over mean quantiles. / 分位数均值的 argmax。"""
        net = self.network(state).view(self.env.action_space.n, self.n_quantiles)
        return torch.mean(net, dim=1).argmax().item()

    @torch.no_grad()
    def get_max_q(self, state):
        """Max over actions of mean quantiles. / 各动作分位数均值的最大值。"""
        net = self.network(state).view(self.env.action_space.n, self.n_quantiles)
        return torch.mean(net, dim=1).max().item()

    @torch.no_grad()
    def get_q(self, state):
        """Return mean quantile values for all actions. / 返回所有动作的分位数均值。"""
        net = self.network(state).view(self.env.action_space.n, self.n_quantiles)
        return torch.mean(net, dim=1)
