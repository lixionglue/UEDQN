"""
UA-DQN: Uncertainty-Aware DQN (anchor-based baseline).
UA-DQN：不确定性感知 DQN（基于锚定的基线方法）。

Reference: Clements et al., "Estimating Risk and Uncertainty in Deep Reinforcement Learning".

Unlike UEDQN, this method CO-TRAINS two posterior networks with an anchor
regularisation term that penalises deviation from their initial random weights.
The anchor loss keeps the posteriors from collapsing to the same solution,
enabling uncertainty estimation from their disagreement.
与 UEDQN 不同，本方法协同训练两个后验网络，并通过锚定正则化惩罚其偏离初始随机权重的程度。
锚定损失防止两个后验网络收敛到同一点，从而通过其分歧估计不确定性。

Trade-off / 权衡: better uncertainty estimates than UEDQN, but ~2× training time.
"""

import numpy as np
import torch
import torch.optim as optim

from agents.uedqn import UncertaintyAgent
from agents.common.utils import quantile_huber_loss


class UADQN(UncertaintyAgent):
    """UA-DQN with anchor-regularised posterior networks.
    使用锚定正则化后验网络的 UA-DQN。

    Architecture / 架构:
    - Main Q-network / 主 Q 网络 (same as QRDQN) /（同 QRDQN）
    - Two posterior networks (posterior1, posterior2) / 两个后验网络
    - Anchor weights: saved copies of initial posterior weights
      锚定权重：后验网络初始权重的副本
    - Anchor loss: L2 penalty towards anchor weights / 锚定损失：向锚定权重的 L2 惩罚
    """

    def __init__(
        self,
        env, network,
        gamma=0.99, replay_start_size=50000, replay_buffer_size=1000000,
        n_quantiles=50, kappa=1, weight_scale=3, noise_scale=0.1,
        epistemic_factor=1, aleatoric_factor=1,
        update_target_frequency=10000, minibatch_size=32, update_frequency=1,
        learning_rate=1e-3, seed=None, adam_epsilon=1e-8,
        biased_aleatoric=False,
        logging=False, log_folder_details=None, save_period=250000,
        notes=None, render=False,
    ):
        self._weight_scale = weight_scale

        super().__init__(
            env, network,
            gamma=gamma, replay_start_size=replay_start_size,
            replay_buffer_size=replay_buffer_size,
            n_quantiles=n_quantiles, kappa=kappa, noise_scale=noise_scale,
            epistemic_factor=epistemic_factor, aleatoric_factor=aleatoric_factor,
            update_target_frequency=update_target_frequency,
            minibatch_size=minibatch_size, update_frequency=update_frequency,
            learning_rate=learning_rate, seed=seed, adam_epsilon=adam_epsilon,
            biased_aleatoric=biased_aleatoric,
            logging=logging, log_folder_details=log_folder_details,
            save_period=save_period, notes=notes, render=render,
        )

        self.train_parameters['weight_scale'] = weight_scale

    def _init_network(self, network_cls):
        """Create main network + two posterior networks with anchor weights.
        创建主网络 + 两个后验网络及其锚定权重。
        """
        n_outputs = self.env.action_space.n * self.n_quantiles

        # Main Q-network / 主 Q 网络
        self.network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())

        # Posterior networks with scaled initialisation / 缩放初始化的后验网络
        # weight_scale > 1 ensures the two posteriors start far apart
        # weight_scale > 1 确保两个后验网络初始权重相距较远
        self.posterior1 = network_cls(self.env.observation_space, n_outputs, weight_scale=self._weight_scale).to(self.device)
        self.posterior2 = network_cls(self.env.observation_space, n_outputs, weight_scale=self._weight_scale).to(self.device)

        # Save initial weights as anchors / 保存初始权重作为锚点
        self.anchor1 = [p.data.clone() for p in self.posterior1.parameters()]
        self.anchor2 = [p.data.clone() for p in self.posterior2.parameters()]

        # Prior scale: empirical std of initial weights / 先验标准差：初始权重的经验标准差
        with torch.no_grad():
            std_list = [torch.std(p) for p in self.posterior1.parameters()]
        self.prior_scale = torch.stack(std_list).mean().item()

        # Optimiser trains all three networks / 优化器训练全部三个网络
        params = (list(self.network.parameters()) +
                  list(self.posterior1.parameters()) +
                  list(self.posterior2.parameters()))
        self.optimizer = optim.Adam(params, lr=self.learning_rate, eps=self.adam_epsilon)

    def _get_auxiliary_networks(self, state):
        """Return posterior1 and posterior2 outputs for uncertainty estimation.
        返回两个后验网络的输出用于不确定性估计。"""
        return (
            self.posterior1(state).view(self.env.action_space.n, self.n_quantiles),
            self.posterior2(state).view(self.env.action_space.n, self.n_quantiles),
        )

    # ==================================================================
    # Training — includes posterior and anchor losses
    # 训练 — 包含后验损失和锚定损失
    # ==================================================================

    def train_step(self, transitions):
        """One gradient step with main loss + posterior losses + anchor loss.
        一步梯度更新：主损失 + 两个后验损失 + 锚定损失。

        Total loss = QuantileHuber(main) + QuantileHuber(p1) + QuantileHuber(p2) + λ·anchor
        总损失 = 分位数Huber(主) + 分位数Huber(p1) + 分位数Huber(p2) + λ·锚定
        """
        states, actions, rewards, states_next, dones = transitions

        # --- Quantile TD target (identical to QRDQN) / 分位数 TD 目标（与 QRDQN 相同）---
        with torch.no_grad():
            target = self.target_network(states_next.float())
            target = target.view(self.minibatch_size, self.env.action_space.n, self.n_quantiles)

        best_action_idx = torch.mean(target, dim=2).max(1, True)[1].unsqueeze(2)
        q_value_target = target.gather(1, best_action_idx.repeat(1, 1, self.n_quantiles))

        rewards = rewards.unsqueeze(2).repeat(1, 1, self.n_quantiles)
        dones = dones.unsqueeze(2).repeat(1, 1, self.n_quantiles)
        td_target = rewards + (1 - dones) * self.gamma * q_value_target

        actions_expanded = actions.unsqueeze(2).repeat(1, 1, self.n_quantiles)

        # --- Main network loss / 主网络损失 ---
        outputs = self.network(states.float())
        outputs = outputs.view(self.minibatch_size, self.env.action_space.n, self.n_quantiles)
        q_value = outputs.gather(1, actions_expanded)
        loss = self._loss_fn(q_value.squeeze(), td_target.squeeze(), self.device, kappa=self.kappa)

        # --- Posterior network losses / 后验网络损失 ---
        p1 = self.posterior1(states.float())
        p1 = p1.view(self.minibatch_size, self.env.action_space.n, self.n_quantiles)
        p1 = p1.gather(1, actions_expanded)
        loss += self._loss_fn(p1.squeeze(), td_target.squeeze(), self.device, kappa=self.kappa)

        p2 = self.posterior2(states.float())
        p2 = p2.view(self.minibatch_size, self.env.action_space.n, self.n_quantiles)
        p2 = p2.gather(1, actions_expanded)
        loss += self._loss_fn(p2.squeeze(), td_target.squeeze(), self.device, kappa=self.kappa)

        # --- Anchor regularisation / 锚定正则化 ---
        # Penalises posterior deviation from initial random weights
        # 惩罚后验网络偏离初始随机权重的程度
        anchor_loss = self._calc_anchor_loss()
        loss += anchor_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._last_anchor_loss = anchor_loss.item()     # stored for logging / 存储用于日志
        return loss.item()

    def _calc_anchor_loss(self):
        """L2 distance to anchors, scaled by noise & prior.
        L2 距离到锚点，按噪声和先验缩放。

        anchor_loss = noise_scale² · Σ‖θ_posterior - θ_anchor‖² / (prior_scale² · n_data)
        """
        diff1 = sum(torch.sum((p - a) ** 2) for p, a in zip(self.posterior1.parameters(), self.anchor1))
        diff2 = sum(torch.sum((p - a) ** 2) for p, a in zip(self.posterior2.parameters(), self.anchor2))

        n_data = np.min([self.timestep, self.replay_buffer_size])
        return self.noise_scale ** 2 * (diff1 + diff2) / (self.prior_scale ** 2 * n_data)

    # ==================================================================
    # Hooks / 钩子
    # ==================================================================

    def _log_train_loss(self, loss, timestep):
        """Log total loss and anchor loss separately. / 分别记录总损失和锚定损失。"""
        if self.logging and timestep < 50000:
            self.logger.add_scalar('Loss', loss, timestep)
            if hasattr(self, '_last_anchor_loss'):
                self.logger.add_scalar('Anchor Loss', self._last_anchor_loss, timestep)

    # ==================================================================
    # Persistence — saves all three networks / 持久化 — 保存全部三个网络
    # ==================================================================

    def save(self, timestep=None):
        if not self.logging:
            return
        suffix = f"_{timestep}" if timestep is not None else ""
        base = self.logger.log_folder
        torch.save(self.network.state_dict(), f"{base}/network{suffix}.pth")
        torch.save(self.posterior1.state_dict(), f"{base}/network_posterior1{suffix}.pth")
        torch.save(self.posterior2.state_dict(), f"{base}/network_posterior2{suffix}.pth")

    def load(self, path, timestep=None):
        suffix = f"_{timestep}" if timestep is not None else ""
        self.network.load_state_dict(torch.load(f"{path}/network{suffix}.pth", map_location='cpu', weights_only=True))
        self.posterior1.load_state_dict(torch.load(f"{path}/network_posterior1{suffix}.pth", map_location='cpu', weights_only=True))
        self.posterior2.load_state_dict(torch.load(f"{path}/network_posterior2{suffix}.pth", map_location='cpu', weights_only=True))
