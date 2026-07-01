"""
UEDQN: Uncertainty-Estimate DQN (the proposed method).
UEDQN：不确定性估计 DQN（本文提出的方法）。

Paper: "Time-efficient Uncertainty Estimation Based on Target Networks in DRL" (ICIP).

Core idea / 核心思想:
- Aleatoric uncertainty (环境偶然不确定性) ← covariance of two target network outputs
  两个目标网络输出的协方差
- Epistemic uncertainty (模型认知不确定性) ← squared difference of two target network outputs
  两个目标网络输出的均方差
- Action selection (动作选择) ← Thompson sampling over aleatoric-adjusted Q-values
  在偶然不确定性调整后的 Q 值上进行 Thompson 采样

The two target networks (σ_A, σ_B) are NOT trained — they simply receive
periodic copies of the main network's weights.  This avoids the extra
gradient computation required by UADQN's anchor-based posteriors.
两个目标网络不需要训练，只需定期从主网络复制权重，避免了 UADQN 锚定后验网络的额外梯度计算。

Variants / 变体:
- ``sigma_mode="parallel"``  (UEDQN):  σ_A every K steps, σ_B every 2K steps
- ``sigma_mode="staggered"`` (UEDQN2): σ_B lags σ_A by one period / σ_B 滞后 σ_A 一个周期
"""

import torch
import torch.nn.functional as F
import torch.optim as optim

from agents.qrdqn import QRDQN
from agents.common.utils import quantile_huber_loss


class UncertaintyAgent(QRDQN):
    """Shared base for uncertainty-aware agents that use Thompson sampling.
    使用 Thompson 采样的不确定性感知智能体的共享基类。

    Provides the common ``act()``: estimate aleatoric & epistemic uncertainty,
    adjust Q-values, then sample from a multivariate Gaussian.
    提供公共的 act()：估计偶然和认知不确定性，调整 Q 值，从多元高斯分布采样。
    """

    def __init__(
        self,
        env, network,
        gamma=0.99, replay_start_size=50000, replay_buffer_size=1000000,
        n_quantiles=50, kappa=1, noise_scale=0.1,
        epistemic_factor=1,               # multiplier for epistemic exploration / 认知探索乘数
        aleatoric_factor=1,               # multiplier for aleatoric risk-aversion / 偶然风险规避乘数
        update_target_frequency=10000, minibatch_size=32, update_frequency=1,
        learning_rate=1e-3, seed=None, adam_epsilon=1e-8,
        biased_aleatoric=False,           # if True, use std of quantiles / True 则直接用分位数标准差
        logging=False, log_folder_details=None, save_period=250000,
        notes=None, render=False,
    ):
        self.noise_scale = noise_scale
        self.epistemic_factor = epistemic_factor
        self.aleatoric_factor = aleatoric_factor
        self.biased_aleatoric = biased_aleatoric

        self.n_quantiles = n_quantiles
        self.kappa = kappa
        self._weight_scale = 3

        # Bypass QRDQN.__init__ to avoid its network setup; we rebuild in subclass _init_network.
        # 绕过 QRDQN.__init__，在子类 _init_network 中重建网络。
        from agents.dqn import DQN
        DQN.__init__(
            self, env, network,
            gamma=gamma, replay_start_size=replay_start_size,
            replay_buffer_size=replay_buffer_size,
            update_target_frequency=update_target_frequency,
            minibatch_size=minibatch_size, update_frequency=update_frequency,
            learning_rate=learning_rate, seed=seed, adam_epsilon=adam_epsilon,
            initial_exploration_rate=1, final_exploration_rate=0.1,
            final_exploration_step=1000000,
            logging=logging, log_folder_details=log_folder_details,
            save_period=save_period, notes=notes, render=render,
        )

        self._loss_fn = quantile_huber_loss
        self.non_greedy_actions = 0      # count of Thompson samples ≠ greedy action / Thompson 采样非贪心次数

        self.train_parameters.update({
            'n_quantiles': n_quantiles, 'kappa': kappa,
            'noise_scale': noise_scale, 'epistemic_factor': epistemic_factor,
            'aleatoric_factor': aleatoric_factor, 'biased_aleatoric': biased_aleatoric,
        })

    # ==================================================================
    # Thompson sampling with dual uncertainty / 双不确定性 Thompson 采样
    # ==================================================================

    @torch.no_grad()
    def act(self, state, is_training_ready=True):
        """Thompson sampling with aleatoric-adjusted Q-values.
        基于偶然不确定性调整 Q 值的 Thompson 采样。

        Steps / 步骤:
        1. Get mean Q-values + auxiliary network outputs / 获取均值 Q 值和辅助网络输出
        2. Estimate aleatoric uncertainty from auxiliary network covariance
           从辅助网络协方差估计偶然不确定性
        3. Adjust Q: Q_adj = Q_mean - α_factor · σ_aleatoric (risk aversion / 风险规避)
        4. Estimate epistemic uncertainty from auxiliary disagreement
           从辅助网络分歧估计认知不确定性
        5. Sample action ~ N(Q_adj, β_factor² · diag(σ²_epistemic))
           从多元高斯分布采样动作
        """
        # Main network output (quantile distribution) / 主网络输出（分位数分布）
        net = self.network(state).view(self.env.action_space.n, self.n_quantiles)
        # Two auxiliary network outputs / 两个辅助网络输出
        net_A, net_B = self._get_auxiliary_networks(state)

        mean_action_values = torch.mean(net, dim=1)                 # E[quantiles] / 分位数均值

        # --- Aleatoric uncertainty (Eq. 10b) / 偶然不确定性 ---
        if self.biased_aleatoric:
            uncertainties_aleatoric = torch.std(net, dim=1)         # empirical std of quantiles
        else:
            cov = torch.mean(
                (net_A - torch.mean(net_A)) * (net_B - torch.mean(net_B)), dim=1
            )
            uncertainties_aleatoric = torch.sqrt(F.relu(cov))       # √covariance / 协方差开方

        # Risk-averse Q-adjustment / 风险规避 Q 值调整
        aleatoric_factor = torch.tensor(self.aleatoric_factor, device=self.device)
        adjusted_q = mean_action_values - aleatoric_factor * uncertainties_aleatoric

        # --- Epistemic uncertainty (Eq. 10a) / 认知不确定性 ---
        uncertainties_epistemic = torch.mean((net_A - net_B) ** 2, dim=1) / 2 + 1e-8
        epistemic_factor = torch.tensor(self.epistemic_factor, device=self.device) ** 2
        uncertainties_cov = epistemic_factor * torch.diagflat(uncertainties_epistemic)

        # --- Thompson sampling / Thompson 采样 ---
        distrib = torch.distributions.multivariate_normal.MultivariateNormal
        samples = distrib(adjusted_q, covariance_matrix=uncertainties_cov).sample()
        action = samples.argmax().item()

        # Log uncertainties once per episode / 每个 episode 记录一次不确定性值
        if self.logging and self.this_episode_time == 0:
            self.logger.add_scalar('Epistemic Uncertainty 0', torch.sqrt(uncertainties_epistemic)[0], self.timestep)
            self.logger.add_scalar('Epistemic Uncertainty 1', torch.sqrt(uncertainties_epistemic)[1], self.timestep)
            self.logger.add_scalar('Aleatoric Uncertainty 0', uncertainties_aleatoric[0], self.timestep)
            self.logger.add_scalar('Aleatoric Uncertainty 1', uncertainties_aleatoric[1], self.timestep)
            self.logger.add_scalar('Q0', mean_action_values[0], self.timestep)
            self.logger.add_scalar('Q1', mean_action_values[1], self.timestep)

        if action != mean_action_values.argmax().item():
            self.non_greedy_actions += 1

        return action

    def _get_auxiliary_networks(self, state):
        """Return (net_A_output, net_B_output) for uncertainty estimation.
        返回两个辅助网络的输出用于不确定性估计。
        Overridden by UEDQN (sigma_A/sigma_B) and UADQN (posterior1/posterior2).
        由 UEDQN（sigma 快照）和 UADQN（后验网络）分别实现。
        """
        raise NotImplementedError

    # ==================================================================
    # Hooks / 钩子
    # ==================================================================

    def _pre_learn(self, timesteps, start_folder=None):
        super()._pre_learn(timesteps, start_folder=start_folder)
        self.non_greedy_actions = 0

    def _on_episode_end(self, timestep, score):
        super()._on_episode_end(timestep, score)
        if self.logging:
            fraction = self.non_greedy_actions / self.this_episode_time
            self.logger.add_scalar('Non Greedy Fraction', fraction, timestep)
        self.non_greedy_actions = 0


class UEDQN(UncertaintyAgent):
    """Uncertainty-Estimate DQN — the proposed method. / 本文提出的方法。

    Uses two target networks (σ_A, σ_B) that are periodically overwritten
    with the main network's weights.  No extra gradient computation needed.
    使用两个定期从主网络复制权重的目标网络，无需额外梯度计算。

    Parameters / 参数
    ----------
    update_sigma_frequency : int
        Steps between σ_A updates. / σ_A 更新间隔。
    sigma_mode : str
        "parallel"  — σ_A every K, σ_B every 2K / σ_A 每 K 步，σ_B 每 2K 步
        "staggered" — σ_B = old σ_A, then σ_A ← network / σ_B 先取旧 σ_A，σ_A 再更新
    """

    def __init__(
        self,
        env, network,
        gamma=0.99, replay_start_size=50000, replay_buffer_size=1000000,
        n_quantiles=50, kappa=1, noise_scale=0.1,
        epistemic_factor=1, aleatoric_factor=1,
        update_target_frequency=10000,
        update_sigma_frequency=2500,        # target network update interval / 目标网络更新间隔
        minibatch_size=32, update_frequency=1, learning_rate=1e-3,
        seed=None, adam_epsilon=1e-8, biased_aleatoric=False,
        sigma_mode="parallel",              # "parallel" | "staggered"
        logging=False, log_folder_details=None, save_period=250000,
        notes=None, render=False,
    ):
        self.update_sigma_frequency = update_sigma_frequency
        self.sigma_mode = sigma_mode
        self._staggered_flag = False        # internal flag for staggered mode / 交错模式内部标志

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

        self.train_parameters['update_sigma_frequency'] = update_sigma_frequency
        self.train_parameters['sigma_mode'] = sigma_mode

    def _init_network(self, network_cls):
        """Create main network + target network + two snapshot networks.
        创建主网络 + 目标网络 + 两个快照网络。
        σ_A and σ_B are initialised randomly but will be overwritten at
        the first update. / σ_A 和 σ_B 随机初始化，首次更新时会被覆盖。
        """
        n_outputs = self.env.action_space.n * self.n_quantiles
        self.network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())

        # Snapshot (target) networks — NOT optimised / 快照（目标）网络 — 不参与优化
        self.sigma_A = network_cls(self.env.observation_space, n_outputs).to(self.device)
        self.sigma_B = network_cls(self.env.observation_space, n_outputs).to(self.device)

        # Only main network is trained / 仅训练主网络
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate, eps=self.adam_epsilon)

    def _get_auxiliary_networks(self, state):
        """Return σ_A and σ_B outputs for uncertainty estimation.
        返回 σ_A 和 σ_B 的输出用于不确定性估计。"""
        return (
            self.sigma_A(state).view(self.env.action_space.n, self.n_quantiles),
            self.sigma_B(state).view(self.env.action_space.n, self.n_quantiles),
        )

    def _update_auxiliary_networks(self, timestep):
        """Sync target network and snapshot networks. / 同步目标网络和快照网络。"""
        if timestep % self.update_target_frequency == 0:
            self.target_network.load_state_dict(self.network.state_dict())
        self._update_sigma(timestep)

    def _update_sigma(self, timestep):
        """Update σ_A / σ_B from the main network. / 从主网络更新 σ_A / σ_B。

        parallel mode / 并行模式:
          σ_A ← network every K steps / σ_A 每 K 步更新
          σ_B ← network every 2K steps / σ_B 每 2K 步更新

        staggered mode / 交错模式 (UEDQN2):
          σ_B ← old σ_A, then σ_A ← network / 先将旧 σ_A 赋给 σ_B，再更新 σ_A
          This ensures σ_A and σ_B always differ by one update period.
          确保 σ_A 和 σ_B 始终相差一个更新周期。
        """
        if timestep % self.update_sigma_frequency != 0:
            return

        if self.sigma_mode == "staggered":
            if self._staggered_flag:
                self.sigma_B.load_state_dict(self.sigma_A.state_dict())
            else:
                self._staggered_flag = True
            self.sigma_A.load_state_dict(self.network.state_dict())
        else:  # "parallel"
            self.sigma_A.load_state_dict(self.network.state_dict())
            if timestep % (2 * self.update_sigma_frequency) == 0:
                self.sigma_B.load_state_dict(self.network.state_dict())

    @torch.no_grad()
    def predict(self, state):
        """Greedy action from mean quantiles. / 分位数均值的贪心动作。"""
        net = self.network(state).view(self.env.action_space.n, self.n_quantiles)
        return torch.mean(net, dim=1).argmax().item()
