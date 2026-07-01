"""
Base agent providing common infrastructure for all DQN variants.
为所有 DQN 变体提供公共基础设施的基类。

Handles: seed, device, replay buffer, logging, save/load, and the main
training loop via a template method with hooks for subclasses.
处理：随机种子、设备选择、经验回放、日志、模型持久化，
并通过模板方法 + 钩子模式实现主训练循环。
"""

import random
import time
from abc import ABC, abstractmethod

import numpy as np
import torch
import pprint

from agents.common.replay_buffer import ReplayBuffer
from agents.common.logger import Logger
from agents.common.utils import set_global_seed, get_free_gpu


class BaseAgent(ABC):
    """Abstract base for all DQN agents. / 所有 DQN 智能体的抽象基类。

    Uses the Template Method pattern: ``learn()`` defines the training loop
    skeleton; subclasses override hooks (``_pre_step``, ``_on_episode_end``,
    ``_update_auxiliary_networks``, etc.) to inject custom behaviour.
    使用模板方法模式：learn() 定义训练循环骨架，子类通过覆写钩子方法注入自定义行为。
    """

    def __init__(
        self,
        env,
        network,
        gamma=0.99,                     # discount factor / 折扣因子
        replay_start_size=50000,        # steps before training begins / 开始训练前需收集的步数
        replay_buffer_size=1000000,     # max replay buffer capacity / 回放缓冲区最大容量
        update_target_frequency=10000,  # steps between target network syncs / 目标网络同步间隔
        minibatch_size=32,
        update_frequency=1,             # steps between gradient updates / 梯度更新间隔
        learning_rate=1e-3,
        seed=None,                      # None = random seed / None 表示随机种子
        adam_epsilon=1e-8,
        logging=False,                  # whether to log metrics / 是否记录指标
        log_folder_details=None,        # subfolder name under results/ / results/ 下的子目录名
        save_period=250000,             # steps between model checkpoints / 模型保存间隔
        notes=None,                     # experiment notes / 实验备注
        render=False,                   # whether to render env / 是否渲染环境
    ):
        self.env = env
        self.gamma = gamma
        self.replay_start_size = replay_start_size
        self.replay_buffer_size = replay_buffer_size
        self.update_target_frequency = update_target_frequency
        self.minibatch_size = minibatch_size
        self.update_frequency = update_frequency
        self.learning_rate = learning_rate
        self.seed = random.randint(0, 1e6) if seed is None else seed
        self.adam_epsilon = adam_epsilon
        self.logging = logging
        self.log_folder_details = log_folder_details
        self.save_period = save_period
        self.notes = notes
        self.render = render

        # Fix random seeds for reproducibility / 固定随机种子保证可复现
        set_global_seed(self.seed, self.env)

        # Auto-select least-utilised GPU / 自动选择利用率最低的 GPU
        free_gpu = get_free_gpu()
        self.device = torch.device(f"cuda:{free_gpu}" if free_gpu is not None else "cpu")

        self.logger = None
        self.replay_buffer = ReplayBuffer(self.replay_buffer_size)
        self.run_time = []              # wall-clock timestamps at each save / 每次保存时的墙钟时间戳
        self.timestep = 0               # global step counter / 全局步数计数器
        self.this_episode_time = 0      # steps in current episode / 当前 episode 的步数
        self.n_events = 0               # special-event counter (e.g. agent fell) / 特殊事件计数

    # ==================================================================
    # Template method: learn()
    # 模板方法：训练主循环
    #
    # The loop is intentionally flat so that the overall flow is visible
    # in one place.  Customisation points (hooks) are called at each phase.
    # 循环保持扁平化，使整体流程一目了然，各阶段通过钩子方法注入差异。
    # ==================================================================

    def learn(self, timesteps, verbose=False, start_folder=None):
        """Run the full training loop. / 执行完整训练循环。

        Parameters
        ----------
        timesteps : int
            Total environment steps to run. / 总训练步数。
        verbose : bool
            Print score at each episode end. / 是否在每个 episode 结束时打印分数。
        start_folder : str or None
            Custom base folder for logs (used by gridworld experiments).
            自定义日志根目录（网格世界实验使用）。
        """
        self._pre_learn(timesteps, start_folder=start_folder)
        pprint.pprint(self.train_parameters)

        # --- initialise first episode / 初始化第一个 episode ---
        state = torch.as_tensor(self.env.reset())
        score = 0                       # cumulative reward this episode / 当前 episode 累计奖励
        t1 = time.time()                # episode start time / episode 开始时间
        self._on_episode_start(state)

        for timestep in range(timesteps):
            is_training_ready = timestep >= self.replay_start_size

            if self.render:
                self.env.render()

            # 1. Select action (ε-greedy or Thompson sampling, depending on subclass)
            #    选择动作（ε-greedy 或 Thompson 采样，取决于子类）
            action = self.act(state.to(self.device).float(), is_training_ready)
            self._pre_step(timestep)    # e.g. epsilon decay / 例如 ε 衰减

            # 2. Step the environment / 与环境交互
            state_next, reward, done, info = self.env.step(action)
            self._handle_info(info, timestep)

            # 3. Store transition in replay buffer / 存储转移样本
            self._store_transition(state, action, reward, state_next, done)

            score += reward
            self.this_episode_time += 1

            # 4. Episode boundary / Episode 结束处理
            if done:
                if verbose:
                    print(f"Timestep : {timestep}, score : {score}, Time : {round(time.time() - t1, 3)} s")
                self._on_episode_end(timestep, score)
                state = torch.as_tensor(self.env.reset())
                score = 0
                self.this_episode_time = 0
                t1 = time.time()
                self._on_episode_start(state)
            else:
                state = torch.as_tensor(state_next)

            # 5. Training step / 训练步骤
            if is_training_ready:
                if timestep % self.update_frequency == 0:
                    transitions = self.replay_buffer.sample(self.minibatch_size, self.device)
                    loss = self.train_step(transitions)
                    self._log_train_loss(loss, timestep)
                # Update target / auxiliary networks / 更新目标网络 / 辅助网络
                self._update_auxiliary_networks(timestep)

            # 6. Periodic checkpoint / 定期保存模型
            if timestep % self.save_period == 0:
                self.run_time.append(time.time())
                self.save(timestep=timestep)

            self.timestep += 1

        self._post_learn()

    # ==================================================================
    # Hook methods — override in subclasses to inject custom behaviour
    # 钩子方法 — 子类覆写以注入自定义行为
    # ==================================================================

    def _pre_learn(self, timesteps, start_folder=None):
        """Called once before the loop. / 循环开始前调用一次。
        Resets per-run state and initialises the logger.
        重置每次运行的计数器，初始化日志器。
        """
        self.timestep = 0
        self.this_episode_time = 0
        self.n_events = 0
        self.train_parameters['train_steps'] = timesteps
        if self.logging:
            kwargs = {}
            if start_folder is not None:
                kwargs['start_folder'] = start_folder
            self.logger = Logger(self.log_folder_details, self.train_parameters, **kwargs)

    def _post_learn(self):
        """Called once after the loop. / 循环结束后调用一次。
        Saves final logs and model, closes render window.
        保存最终日志和模型，关闭渲染窗口。
        """
        if self.logging:
            self.logger.save()
            self.save()
        if self.render:
            self.env.close()

    def _pre_step(self, timestep):
        """Called after action selection, before env.step().
        动作选择后、环境步进前调用。Override for e.g. epsilon decay（覆写用于 ε 衰减等）。"""

    def _on_episode_start(self, state):
        """Called when a new episode begins. / 新 episode 开始时调用。
        Receives the initial state. / 接收初始状态。"""

    def _on_episode_end(self, timestep, score):
        """Called when an episode ends. / Episode 结束时调用。
        Logs the episode score by default. / 默认记录 episode 分数。
        """
        if self.logging:
            self.logger.add_scalar('Episode_score', score, timestep)

    def _handle_info(self, info, timestep):
        """Handle info from env.step(). / 处理环境返回的 info。
        Used for gridworld "agent fell" events. / 用于网格世界"智能体坠落"事件。
        """
        if (info == "The agent fell!") and self.logging:
            self.n_events += 1
            self.logger.add_scalar('Agent falls', self.n_events, timestep)

    def _update_auxiliary_networks(self, timestep):
        """Update target / auxiliary networks. / 更新目标网络或辅助网络。
        Override for custom update schedules (target net, sigma nets, etc.).
        覆写以定制更新策略（目标网络、sigma 网络等）。
        """

    def _log_train_loss(self, loss, timestep):
        """Log training loss. / 记录训练损失。
        Override to control when / how loss is logged.
        覆写以控制何时 / 如何记录损失。
        """

    def _store_transition(self, state, action, reward, state_next, done):
        """Pack and store a transition in the replay buffer.
        将转移样本打包并存入回放缓冲区。
        """
        action = torch.as_tensor([action], dtype=torch.long)
        reward = torch.as_tensor([reward], dtype=torch.float)
        done = torch.as_tensor([done], dtype=torch.float)
        state_next = torch.as_tensor(state_next)
        self.replay_buffer.add(state, action, reward, state_next, done)

    # ==================================================================
    # Abstract methods — must be implemented by every concrete agent
    # 抽象方法 — 每个具体智能体必须实现
    # ==================================================================

    @abstractmethod
    def train_step(self, transitions):
        """Perform one gradient descent step. / 执行一步梯度下降。
        Returns the loss value (float). / 返回损失值。
        """

    @abstractmethod
    def act(self, state, is_training_ready=True):
        """Select an action given the current state. / 根据当前状态选择动作。
        May use exploration (ε-greedy, Thompson, etc.). / 可能包含探索策略。
        """

    @abstractmethod
    def predict(self, state):
        """Return the greedy (best) action. / 返回贪心（最优）动作。
        Used during evaluation — no exploration. / 评估时使用，不含探索。
        """

    # ==================================================================
    # Persistence / 持久化
    # ==================================================================

    def save(self, timestep=None):
        """Save network weights to disk. / 保存网络权重到磁盘。
        Guarded by ``self.logging`` to avoid crashes when logging is off.
        受 logging 标志保护，避免未启用日志时崩溃。
        """
        if not self.logging:
            return
        filename = f"network_{timestep}.pth" if timestep is not None else "network.pth"
        torch.save(self.network.state_dict(), f"{self.logger.log_folder}/{filename}")

    def load(self, path, timestep=None):
        """Load network weights from disk. / 从磁盘加载网络权重。"""
        suffix = f"network_{timestep}.pth" if timestep is not None else "network.pth"
        self.network.load_state_dict(
            torch.load(f"{path}/{suffix}", map_location='cpu', weights_only=True))

    def get_runtime(self):
        """Return wall-clock timestamps recorded during training.
        返回训练期间记录的墙钟时间戳列表。"""
        return self.run_time
