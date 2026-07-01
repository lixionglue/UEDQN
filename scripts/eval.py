"""
Unified evaluation & plotting entry point.
统一评估与绘图入口。

Subcommands / 子命令:
    learning-curve   Evaluate all checkpoints, plot smoothed learning curves
                     评估所有检查点，绘制平滑学习曲线（论文 Fig. 1）
    best-model       Find and evaluate the single best checkpoint per method
                     找到每个方法的最佳检查点（论文 Table I）
    time-curve       Plot score vs wall-clock time
                     绘制分数-墙钟时间曲线（论文 Fig. 2）
    tune-sweep       Hyperparameter sweep (aleatoric_factor / sigma_frequency)
                     超参数扫描（论文 Fig. 3, 4）
    reasoning-time   Print per-step reasoning time statistics
                     打印推理耗时统计（论文 Table II）

Usage / 用法:
    python -m scripts.eval learning-curve --game all
    python -m scripts.eval best-model --game seaquest
    python -m scripts.eval tune-sweep --param sigma_freq --game breakout
"""

import os
import random
import argparse
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d

from agents.common.networks.cnn_minatar import CNNMinAtar, CNNMinAtar_k_head
from agents.dqn import DQN
from agents.qrdqn import QRDQN
from agents.bootstrapped import BootstrappedDQN
from agents.uadqn import UADQN
from agents.uedqn import UEDQN
from environments.minatar_wrappers import MinatarWrapper
from minatar import Environment


# =========================================================================
# Shared constants / 共享常量
# =========================================================================

GAMES = ["seaquest", "asterix", "breakout", "freeway", "space_invaders"]
METHODS = ["DQN", "QRDQN", "Bootstrapped", "UADQN", "UEDQN", "UEDQN2"]
EPISODE_LENGTH = 5_000_000                  # total training steps / 总训练步数
SAVE_PERIOD = 10000                         # checkpoint interval / 模型保存间隔
DEFAULT_EVAL_EPISODES = 20                  # episodes per checkpoint / 每个检查点的评估 episode 数

# Agent hyperparameters for evaluation (used only for loading checkpoints).
# 评估用的智能体超参数（仅用于加载检查点，不训练）。
# Note: save_period here does NOT affect loading — the global SAVE_PERIOD controls
# which checkpoint files are read. / 此处的 save_period 不影响加载，由全局 SAVE_PERIOD 控制。
AGENT_CONFIGS = {
    "DQN": {
        "network": CNNMinAtar,
        "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "minibatch_size": 32, "learning_rate": 1e-4, "update_frequency": 1,
        "initial_exploration_rate": 1, "final_exploration_rate": 0.03,
        "final_exploration_step": 100000, "adam_epsilon": 1e-8,
        "save_period": 10000,
    },
    "QRDQN": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "kappa": 0, "replay_start_size": 5000,
        "replay_buffer_size": 100000, "gamma": 0.99,
        "update_target_frequency": 1000, "minibatch_size": 32,
        "learning_rate": 1e-4, "update_frequency": 1, "adam_epsilon": 1e-8,
        "initial_exploration_rate": 1, "final_exploration_rate": 0.03,
        "final_exploration_step": 100000,
        "save_period": 10000,
    },
    "Bootstrapped": {
        "network": CNNMinAtar_k_head,
        "n_heads": 10, "replay_start_size": 5000,
        "replay_buffer_size": 100000, "gamma": 0.99,
        "update_target_frequency": 1000, "minibatch_size": 32,
        "learning_rate": 1e-4, "update_frequency": 1,
        "initial_exploration_rate": 1, "final_exploration_rate": 0.03,
        "final_exploration_step": 100000, "adam_epsilon": 1e-8,
        "loss": "huber", "render": False,
        "save_period": 10000,
    },
    "UADQN": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "weight_scale": 3, "noise_scale": 1,
        "epistemic_factor": 0.2, "aleatoric_factor": 0,
        "kappa": 0, "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "minibatch_size": 32, "learning_rate": 1e-4, "update_frequency": 1,
        "adam_epsilon": 1e-8,
        "save_period": 10000,
    },
    "UEDQN": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "noise_scale": 1,
        "epistemic_factor": 0.2, "aleatoric_factor": 0,
        "kappa": 0, "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "update_sigma_frequency": 250, "minibatch_size": 32,
        "learning_rate": 1e-4, "update_frequency": 1, "adam_epsilon": 1e-8,
        "sigma_mode": "parallel",
        "save_period": 10000,
    },
    "UEDQN2": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "noise_scale": 1,
        "epistemic_factor": 0.2, "aleatoric_factor": 0,
        "kappa": 0, "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "update_sigma_frequency": 250, "minibatch_size": 32,
        "learning_rate": 1e-4, "update_frequency": 1, "adam_epsilon": 1e-8,
        "sigma_mode": "staggered",
        "save_period": 10000,
    },
}

AGENT_CLASSES = {
    "DQN": DQN, "QRDQN": QRDQN, "Bootstrapped": BootstrappedDQN,
    "UADQN": UADQN, "UEDQN": UEDQN, "UEDQN2": UEDQN,
}


# =========================================================================
# Shared utilities / 共享工具函数
# =========================================================================

def create_agent(method, env, game, seed, overrides=None):
    """Create an agent for the given method with standard hyperparameters.
    为指定方法创建标准超参数的智能体。

    Parameters / 参数
    ----------
    method : str
        Agent name ("DQN", "UEDQN", etc.). / 智能体名称。
    env : MinatarWrapper
    game : str
    seed : int
    overrides : dict or None
        Hyperparameter overrides (for tune-sweep). / 超参数覆盖（用于超参数扫描）。
    """
    config = dict(AGENT_CONFIGS[method])
    network_cls = config.pop("network")
    if overrides:
        config.update(overrides)
    agent_cls = AGENT_CLASSES[method]
    return agent_cls(
        env, network_cls,
        log_folder_details=f"{game}-{method}",
        logging=True, seed=seed, notes=method.upper(),
        **config,
    )


def run_episodes(agent, env, n_episodes, method):
    """Run n_episodes and return average score. / 运行 n_episodes 并返回平均得分。

    Greedy policy (no exploration) — uses ``predict()``.
    贪心策略（无探索）— 使用 predict()。
    """
    total_score = 0.0
    episode_num = 0
    state = torch.as_tensor(env.reset())
    while episode_num < n_episodes:
        if method == "Bootstrapped":
            action = agent.predict(state.to(agent.device).float(), False)    # majority vote / 多数表决
        else:
            action = agent.predict(state.to(agent.device).float())           # argmax
        state_next, reward, done, _ = env.step(action)
        total_score += reward
        if done:
            episode_num += 1
            state = torch.as_tensor(env.reset())
        else:
            state = torch.as_tensor(state_next)
    return total_score / n_episodes


def evaluate_checkpoints(agent, env, model_path, method, n_episodes=20,
                         episode_length=EPISODE_LENGTH, save_period=SAVE_PERIOD):
    """Evaluate all saved checkpoints.  Caches results to avg_score.txt.
    评估所有保存的检查点，结果缓存到 avg_score.txt。

    Returns a list of average scores, one per checkpoint.
    返回平均得分列表，每个检查点一个值。
    """
    score_path = f"{model_path}/avg_score.txt"
    if os.path.exists(score_path):
        return list(np.loadtxt(score_path))                                 # cached / 已缓存

    scores = []
    for step in range(save_period, episode_length + 1, save_period):
        agent.load(model_path, step)
        print(f"  {model_path}: step {step}")
        scores.append(run_episodes(agent, env, n_episodes, method))
    np.savetxt(score_path, np.array(scores))
    return scores


def smooth_curve(scores, episode_length=EPISODE_LENGTH, save_period=SAVE_PERIOD,
                 window=30000, subsampling=100):
    """Spline interpolation + rolling-window smoothing. / 样条插值 + 滑动窗口平滑。

    Pipeline / 流程:
    1. Prepend 0 at t=0 / 在 t=0 处补 0
    2. Linear spline interpolation to all timesteps / 线性样条插值到所有步
    3. Rolling mean (window=30000) / 滑动均值（窗口 30000）
    4. Clip negative values to 0 / 负值裁剪为 0
    5. Sub-sample every 100 points / 每 100 点采样
    """
    scores = np.insert(scores, 0, 0)
    time_steps = np.arange(0, len(scores)) * save_period
    all_steps = np.arange(0, episode_length)
    spline = UnivariateSpline(time_steps, scores, k=1, s=0)
    smoothed = spline(all_steps)
    smoothed = pd.Series(smoothed).rolling(window).mean().values
    smoothed = np.where(smoothed < 0, 0, smoothed)
    return smoothed[:episode_length - 1:subsampling]


def get_result_folders(base_folder, game, method):
    """List subdirectories in base_folder/game-method/. / 列出结果目录的子文件夹。"""
    path = f"{base_folder}/{game}-{method}/"
    if not os.path.exists(path):
        return []
    return [f"{path}{d}" for d in os.listdir(path)]


# =========================================================================
# Subcommand: learning-curve / 学习曲线（论文 Fig. 1）
# =========================================================================

def cmd_learning_curve(args):
    """Evaluate all checkpoints across methods & games, plot smoothed curves.
    评估所有方法和游戏的检查点，绘制平滑曲线。"""
    games = GAMES if args.game == "all" else [args.game]
    methods = METHODS if args.method == "all" else [args.method]
    n_cols = len(games)
    fig, axes = plt.subplots(1, n_cols, figsize=(8 * n_cols, 7))
    if n_cols == 1:
        axes = [axes]

    for idx, game in enumerate(games):
        ax = axes[idx]
        for method in methods:
            all_seeds = []
            for folder in get_result_folders("results", game, method):
                seed = random.randint(0, 1_000_000)
                env = MinatarWrapper(Environment(game))
                agent = create_agent(method, env, game, seed)
                scores = evaluate_checkpoints(
                    agent, env, folder, method,
                    n_episodes=args.n_episodes)
                all_seeds.append(smooth_curve(scores))

            if not all_seeds:
                continue
            all_seeds = np.array(all_seeds)
            mean = all_seeds.mean(axis=0)
            ax.plot(mean, label=method)
            if len(all_seeds) > 1:
                std = all_seeds.std(axis=0)
                n = len(all_seeds)
                # 95% confidence interval / 95% 置信区间
                ax.fill_between(
                    range(len(mean)),
                    mean - 1.96 * std / np.sqrt(n),
                    mean + 1.96 * std / np.sqrt(n), alpha=0.2)
            print(f"{game} {method}: {len(all_seeds)} seeds")

        ax.set_xticks([0, 50000])
        ax.set_xticklabels(["0", "5M"])
        ax.tick_params(axis="both", labelsize=26)
        ax.set_title(game, fontsize=32)
        ax.legend(fontsize=20)

    out = args.output or "results/avg_score.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out)
    print(f"Saved to {out}")
    if not args.no_show:
        plt.show()


# =========================================================================
# Subcommand: best-model / 最佳模型（论文 Table I）
# =========================================================================

def cmd_best_model(args):
    """Find the single best checkpoint per method, then deep-evaluate it.
    找到每个方法的最佳检查点，然后进行深度评估。"""
    games = GAMES if args.game == "all" else [args.game]
    methods = METHODS if args.method == "all" else [args.method]

    for game in games:
        for method in methods:
            best_score = -float("inf")
            best_model = None
            best_step = None
            best_folder = None

            # Phase 1: find the best checkpoint / 第一阶段：找到最佳检查点
            for folder in get_result_folders("results", game, method):
                seed = random.randint(0, 1_000_000)
                env = MinatarWrapper(Environment(game))
                agent = create_agent(method, env, game, seed)
                scores = evaluate_checkpoints(
                    agent, env, folder, method,
                    n_episodes=args.n_episodes)

                if np.max(scores) > best_score:
                    best_score = np.max(scores)
                    best_idx = np.argmax(scores)
                    best_step = SAVE_PERIOD * (best_idx + 1)
                    agent.load(folder, best_step)                       # reload best / 重载最佳
                    best_model = agent
                    best_folder = folder

            if best_model is None:
                continue

            # Phase 2: per-episode evaluation of the best model
            # 第二阶段：对最佳模型逐 episode 评估
            env = MinatarWrapper(Environment(game))
            per_episode = []
            episode_num = 0
            state = torch.as_tensor(env.reset())
            ep_score = 0
            while episode_num < args.n_episodes:
                if method == "Bootstrapped":
                    action = best_model.predict(state.to(best_model.device).float(), False)
                else:
                    action = best_model.predict(state.to(best_model.device).float())
                state_next, reward, done, _ = env.step(action)
                ep_score += reward
                if done:
                    per_episode.append(ep_score)
                    ep_score = 0
                    episode_num += 1
                    state = torch.as_tensor(env.reset())
                else:
                    state = torch.as_tensor(state_next)

            print(f"{game} {method}: "
                  f"mean={np.mean(per_episode):.2f} "
                  f"std={np.std(per_episode):.2f} "
                  f"best_step={best_step} "
                  f"folder={best_folder}")


# =========================================================================
# Subcommand: time-curve / 分数-时间曲线（论文 Fig. 2）
# =========================================================================

def cmd_time_curve(args):
    """Plot average score vs wall-clock time using pre-recorded timing data.
    使用预先记录的时间数据绘制平均分数 vs 墙钟时间曲线。"""
    games = GAMES if args.game == "all" else [args.game]
    methods = METHODS if args.method == "all" else [args.method]
    n_cols = min(len(games), 2)
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 7))
    if n_cols == 1:
        axes = [axes]

    for idx, game in enumerate(games[:n_cols]):
        ax = axes[idx]
        for method in methods:
            time_path = f"time/{method}/{game}time.txt"                  # pre-recorded timing data
            if not os.path.exists(time_path):
                continue
            time_steps = np.loadtxt(time_path)
            time_steps = time_steps - time_steps[0]                      # relative time / 相对时间

            all_scores = []
            for folder in get_result_folders("results", game, method):
                seed = random.randint(0, 1_000_000)
                env = MinatarWrapper(Environment(game))
                agent = create_agent(method, env, game, seed)
                scores = evaluate_checkpoints(
                    agent, env, folder, method,
                    n_episodes=args.n_episodes)
                all_scores.append(np.insert(scores, 0, 0))

            if not all_scores:
                continue
            mean = np.array(all_scores).mean(axis=0)
            # Gaussian smoothing / 高斯平滑
            smoothed = gaussian_filter1d(mean[:len(time_steps)], sigma=0.6)
            ax.plot(time_steps[:len(smoothed)], smoothed, label=method)
            ax.set_xlim(0, 15000)
            print(f"{game} {method}: max_time={time_steps[-1]:.0f}s")

        ax.tick_params(axis="both", labelsize=26)
        ax.set_title(game, fontsize=32)
        ax.legend(fontsize=20)

    out = args.output or "results/time_curve.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out)
    print(f"Saved to {out}")
    if not args.no_show:
        plt.show()


# =========================================================================
# Subcommand: tune-sweep / 超参数扫描（论文 Fig. 3, 4）
# =========================================================================

def cmd_tune_sweep(args):
    """Hyperparameter sweep over aleatoric_factor or sigma update frequency.
    超参数扫描：偶然不确定性系数 或 目标网络更新频率。"""
    games = GAMES if args.game == "all" else [args.game]
    param_name = args.param

    if param_name == "aleatoric_factor":
        param_key = "aleatoric_factor"
        param_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]                   # paper Fig. 4 range
        param_label = "aleatoric_factor"
        base_folder = "tuning"
    elif param_name == "sigma_freq":
        param_key = "update_sigma_frequency"
        param_values = [250, 500, 1000, 2500, 5000, 10000]                # paper Fig. 3 range
        param_label = "dis"
        base_folder = "dis_tuning"
    else:
        print(f"Unknown param: {param_name}")
        sys.exit(1)

    n_cols = min(len(games), 3)
    fig, axes = plt.subplots(1, n_cols, figsize=(8 * n_cols, 7))
    if n_cols == 1:
        axes = [axes]

    for idx, game in enumerate(games[:n_cols]):
        ax = axes[idx]
        for val in param_values:
            label = str(val)
            overrides = {param_key: val}
            test_prefix = f"{base_folder}/{game}-UEDQN-{param_label}={val}/"
            all_seeds = []
            if os.path.exists(test_prefix):
                for folder in [f"{test_prefix}{d}" for d in os.listdir(test_prefix)]:
                    seed = random.randint(0, 1_000_000)
                    env = MinatarWrapper(Environment(game))
                    agent = create_agent("UEDQN", env, game, seed, overrides=overrides)
                    scores = evaluate_checkpoints(
                        agent, env, folder, "UEDQN", n_episodes=args.n_episodes)
                    all_seeds.append(smooth_curve(scores))

            if not all_seeds:
                continue
            all_seeds = np.array(all_seeds)
            mean = all_seeds.mean(axis=0)
            ax.plot(mean, label=label)
            if len(all_seeds) > 1:
                std = all_seeds.std(axis=0)
                n = len(all_seeds)
                ax.fill_between(
                    range(len(mean)),
                    mean - 1.96 * std / np.sqrt(n),
                    mean + 1.96 * std / np.sqrt(n), alpha=0.2)
            print(f"{game} {param_name}={val}: {len(all_seeds)} seeds")

        ax.set_xticks([0, 50000])
        ax.set_xticklabels(["0", "5M"])
        ax.tick_params(axis="both", labelsize=26)
        ax.set_title(game, fontsize=32)
        ax.legend(fontsize=20, title=param_name)

    out_dir = f"{base_folder}/"
    out = args.output or f"{out_dir}{param_name}_result.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out)
    print(f"Saved to {out}")
    if not args.no_show:
        plt.show()


# =========================================================================
# Subcommand: reasoning-time / 推理耗时统计（论文 Table II）
# =========================================================================

def cmd_reasoning_time(args):
    """Print per-checkpoint reasoning time statistics using pre-recorded data.
    使用预先记录的时间数据，打印每个检查点的推理耗时统计。"""
    methods = METHODS if args.method == "all" else [args.method]
    games = GAMES if args.game == "all" else [args.game]

    for game in games:
        for method in methods:
            time_path = f"time/{method}/{game}time.txt"
            if not os.path.exists(time_path):
                continue
            time_steps = np.loadtxt(time_path)
            time_steps = time_steps - time_steps[0]
            reasoning = np.diff(time_steps)                             # per-interval time / 每个间隔的耗时
            print(f"{game} {method}: "
                  f"mean={np.mean(reasoning):.4f}s "
                  f"std={np.std(reasoning):.4f}s")


# =========================================================================
# Main / 入口
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Unified evaluation & plotting")
    sub = parser.add_subparsers(dest="command")

    def add_common(p):
        """Add common arguments shared by most subcommands. / 添加大多数子命令共享的参数。"""
        p.add_argument("--game", default="all")
        p.add_argument("--method", default="all")
        p.add_argument("--n_episodes", type=int, default=DEFAULT_EVAL_EPISODES,
                       help="Evaluation episodes per checkpoint")
        p.add_argument("--output", default=None, help="Output image path / 输出图片路径")
        p.add_argument("--no-show", action="store_true", help="Don't display plot / 不显示图片")

    p = sub.add_parser("learning-curve", help="Evaluate checkpoints, plot smoothed curves")
    add_common(p)

    p = sub.add_parser("best-model", help="Find and evaluate best single checkpoint")
    add_common(p)

    p = sub.add_parser("time-curve", help="Plot score vs wall-clock time")
    add_common(p)

    p = sub.add_parser("tune-sweep", help="Hyperparameter sweep")
    p.add_argument("--param", required=True,
                   choices=["aleatoric_factor", "sigma_freq"])
    add_common(p)

    p = sub.add_parser("reasoning-time", help="Print per-step reasoning time")
    p.add_argument("--game", default="all")
    p.add_argument("--method", default="all")

    args = parser.parse_args()

    if args.command == "learning-curve":
        cmd_learning_curve(args)
    elif args.command == "best-model":
        cmd_best_model(args)
    elif args.command == "time-curve":
        cmd_time_curve(args)
    elif args.command == "tune-sweep":
        cmd_tune_sweep(args)
    elif args.command == "reasoning-time":
        cmd_reasoning_time(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
