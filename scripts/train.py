"""
Unified training entry point for all agents on MinAtar.
MinAtar 上所有智能体的统一训练入口。

Usage / 用法:
    python -m scripts.train --agent uedqn --game seaquest
    python -m scripts.train --agent all --game all --n_seeds 10
    python -m scripts.train --agent uedqn2 --game asterix
"""

import argparse
import random

from agents.common.networks.cnn_minatar import CNNMinAtar, CNNMinAtar_k_head
from environments.minatar_wrappers import MinatarWrapper
from minatar import Environment

# Registry: agent_key → (class_name, module_path, display_name)
# 注册表：agent键 → (类名, 模块路径, 显示名称)
# display_name controls the results folder name and log prefix
# display_name 控制结果目录名和日志前缀
AGENTS = {
    "dqn":           ("DQN",              "agents.dqn",           "DQN"),
    "qrdqn":         ("QRDQN",            "agents.qrdqn",         "QRDQN"),
    "bootstrapped":  ("BootstrappedDQN",  "agents.bootstrapped",  "Bootstrapped"),
    "uadqn":         ("UADQN",            "agents.uadqn",         "UADQN"),
    "uedqn":         ("UEDQN",            "agents.uedqn",         "UEDQN"),
    "uedqn2":        ("UEDQN",            "agents.uedqn",         "UEDQN2"),
}

GAMES = ["seaquest", "asterix", "breakout", "freeway", "space_invaders"]

# Hyperparameters matching the original experiment scripts (paper setup).
# 超参数与原始实验脚本一致（论文设置）。
AGENT_CONFIGS = {
    "dqn": {
        "network": CNNMinAtar,
        "learning_rate": 1e-4, "replay_start_size": 5000,
        "replay_buffer_size": 100000, "update_target_frequency": 1000,
        "minibatch_size": 32, "gamma": 0.99, "update_frequency": 1,
        "initial_exploration_rate": 1, "final_exploration_rate": 0.03,
        "final_exploration_step": 100000, "adam_epsilon": 1e-8,
        "save_period": 10000,
    },
    "qrdqn": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "kappa": 0, "learning_rate": 1e-4,
        "replay_start_size": 5000, "replay_buffer_size": 100000,
        "update_target_frequency": 1000, "minibatch_size": 32, "gamma": 0.99,
        "update_frequency": 1, "adam_epsilon": 1e-8,
        "initial_exploration_rate": 1, "final_exploration_rate": 0.03,
        "final_exploration_step": 100000,
        "save_period": 10000,
    },
    "bootstrapped": {
        "network": CNNMinAtar_k_head,           # multi-head CNN / 多头 CNN
        "n_heads": 10, "learning_rate": 1e-4, "replay_start_size": 5000,
        "replay_buffer_size": 100000, "update_target_frequency": 1000,
        "minibatch_size": 32, "gamma": 0.99, "update_frequency": 1,
        "initial_exploration_rate": 1, "final_exploration_rate": 0.03,
        "final_exploration_step": 100000, "adam_epsilon": 1e-8,
        "loss": "huber", "render": False,
        "save_period": 10000,
    },
    "uadqn": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "weight_scale": 3, "noise_scale": 1,
        "epistemic_factor": 0.2,
        "aleatoric_factor": 0,                  # disabled for UADQN / UADQN 禁用偶然不确定性调整
        "kappa": 0, "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "minibatch_size": 32, "learning_rate": 1e-4, "update_frequency": 1,
        "adam_epsilon": 1e-8,
        "save_period": 10000,
    },
    "uedqn": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "noise_scale": 1,
        "epistemic_factor": 0.2,
        "aleatoric_factor": 0.6,                # paper best value / 论文最佳取值
        "kappa": 0, "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "update_sigma_frequency": 250,           # paper best interval / 论文最佳间隔
        "minibatch_size": 32,
        "learning_rate": 1e-4, "update_frequency": 1, "adam_epsilon": 1e-8,
        "sigma_mode": "parallel",
        "save_period": 10000,
    },
    "uedqn2": {
        "network": CNNMinAtar,
        "n_quantiles": 50, "noise_scale": 1,
        "epistemic_factor": 0.2,
        "aleatoric_factor": 0,                  # ablation: no aleatoric adjustment / 消融：无偶然调整
        "kappa": 0, "replay_start_size": 5000, "replay_buffer_size": 100000,
        "gamma": 0.99, "update_target_frequency": 1000,
        "update_sigma_frequency": 250,
        "minibatch_size": 32,
        "learning_rate": 1e-4, "update_frequency": 1, "adam_epsilon": 1e-8,
        "sigma_mode": "staggered",              # staggered target network update / 交错目标网络更新
        "save_period": 10000,
    },
}


def _import_class(module_path, class_name):
    """Dynamically import a class from a module. / 动态导入模块中的类。"""
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def main():
    parser = argparse.ArgumentParser(description="Train RL agents on MinAtar")
    parser.add_argument("--agent", default="uedqn", choices=list(AGENTS) + ["all"])
    parser.add_argument("--game", default="all")
    parser.add_argument("--nb_steps", type=int, default=5_000_000,
                        help="Total training steps (default 5M, matching paper)")
    parser.add_argument("--n_seeds", type=int, default=10,
                        help="Number of random seeds (default 10, matching paper)")
    args = parser.parse_args()

    agent_names = list(AGENTS) if args.agent == "all" else [args.agent]
    games = GAMES if args.game == "all" else [args.game]

    for agent_name in agent_names:
        class_name, module_path, display_name = AGENTS[agent_name]
        AgentClass = _import_class(module_path, class_name)
        config = dict(AGENT_CONFIGS[agent_name])
        network_cls = config.pop("network")

        for _ in range(args.n_seeds):
            for game in games:
                seed = random.randint(0, 1_000_000)
                env = MinatarWrapper(Environment(game))

                agent = AgentClass(
                    env, network_cls,
                    log_folder_details=f"{game}-{display_name}",
                    logging=True, seed=seed,
                    notes=display_name,
                    **config,
                )
                agent.learn(timesteps=args.nb_steps, verbose=True)


if __name__ == "__main__":
    main()
