"""随机策略参数网格扫描 —— 任务 3 的补充。

对「每回合最大步数 MAX_STEPS × 奖励配置」的笛卡尔积，分别跑 N_EPISODES 次
随机策略试验，输出：

- outputs/sweep_summary.csv                 —— 所有配置的汇总指标（每配置一行）；
- outputs/sweep/{配置名}/episodes.csv       —— 该配置的每回合明细；
- outputs/sweep/{配置名}/trajectories.png   —— 该配置前 N 条成功轨迹图。

说明：随机策略不依赖奖励，因此不同奖励配置下「成功率/步数/碰撞」完全一致，
只有「累计奖励」不同；真正改变行为的是 MAX_STEPS。每个配置用同一个随机种子，
保证不同配置的随机决策序列相同，便于横向对比。

运行：uv run python sweep_random_policy.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from gridworld import GridWorld
from random_policy import plot_trajectories, random_policy, run_episode, summarize

N_EPISODES = 100
N_TRAJECTORIES = 10
SEED = 42

# 网格扫描的两个轴，可按需增删。
MAX_STEPS_GRID = [10, 20, 50, 100, 200, 500, 1000]
REWARD_CONFIGS = {
    "default": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-5.0, danger_reward=-10.0),
    "harsh": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-20.0, danger_reward=-50.0),
    "mild": dict(goal_reward=10.0, step_reward=-0.1, collision_reward=-1.0, danger_reward=-2.0),
}

OUTPUT_DIR = Path("outputs") / "sweep"


def save_episodes_csv(episodes: list[dict], path: Path) -> None:
    """把每回合明细（不含轨迹坐标）写成 CSV。"""
    fields = ["episode", "success", "steps", "total_reward", "n_boundary", "n_obstacle", "n_danger"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, e in enumerate(episodes, 1):
            writer.writerow({k: e[k] for k in fields if k != "episode"} | {"episode": i})


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    for reward_name, reward_kwargs in REWARD_CONFIGS.items():
        env = GridWorld(**reward_kwargs)
        for max_steps in MAX_STEPS_GRID:
            # 每个配置用同一 SEED，保证不同配置的随机动作序列一致，便于对比。
            random.seed(SEED)

            tag = f"{reward_name}_steps{max_steps}"
            config_dir = OUTPUT_DIR / tag
            config_dir.mkdir(exist_ok=True)

            episodes = [run_episode(env, random_policy, max_steps) for _ in range(N_EPISODES)]
            s = summarize(episodes)

            summary_rows.append({
                "reward_config": reward_name,
                "max_steps": max_steps,
                "episodes": s["n"],
                "successes": s["successes"],
                "success_rate": round(s["success_rate"], 4),
                "avg_steps": round(s["avg_steps"], 2),
                "avg_steps_success": round(s["avg_steps_success"], 2),
                "avg_reward": round(s["avg_reward"], 2),
                "avg_boundary": round(s["avg_boundary"], 2),
                "avg_obstacle": round(s["avg_obstacle"], 2),
                "avg_danger": round(s["avg_danger"], 2),
            })

            save_episodes_csv(episodes, config_dir / "episodes.csv")
            plot_trajectories(env, episodes, N_TRAJECTORIES, config_dir / "trajectories.png")
            print(f"{tag}: 成功率 {s['success_rate']:6.2%}  平均步数 {s['avg_steps']:6.1f}  平均奖励 {s['avg_reward']:8.2f}")

    summary_path = OUTPUT_DIR.parent / "sweep_summary.csv"
    fields = [
        "reward_config", "max_steps", "episodes", "successes", "success_rate",
        "avg_steps", "avg_steps_success", "avg_reward",
        "avg_boundary", "avg_obstacle", "avg_danger",
    ]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n汇总表已写入 {summary_path}（{len(summary_rows)} 个配置）")


if __name__ == "__main__":
    main()
