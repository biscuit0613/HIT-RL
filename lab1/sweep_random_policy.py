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

# 允许类型标注使用现代写法
from __future__ import annotations

import csv  # 写汇总表和明细表
import random  # 固定种子，保证各配置的随机序列一致
from pathlib import Path  # 输出路径

from gridworld import GridWorld  # 环境
from random_policy import plot_trajectories, random_policy, run_episode, summarize  # 复用任务三的工具

N_EPISODES = 100  # 每个配置跑多少回合（与任务三一致）
N_TRAJECTORIES = 10  # 每个配置画多少条成功轨迹
SEED = 42  # 统一随机种子

# 网格扫描的两个轴，可按需增删。
MAX_STEPS_GRID = [10, 20, 50, 100, 200, 500, 1000]  # 第一根轴：步数上限
REWARD_CONFIGS = {  # 第二根轴：三套奖励配置（只改奖励，不动环境结构）
    "default": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-5.0, danger_reward=-10.0),
    "harsh": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-20.0, danger_reward=-50.0),
    "mild": dict(goal_reward=10.0, step_reward=-0.1, collision_reward=-1.0, danger_reward=-2.0),
}

OUTPUT_DIR = Path("outputs") / "sweep"  # 扫描结果的输出目录


def save_episodes_csv(episodes: list[dict], path: Path) -> None:
    """把每回合明细（不含轨迹坐标）写成 CSV。"""
    fields = ["episode", "success", "steps", "total_reward", "n_boundary", "n_obstacle", "n_danger"]
    with open(path, "w", newline="") as f:  # 打开目标文件
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()  # 表头
        for i, e in enumerate(episodes, 1):  # 回合编号从 1 开始
            # 选出所需字段并补上编号（轨迹坐标太长，不写入 CSV）
            writer.writerow({k: e[k] for k in fields if k != "episode"} | {"episode": i})


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # 创建（多级）输出目录
    summary_rows: list[dict] = []  # 收集每个配置的汇总行，最后统一写表

    for reward_name, reward_kwargs in REWARD_CONFIGS.items():  # 外层：遍历三套奖励配置
        env = GridWorld(**reward_kwargs)  # 用该奖励配置建环境（结构不变）
        for max_steps in MAX_STEPS_GRID:  # 内层：遍历每个步数上限
            # 每个配置用同一 SEED，保证不同配置的随机动作序列一致，便于对比。
            random.seed(SEED)

            tag = f"{reward_name}_steps{max_steps}"  # 配置名，如 default_steps50
            config_dir = OUTPUT_DIR / tag  # 该配置的独立子目录
            config_dir.mkdir(exist_ok=True)  # 建目录

            # 跑 N_EPISODES 个回合（注意：显式传入本配置的 max_steps）
            episodes = [run_episode(env, random_policy, max_steps) for _ in range(N_EPISODES)]
            s = summarize(episodes)  # 汇总指标

            summary_rows.append({  # 该配置汇总一行（数值四舍五入，便于阅读）
                "reward_config": reward_name,  # 奖励配置名
                "max_steps": max_steps,  # 步数上限
                "episodes": s["n"],  # 回合数
                "successes": s["successes"],  # 成功次数
                "success_rate": round(s["success_rate"], 4),  # 成功率
                "avg_steps": round(s["avg_steps"], 2),  # 平均步数
                "avg_steps_success": round(s["avg_steps_success"], 2),  # 成功回合平均步数
                "avg_reward": round(s["avg_reward"], 2),  # 平均累计奖励
                "avg_boundary": round(s["avg_boundary"], 2),  # 平均边界碰撞
                "avg_obstacle": round(s["avg_obstacle"], 2),  # 平均障碍碰撞
                "avg_danger": round(s["avg_danger"], 2),  # 平均进入危险区
            })

            save_episodes_csv(episodes, config_dir / "episodes.csv")  # 每回合明细
            plot_trajectories(env, episodes, N_TRAJECTORIES, config_dir / "trajectories.png")  # 轨迹图
            print(f"{tag}: 成功率 {s['success_rate']:6.2%}  平均步数 {s['avg_steps']:6.1f}  平均奖励 {s['avg_reward']:8.2f}")

    summary_path = OUTPUT_DIR.parent / "sweep_summary.csv"  # 汇总表放 outputs/ 下
    fields = [  # 汇总表的列顺序
        "reward_config", "max_steps", "episodes", "successes", "success_rate",
        "avg_steps", "avg_steps_success", "avg_reward",
        "avg_boundary", "avg_obstacle", "avg_danger",
    ]
    with open(summary_path, "w", newline="") as f:  # 一次写出全部汇总行
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n汇总表已写入 {summary_path}（{len(summary_rows)} 个配置）")


if __name__ == "__main__":  # 直接运行本文件时执行扫描
    main()
