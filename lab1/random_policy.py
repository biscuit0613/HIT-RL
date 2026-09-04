"""随机策略实验 —— 强化学习实验（一）任务 3。

在 5×5 栅格上以均匀随机策略（上/下/左/右各 0.25 概率）从起点 B 出发，跑
N_EPISODES 次试验，每次最多 MAX_STEPS 步，统计并输出：

- 到达目标 T 的次数与成功率；
- 每次试验的步数与累计奖励；
- 边界碰撞、障碍物碰撞、进入危险区 D 的次数；
- 前 N_TRAJECTORIES 条成功轨迹的可视化。

结果同时写入 outputs/ 目录（每回合明细 CSV + 轨迹图），便于报告复核。

运行：uv run python random_policy.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境下用非交互后端，避免依赖 Tk/Tcl

import matplotlib.pyplot as plt

# 指定可用的中文字体，避免图中的中文/负号显示为方框（tofu）。
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gridworld import ACTIONS, GridWorld

N_EPISODES = 100
MAX_STEPS = 50
N_TRAJECTORIES = 10
SEED = 42
OUTPUT_DIR = Path("outputs")


def random_policy(state: tuple[int, int]) -> int:
    """均匀随机策略：不关心当前状态，四个动作等概率 0.25。"""
    return random.choice(ACTIONS)


def run_episode(env: GridWorld, policy, max_steps: int = MAX_STEPS) -> dict:
    """按给定策略跑一个回合，返回该回合的统计字典（含轨迹坐标序列）。"""
    state = env.reset()
    total_reward = 0.0
    n_boundary = n_obstacle = n_danger = 0
    trajectory = [state]
    success = False

    for _ in range(max_steps):
        state, reward, done, info = env.step(policy(state))
        trajectory.append(state)
        total_reward += reward
        event = info["event"]
        if event == "boundary":
            n_boundary += 1
        elif event == "obstacle":
            n_obstacle += 1
        elif event == "danger":
            n_danger += 1
        elif event == "goal":
            success = True
        if done:
            break

    return {
        "success": success,
        "steps": len(trajectory) - 1,  # 实际执行的动作步数
        "total_reward": total_reward,  # 未折扣的累计奖励（本任务无学习，γ 不参与）
        "n_boundary": n_boundary,
        "n_obstacle": n_obstacle,
        "n_danger": n_danger,
        "trajectory": trajectory,
    }


def summarize(episodes: list[dict]) -> dict:
    """汇总所有回合，返回打印和绘图所需的统计量。"""
    n = len(episodes)
    successes = [e for e in episodes if e["success"]]

    def avg(key: str, subset: list[dict] | None = None) -> float:
        data = subset if subset is not None else episodes
        return sum(e[key] for e in data) / len(data) if data else float("nan")

    return {
        "n": n,
        "successes": len(successes),
        "success_rate": len(successes) / n,
        "avg_steps": avg("steps"),
        "avg_steps_success": avg("steps", successes),
        "avg_reward": avg("total_reward"),
        "avg_boundary": avg("n_boundary"),
        "avg_obstacle": avg("n_obstacle"),
        "avg_danger": avg("n_danger"),
    }


def plot_trajectories(env: GridWorld, episodes: list[dict], n: int, path: Path) -> None:
    """把前 n 条成功轨迹叠加到栅格图上，保存为 PNG。"""
    successes = [e for e in episodes if e["success"]][:n]
    if not successes:
        print("没有成功到达目标的轨迹，跳过绘图。")
        return

    cell_colors = {"O": "black", "D": "red", "T": "green", "B": "lightblue", ".": "white"}
    fig, ax = plt.subplots(figsize=(6, 6))

    # 画每个格子的底色（行=纵坐标，列=横坐标；invert_yaxis 让第 0 行在上方）。
    for r in range(env.height):
        for c in range(env.width):
            ch = env.grid[r][c]
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=cell_colors[ch], edgecolor="gray"))

    # 每条成功轨迹画成一条折线，点落在格子中心。
    for i, ep in enumerate(successes):
        xs = [c + 0.5 for (_, c) in ep["trajectory"]]
        ys = [r + 0.5 for (r, _) in ep["trajectory"]]
        ax.plot(xs, ys, marker="o", markersize=3, alpha=0.7, label=f"轨迹 {i + 1}")

    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.invert_yaxis()
    ax.set_xticks([c + 0.5 for c in range(env.width)])
    ax.set_xticklabels(range(env.width))
    ax.set_yticks([r + 0.5 for r in range(env.height)])
    ax.set_yticklabels(range(env.height))
    ax.set_aspect("equal")
    ax.set_title(f"随机策略成功轨迹（共 {len(successes)} 条）")
    ax.legend(fontsize="small")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    random.seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    env = GridWorld()
    episodes = [run_episode(env, random_policy) for _ in range(N_EPISODES)]

    s = summarize(episodes)
    print(f"随机策略实验：{N_EPISODES} 次试验，每次最多 {MAX_STEPS} 步")
    print(f"  到达目标: {s['successes']}/{s['n']}  成功率 = {s['success_rate']:.2%}")
    print(f"  平均步数: {s['avg_steps']:.1f}（成功回合 {s['avg_steps_success']:.1f}）")
    print(f"  平均累计奖励: {s['avg_reward']:.2f}")
    print(
        f"  平均边界碰撞 {s['avg_boundary']:.2f}  "
        f"平均障碍碰撞 {s['avg_obstacle']:.2f}  "
        f"平均进入危险 {s['avg_danger']:.2f}"
    )

    csv_path = OUTPUT_DIR / "random_policy_episodes.csv"
    with open(csv_path, "w", newline="") as f:
        fields = ["episode", "success", "steps", "total_reward", "n_boundary", "n_obstacle", "n_danger"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, e in enumerate(episodes, 1):
            writer.writerow({k: e[k] for k in fields if k != "episode"} | {"episode": i})
    print(f"  每回合明细已写入 {csv_path}")

    plot_path = OUTPUT_DIR / "random_policy_trajectories.png"
    plot_trajectories(env, episodes, N_TRAJECTORIES, plot_path)
    print(f"  轨迹图已保存 {plot_path}")


if __name__ == "__main__":
    main()
