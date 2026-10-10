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

# 允许类型标注使用现代写法
from __future__ import annotations

import csv  # 把每回合明细写成 CSV，方便复核
import random  # 随机数：随机策略选动作 + 固定种子保证可复现
from pathlib import Path  # 用 Path 组织输出文件的路径

import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境下用非交互后端，避免依赖 Tk/Tcl

import matplotlib.pyplot as plt  # 绘图（必须在 use("Agg") 之后导入）

# 指定可用的中文字体，避免图中的中文/负号显示为方框（tofu）。
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 负号用 ASCII 减号渲染，防止缺字形

from gridworld import ACTIONS, GridWorld  # 环境与动作集合

N_EPISODES = 100  # 试验次数（README 要求从 B 出发执行 100 次）
MAX_STEPS = 50  # 每回合步数上限（不大于 1000 步，这里取 50 便于观察失败情形）
N_TRAJECTORIES = 10  # 轨迹图中最多画多少条成功轨迹（n 自定）
SEED = 42  # 全局随机种子：换一个种子会得到不同的具体结果
OUTPUT_DIR = Path("outputs")  # 结果输出目录（CSV + 图片）


def random_policy(state: tuple[int, int]) -> int:
    """均匀随机策略：不关心当前状态，四个动作等概率 0.25。"""
    return random.choice(ACTIONS)  # 从 (上,下,左,右) 中等概率抽一个


def run_episode(env: GridWorld, policy, max_steps: int = MAX_STEPS) -> dict:
    """按给定策略跑一个回合，返回该回合的统计字典（含轨迹坐标序列）。"""
    state = env.reset()  # 把智能体放回起点 B，得到初始状态
    total_reward = 0.0  # 累计奖励（未折扣，直接相加）
    n_boundary = n_obstacle = n_danger = 0  # 三类事件计数器，初始化为 0
    trajectory = [state]  # 轨迹坐标序列，先记下起点
    success = False  # 是否在本回合到达目标 T

    for _ in range(max_steps):  # 最多走 max_steps 步，或中途 done 提前结束
        state, reward, done, info = env.step(policy(state))  # 策略选动作，环境走一步
        trajectory.append(state)  # 记录走到的每个格子
        total_reward += reward  # 累加这一步的奖励
        event = info["event"]  # 环境返回的事件类型，用于分类统计
        if event == "boundary":  # 撞边界
            n_boundary += 1
        elif event == "obstacle":  # 撞障碍物
            n_obstacle += 1
        elif event == "danger":  # 进入危险区 D（不终止）
            n_danger += 1
        elif event == "goal":  # 到达目标 T
            success = True
        if done:  # 只有到达目标时 done=True，回合立即结束
            break

    return {  # 返回本回合的完整记录，后续统计/绘图都用它
        "success": success,  # 是否成功
        "steps": len(trajectory) - 1,  # 实际执行的动作步数
        "total_reward": total_reward,  # 未折扣的累计奖励（本任务无学习，γ 不参与）
        "n_boundary": n_boundary,  # 边界碰撞次数
        "n_obstacle": n_obstacle,  # 障碍物碰撞次数
        "n_danger": n_danger,  # 进入危险区次数
        "trajectory": trajectory,  # 轨迹坐标序列（画图用）
    }


def summarize(episodes: list[dict]) -> dict:
    """汇总所有回合，返回打印和绘图所需的统计量。"""
    n = len(episodes)  # 回合总数
    successes = [e for e in episodes if e["success"]]  # 只筛出成功的回合

    def avg(key: str, subset: list[dict] | None = None) -> float:
        # 小工具函数：对一个列表的指定字段求平均；subset 为空时用全部回合
        data = subset if subset is not None else episodes
        return sum(e[key] for e in data) / len(data) if data else float("nan")  # 空列表返回 nan

    return {  # 汇总字典：报告表格里的每个指标都来自这里
        "n": n,  # 回合总数
        "successes": len(successes),  # 成功次数
        "success_rate": len(successes) / n,  # 成功率
        "avg_steps": avg("steps"),  # 平均步数（全部回合）
        "avg_steps_success": avg("steps", successes),  # 平均步数（仅成功回合）
        "avg_reward": avg("total_reward"),  # 平均累计奖励
        "avg_boundary": avg("n_boundary"),  # 平均边界碰撞
        "avg_obstacle": avg("n_obstacle"),  # 平均障碍物碰撞
        "avg_danger": avg("n_danger"),  # 平均进入危险区
    }


def plot_trajectories(env: GridWorld, episodes: list[dict], n: int, path: Path,
                      title: str = "随机策略成功轨迹") -> None:
    """把前 n 条成功轨迹叠加到栅格图上，保存为 PNG。title 用于区分随机/Q 策略。"""
    successes = [e for e in episodes if e["success"]][:n]  # 取名次最前的 n 条成功回合
    if not successes:  # 一条成功都没有时无法画轨迹图
        print("没有成功到达目标的轨迹，跳过绘图。")
        return

    # 每种格子对应的底色：障碍黑、危险红、目标绿、起点浅蓝、空地白
    cell_colors = {"O": "black", "D": "red", "T": "green", "B": "lightblue", ".": "white"}
    fig, ax = plt.subplots(figsize=(6, 6))  # 6×6 英寸的画布

    # 画每个格子的底色（行=纵坐标，列=横坐标；invert_yaxis 让第 0 行在上方）。
    for r in range(env.height):  # 遍历每一行
        for c in range(env.width):  # 遍历每一列
            ch = env.grid[r][c]  # 该格子的标记字符
            # 在 (c, r) 处画一个 1×1 的彩色方块表示该格子
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=cell_colors[ch], edgecolor="gray"))

    # 每条成功轨迹画成一条折线，点落在格子中心。
    for i, ep in enumerate(successes):
        xs = [c + 0.5 for (_, c) in ep["trajectory"]]  # 轨迹各点的列坐标（+0.5 移到格心）
        ys = [r + 0.5 for (r, _) in ep["trajectory"]]  # 轨迹各点的行坐标
        ax.plot(xs, ys, marker="o", markersize=3, alpha=0.7, label=f"轨迹 {i + 1}")

    ax.set_xlim(0, env.width)  # 横轴范围 [0, 5)
    ax.set_ylim(0, env.height)  # 纵轴范围 [0, 5)
    ax.invert_yaxis()  # 反转纵轴：让第 0 行画在最上方（图像坐标系）
    ax.set_xticks([c + 0.5 for c in range(env.width)])  # 刻度画在格子中心
    ax.set_xticklabels(range(env.width))  # 刻度标签 0..4
    ax.set_yticks([r + 0.5 for r in range(env.height)])
    ax.set_yticklabels(range(env.height))
    ax.set_aspect("equal")  # 等比例：格子是正方形
    ax.set_title(f"{title}（共 {len(successes)} 条）")  # 标题带轨迹条数
    ax.legend(fontsize="small")  # 图例：轨迹 1..n
    fig.savefig(path, dpi=150, bbox_inches="tight")  # 存成 PNG
    plt.close(fig)  # 释放画布，防止内存累积


def main() -> None:
    random.seed(SEED)  # 固定随机种子：每次运行结果可复现
    OUTPUT_DIR.mkdir(exist_ok=True)  # 确保输出目录存在

    env = GridWorld()  # 创建默认布局的环境
    # 跑 N_EPISODES 个回合；每个回合用默认步数上限 MAX_STEPS
    episodes = [run_episode(env, random_policy) for _ in range(N_EPISODES)]

    s = summarize(episodes)  # 汇总统计
    print(f"随机策略实验：{N_EPISODES} 次试验，每次最多 {MAX_STEPS} 步")
    print(f"  到达目标: {s['successes']}/{s['n']}  成功率 = {s['success_rate']:.2%}")
    print(f"  平均步数: {s['avg_steps']:.1f}（成功回合 {s['avg_steps_success']:.1f}）")
    print(f"  平均累计奖励: {s['avg_reward']:.2f}")
    print(
        f"  平均边界碰撞 {s['avg_boundary']:.2f}  "
        f"平均障碍碰撞 {s['avg_obstacle']:.2f}  "
        f"平均进入危险 {s['avg_danger']:.2f}"
    )

    csv_path = OUTPUT_DIR / "random_policy_episodes.csv"  # 明细文件路径
    with open(csv_path, "w", newline="") as f:  # 打开写入（newline="" 避免空行）
        # 每回合写一行：成功与否、步数、累计奖励、三类事件次数
        fields = ["episode", "success", "steps", "total_reward", "n_boundary", "n_obstacle", "n_danger"]
        writer = csv.DictWriter(f, fieldnames=fields)  # 字典→CSV 行
        writer.writeheader()  # 写表头
        for i, e in enumerate(episodes, 1):  # 回合编号从 1 开始
            # 从回合字典中挑出所需字段，并补上 episode 编号后写入
            writer.writerow({k: e[k] for k in fields if k != "episode"} | {"episode": i})
    print(f"  每回合明细已写入 {csv_path}")

    plot_path = OUTPUT_DIR / "random_policy_trajectories.png"  # 轨迹图路径
    plot_trajectories(env, episodes, N_TRAJECTORIES, plot_path)  # 画前 N 条成功轨迹
    print(f"  轨迹图已保存 {plot_path}")


if __name__ == "__main__":  # 直接运行本文件时执行实验
    main()
