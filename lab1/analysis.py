"""分析实验 —— 强化学习实验（一）「分析要求」的实现。

对应 README「三、分析要求」与模板中的分析条目，逐个完成：

1. 改变折扣因子 γ，观察对成功率的影响（gamma_sweep）；
2. 各状态价值可视化（由 q_learning.py 的 q_value_policy.png 给出，这里补充不同 γ 的价值）；
3. 改变奖励设置，观察对成功率和行为策略（是否穿行危险区）的影响（reward_sweep）；
4. 对比随机策略与基于动作值函数的策略（compare_random_vs_q）；
5. 环境扰动：改变起点、移动障碍物、增/减障碍物后，沿用原策略各跑 100 次（environment_shifts）。

所有结果写入 outputs/analysis/。运行：uv run python analysis.py
"""

from __future__ import annotations

import csv  # 每个分析的结果写成 CSV
import random  # 随机种子（评估随机策略时用）
from pathlib import Path  # 输出路径

import matplotlib

matplotlib.use("Agg")  # 无 GUI 后端（在导入 pyplot 前设置）

import matplotlib.pyplot as plt  # 绘图
import numpy as np  # 数值计算（取 max、误差等）

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示

from gridworld import ACTIONS, GridWorld  # 环境（ACTIONS 供绘图/校验用）
from q_learning import make_policy, train  # Q-learning 训练与策略生成
from random_policy import MAX_STEPS as RANDOM_POLICY_MAX_STEPS, random_policy, run_episode, summarize

OUTPUT_DIR = Path("outputs") / "analysis"  # 本文件所有结果的输出目录
EVAL_EPISODES = 100  # 每项实验的评估次数（与任务三/四一致）
EVAL_MAX_STEPS = 1000  # 评估每回合步数上限（足够大，允许策略走完全程）
SEED = 42  # 统一随机种子

GAMMA_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]  # 分析 1：扫描的折扣因子取值

REWARD_SETS = {  # 分析 3：三套奖励配置（只改危险区惩罚，其余不变）
    "default": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-5.0, danger_reward=-10.0),
    "mild_danger": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-5.0, danger_reward=-1.0),
    "harsh_danger": dict(goal_reward=10.0, step_reward=-1.0, collision_reward=-5.0, danger_reward=-50.0),
}

LAYOUT = (  # 基准布局（与 gridworld.默认布局相同，这里复制一份便于对照扰动）
    "B....",
    ".OO..",
    ".....",
    "..O.D",
    "O...T",
)
# 环境扰动：每次只改一项（起点、障碍物位置、障碍物数量）。
ENV_VARIANTS = {
    "原始环境": LAYOUT,  # 对照组
    "起点改为右上角": (  # 扰动 1：B 挪到 (0,4)，路径不受障碍影响
        "....B",
        ".OO..",
        ".....",
        "..O.D",
        "O...T",
    ),
    "障碍物(1,1)移到(2,1)": (  # 扰动 2：把挡在最优路径上的障碍挪位，堵住去路
        "B....",
        "..O..",
        ".O...",
        "..O.D",
        "O...T",
    ),
    "增加障碍物(4,2)": (  # 扰动 3：在底部通道加一个障碍
        "B....",
        ".OO..",
        ".....",
        "..O.D",
        "O.O.T",
    ),
    "减少障碍物(3,2)": (  # 扰动 4：拿掉一个不在最优路径上的障碍
        "B....",
        ".OO..",
        ".....",
        "....D",
        "O...T",
    ),
}


def evaluate(env: GridWorld, policy, episodes: int = EVAL_EPISODES, max_steps: int = EVAL_MAX_STEPS) -> dict:
    """按给定策略跑若干回合并汇总指标。"""
    eps = [run_episode(env, policy, max_steps) for _ in range(episodes)]  # 逐回合采样
    return summarize(eps)  # 复用任务三的汇总函数


def trajectory_hits_danger(env: GridWorld, policy, max_steps: int = EVAL_MAX_STEPS) -> bool:
    """判断策略轨迹是否经过危险区（用于「改变奖励 → 行为策略变化」）。"""
    ep = run_episode(env, policy, max_steps)  # 跑一个回合（确定性策略下足够）
    # 轨迹中任一坐标的格子标记是 D，就说明穿行了危险区
    return any(env.grid[r][c] == "D" for (r, c) in ep["trajectory"])


def gamma_sweep() -> None:
    print("\n=== 分析 1：折扣因子 γ 对成功率的影响 ===")
    rows = []  # 每个 γ 一行结果
    for gamma in GAMMA_GRID:  # 逐个 γ 训练并评估
        env = GridWorld()  # 每个 γ 用全新环境（避免状态残留）
        q, _ = train(env, gamma=gamma, seed=SEED)  # 用该 γ 训练 Q 表
        # 确定性贪心：成功率即「是否在步数上限内到达目标」。
        s = evaluate(env, make_policy(q, 0.0, random.Random(SEED)))
        rows.append({  # 记录该 γ 的关键指标
            "gamma": gamma,  # 折扣因子
            "success_rate": s["success_rate"],  # 贪心策略成功率
            "avg_steps": s["avg_steps"],  # 平均步数
            "avg_reward": s["avg_reward"],  # 平均累计奖励
            "V_start": float(np.max(q[env.start[0], env.start[1]])),  # 起点的状态价值
        })
        print(f"  γ={gamma:<5} 成功率 {s['success_rate']:>6.0%}  平均步数 {s['avg_steps']:6.1f}  "
              f"平均奖励 {s['avg_reward']:7.2f}  V(起点) {rows[-1]['V_start']:7.3f}")

    with open(OUTPUT_DIR / "gamma_sweep.csv", "w", newline="") as f:  # 结果存 CSV
        writer = csv.DictWriter(f, fieldnames=["gamma", "success_rate", "avg_steps", "avg_reward", "V_start"])
        writer.writeheader()
        writer.writerows(rows)

    gammas = [r["gamma"] for r in rows]  # 画图用的横轴
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))  # 左成功率、右起点价值
    ax1.plot(gammas, [r["success_rate"] * 100 for r in rows], marker="o", color="tab:blue")
    ax1.set_xlabel("折扣因子 γ")
    ax1.set_ylabel("成功率（%，贪心策略）")
    ax1.set_ylim(-5, 105)  # 固定纵轴范围，便于阅读
    ax1.set_title("折扣因子对成功率的影响")
    ax1.grid(alpha=0.3)  # 淡网格线
    ax2.plot(gammas, [r["V_start"] for r in rows], marker="s", color="tab:red")
    ax2.set_xlabel("折扣因子 γ")
    ax2.set_ylabel("V(起点)")
    ax2.set_title("折扣因子对起点价值的影响")
    ax2.grid(alpha=0.3)
    fig.savefig(OUTPUT_DIR / "gamma_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)  # 关掉画布释放内存


def reward_sweep() -> None:
    print("\n=== 分析 3：改变奖励设置对成功率与行为策略的影响 ===")
    rows = []  # 每套奖励配置一行
    for name, rewards in REWARD_SETS.items():  # 遍历 default / mild / harsh
        env = GridWorld(**rewards)  # 用该奖励配置建环境
        q, _ = train(env, seed=SEED)  # 在该环境上训练 Q
        policy = make_policy(q, 0.0, random.Random(SEED))  # 贪心策略
        s = evaluate(env, policy)  # 评估指标
        through_danger = trajectory_hits_danger(env, policy)  # 是否穿行危险区
        rows.append({  # 记录一行结果（含奖励配置本身，便于对照）
            "reward_set": name,
            **{k: v for k, v in rewards.items()},
            "success_rate": s["success_rate"],
            "avg_steps": s["avg_steps"],
            "avg_reward": s["avg_reward"],
            "path_through_danger": through_danger,
        })
        print(f"  {name:<12} 成功率 {s['success_rate']:>4.0%}  平均步数 {s['avg_steps']:5.1f}  "
              f"平均奖励 {s['avg_reward']:7.2f}  穿行危险区: {'是' if through_danger else '否'}")

    with open(OUTPUT_DIR / "reward_sweep.csv", "w", newline="") as f:  # 存 CSV
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))  # 列名取自第一行
        writer.writeheader()
        writer.writerows(rows)


def compare_random_vs_q() -> None:
    print("\n=== 分析 4+5：随机策略 vs Q 策略对比 ===")
    env = GridWorld()  # 同一环境、同一评估次数下对比
    random.seed(SEED)  # 固定随机策略的随机源
    # 随机策略沿用任务三的实验设置（MAX_STEPS=50），保证与任务三结果一致。
    s_random = evaluate(env, random_policy, max_steps=RANDOM_POLICY_MAX_STEPS)

    q, _ = train(env, seed=SEED)  # 训练 Q 表
    s_q = evaluate(env, make_policy(q, 0.0, random.Random(SEED)))  # 贪心 Q 策略指标

    rows = [  # 两行对照表：随机策略 vs Q 策略
        {"policy": "随机策略", "success_rate": s_random["success_rate"], "avg_steps": s_random["avg_steps"],
         "avg_reward": s_random["avg_reward"], "avg_boundary": s_random["avg_boundary"],
         "avg_obstacle": s_random["avg_obstacle"], "avg_danger": s_random["avg_danger"]},
        {"policy": "Q 策略（贪心）", "success_rate": s_q["success_rate"], "avg_steps": s_q["avg_steps"],
         "avg_reward": s_q["avg_reward"], "avg_boundary": s_q["avg_boundary"],
         "avg_obstacle": s_q["avg_obstacle"], "avg_danger": s_q["avg_danger"]},
    ]
    for r in rows:  # 打印对照
        print(f"  {r['policy']:<12} 成功率 {r['success_rate']:>4.0%}  平均步数 {r['avg_steps']:6.1f}  "
              f"平均奖励 {r['avg_reward']:8.2f}  边界 {r['avg_boundary']:5.2f}  "
              f"障碍 {r['avg_obstacle']:5.2f}  危险 {r['avg_danger']:4.2f}")

    with open(OUTPUT_DIR / "random_vs_q.csv", "w", newline="") as f:  # 对照表存 CSV
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 三个指标各画一个柱状图：成功率、平均步数、平均累计奖励
    metrics = [("成功率(%)", lambda r: r["success_rate"] * 100), ("平均步数", lambda r: r["avg_steps"]),
               ("平均累计奖励", lambda r: r["avg_reward"])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))  # 一行三列子图
    for ax, (title, getter) in zip(axes, metrics):  # 每个子图画一个指标
        ax.bar([r["policy"] for r in rows], [getter(r) for r in rows], color=["tab:gray", "tab:blue"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)  # 只画水平网格线
    fig.suptitle("随机策略与 Q 策略实验结果对比", y=1.04)  # 总标题（抬高避免遮子图）
    fig.savefig(OUTPUT_DIR / "random_vs_q.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def environment_shifts() -> None:
    print("\n=== 分析 5：环境扰动下的策略适应性（沿用原策略，各 100 次）===")
    # 在原始环境上训练一次，之后不再重新学习，直接用于所有扰动环境。
    base_env = GridWorld()
    q, _ = train(base_env, seed=SEED)  # 只训练这一次
    policy = make_policy(q, 0.0, random.Random(SEED))  # 之后固定用这个策略

    rows = []  # 每种扰动一行
    for name, layout in ENV_VARIANTS.items():  # 依次在五种环境下评估
        env = GridWorld(layout=layout)  # 换布局（不改策略、不重新学习）
        s = evaluate(env, policy)  # 用原策略跑 100 次
        rows.append({  # 记录关键指标
            "variant": name,
            "success_rate": s["success_rate"],
            "avg_steps": s["avg_steps"],
            "avg_reward": s["avg_reward"],
            "avg_obstacle": s["avg_obstacle"],  # 障碍碰撞次数最能说明"撞墙"程度
        })
        print(f"  {name:<20} 成功率 {s['success_rate']:>4.0%}  平均步数 {s['avg_steps']:6.1f}  "
              f"平均奖励 {s['avg_reward']:8.2f}  障碍碰撞 {s['avg_obstacle']:5.2f}")

    with open(OUTPUT_DIR / "env_shift.csv", "w", newline="") as f:  # 存 CSV
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 3.6))  # 水平柱状图：各扰动下的成功率
    ax.barh([r["variant"] for r in rows], [r["success_rate"] * 100 for r in rows], color="tab:green")
    ax.set_xlabel("成功率（%）")
    ax.set_xlim(0, 105)
    ax.set_title("环境扰动下原策略的成功率")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(OUTPUT_DIR / "env_shift.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # 创建输出目录
    gamma_sweep()  # 分析 1：折扣因子扫描
    reward_sweep()  # 分析 3：奖励配置对比
    compare_random_vs_q()  # 分析 4：随机 vs Q
    environment_shifts()  # 分析 5：环境扰动
    print(f"\n分析结果已写入 {OUTPUT_DIR}/")


if __name__ == "__main__":  # 直接运行本文件时执行全部分析
    main()
