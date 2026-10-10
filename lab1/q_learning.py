"""时序差分动作值学习 —— 强化学习实验（一）任务 4。

在 5×5 栅格上用 Q-learning 学习动作值函数 Q(s, a)，核心更新式：

    Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]

- 训练阶段：从 B 出发跑 TRAIN_EPISODES 个回合，用 ε-greedy 策略探索，
  ε 从 EPSILON_START 线性衰减到 EPSILON_END；
- 评估阶段：用训练好的 Q 生成策略，从 B 出发跑 EVAL_EPISODES 次试验，
  统计指标与任务三一致（成功率/步数/累计奖励/碰撞/危险/轨迹）。

注意：本环境是确定性的，纯贪心策略下 100 次试验完全一致。为得到有分布的
结果（也贴近「策略偶尔出错」的现实），评估默认用 ε = EVAL_EPSILON 的
ε-greedy；同时额外报告纯贪心的确定性结果。

运行：uv run python q_learning.py
"""

# 允许类型标注使用现代写法
from __future__ import annotations

import csv  # 评估明细写入 CSV
import random  # 独立的随机数发生器（ε-greedy 的探索用）
from pathlib import Path  # 输出路径

import matplotlib

matplotlib.use("Agg")  # 无 GUI 后端

import matplotlib.pyplot as plt  # 绘图
import numpy as np  # Q 表用 numpy 数组存储

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gridworld import ACTIONS, ACTION_DELTAS, GridWorld  # 环境、动作集合与动作增量
from random_policy import plot_trajectories, run_episode, summarize  # 复用评估工具

ALPHA = 0.1  # 学习率 α：每次更新朝 TD 目标移动的比例
GAMMA = 0.9  # 折扣因子 γ：未来奖励的折现率
EPSILON_START = 1.0  # 训练初始 ε=1：完全随机探索
EPSILON_END = 0.05  # 训练末尾 ε=0.05：主要利用、少量探索
TRAIN_EPISODES = 500  # 训练回合数
TRAIN_MAX_STEPS = 200  # 训练时每回合步数上限
EVAL_EPISODES = 100  # 评估试验次数（与任务三一致）
EVAL_MAX_STEPS = 1000  # 评估时每回合步数上限（足够大，保证能走完全程）
EVAL_EPSILON = 0.1  # 评估用的 ε（0.1 的 ε-greedy 会产生轻微波动）
SEED = 42  # 随机种子，保证可复现
OUTPUT_DIR = Path("outputs")  # 输出目录


def greedy_action(q: np.ndarray, state: tuple[int, int]) -> int:
    """贪心动作：取当前状态下 Q 值最大的动作（并列时取序号最小的）。"""
    return int(np.argmax(q[state[0], state[1]]))  # 在 4 个动作的 Q 值里取最大者


def epsilon_greedy_action(q: np.ndarray, state: tuple[int, int], epsilon: float, rng: random.Random) -> int:
    """ε-greedy：以概率 ε 随机探索，否则贪心利用。"""
    if rng.random() < epsilon:  # 以 ε 的概率
        return rng.choice(ACTIONS)  # 均匀随机选一个动作（探索）
    return greedy_action(q, state)  # 否则选 Q 最大的动作（利用）


def train(
    env: GridWorld,
    *,
    alpha: float = ALPHA,  # 学习率
    gamma: float = GAMMA,  # 折扣因子
    epsilon_start: float = EPSILON_START,  # ε 初值
    epsilon_end: float = EPSILON_END,  # ε 终值
    episodes: int = TRAIN_EPISODES,  # 训练回合数
    max_steps: int = TRAIN_MAX_STEPS,  # 每回合步数上限
    seed: int = SEED,  # 随机种子
) -> tuple[np.ndarray, list[int]]:
    """Q-learning 训练，返回 (Q 表, 每个训练回合的步数历史)。

    Q 表形状 (height, width, 4)，即每个格子 4 个动作各一个值。
    """
    rng = random.Random(seed)  # 独立随机源：探索动作与全局随机互不干扰
    q = np.zeros((env.height, env.width, len(ACTIONS)))  # Q 表初始全 0（无先验知识）
    steps_history: list[int] = []  # 记录每回合实际步数，用于画训练曲线

    for episode in range(episodes):  # 外层循环：一个个训练回合
        # ε 随回合数线性衰减：episode=0 时 ε=1.0，最后一个回合时 ε=0.05
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * episode / max(1, episodes - 1)
        s = env.reset()  # 每个回合都从起点 B 重新开始
        steps = 0  # 本回合已走步数
        for _ in range(max_steps):  # 内层循环：回合内一步步交互
            a = epsilon_greedy_action(q, s, epsilon, rng)  # 按 ε-greedy 选动作
            s_next, r, done, _ = env.step(a)  # 执行动作，观察下一状态与奖励
            # 终止状态的 TD 目标不 bootstrap（没有后续动作）。
            # 非终止时取下一状态所有动作 Q 的最大值（Q-learning 的 max 备份）
            bootstrap = 0.0 if done else gamma * float(np.max(q[s_next[0], s_next[1]]))
            # TD 更新：Q ← Q + α[r + γ·max Q(s',·) − Q(s,a)]
            # r + bootstrap 是 TD 目标；括号里是 TD 误差（目标与当前估计之差）
            q[s[0], s[1], a] += alpha * (r + bootstrap - q[s[0], s[1], a])
            s = s_next  # 前进到下一状态
            steps += 1  # 步数 +1
            if done:  # 到达目标，本回合结束
                break
        steps_history.append(steps)  # 记下本回合用了多少步

    return q, steps_history  # 学到的 Q 表 + 步数历史


def make_policy(q: np.ndarray, epsilon: float, rng: random.Random):
    """由 Q 表生成策略函数：epsilon=0 为纯贪心，否则为 ε-greedy。"""

    def policy(state: tuple[int, int]) -> int:
        # 策略就是一个「状态 → 动作」的函数，供 run_episode 调用
        return epsilon_greedy_action(q, state, epsilon, rng)

    return policy  # 返回闭包，把 q/epsilon/rng 一起带出去


def save_episodes_csv(episodes: list[dict], path: Path) -> None:
    # 把评估的每回合明细写入 CSV（字段与任务三一致，便于对比）
    fields = ["episode", "success", "steps", "total_reward", "n_boundary", "n_obstacle", "n_danger"]
    with open(path, "w", newline="") as f:  # newline="" 避免 Windows 风格空行
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()  # 表头
        for i, e in enumerate(episodes, 1):  # 回合编号从 1 开始
            writer.writerow({k: e[k] for k in fields if k != "episode"} | {"episode": i})


def plot_learning_curve(steps_history: list[int], path: Path) -> None:
    """训练曲线：每回合步数（原始 + 滑动平均）。"""
    window = 20  # 滑动平均窗口：抹平单回合波动，看清整体趋势
    # np.convolve 做滑动平均：每点取前后共 window 个步数的均值
    smoothed = np.convolve(steps_history, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(7, 4))
    # 浅蓝细线：每一回合的原始步数；红线：20 回合滑动平均
    ax.plot(steps_history, color="lightsteelblue", linewidth=0.8, label="每回合步数")
    ax.plot(range(window - 1, len(steps_history)), smoothed, color="tab:red", linewidth=1.8, label=f"{window} 回合滑动平均")
    ax.set_xlabel("训练回合")
    ax.set_ylabel("到达目标（或超时）所用步数")
    ax.set_title("Q-learning 训练曲线")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_value_and_policy(env: GridWorld, q: np.ndarray, path: Path) -> None:
    """可视化各状态价值 V(s)=max_a Q(s,a) 与贪心策略方向。"""
    v = np.max(q, axis=2)  # 状态价值 V(s)：该格子 4 个动作 Q 值的最大者
    # 障碍物格子不可进入，用布尔矩阵标记，画图时把它们遮住
    obstacle = np.array([[env.grid[r][c] == "O" for c in range(env.width)] for r in range(env.height)])
    v_masked = np.ma.masked_where(obstacle, v)  # 掩码数组：只可视化非障碍格子

    fig, ax = plt.subplots(figsize=(6.4, 6))  # 画布
    im = ax.imshow(v_masked, cmap="viridis")  # 热图：颜色越亮价值越高
    fig.colorbar(im, ax=ax, fraction=0.046, label="V(s) = max_a Q(s, a)")  # 颜色条

    for r in range(env.height):  # 逐格叠加数字与箭头
        for c in range(env.width):
            if obstacle[r, c]:  # 障碍格跳过
                continue
            # 在格子偏上位置写该状态的价值数值（保留 1 位小数）
            ax.text(c, r - 0.28, f"{v[r, c]:.1f}", ha="center", va="center", color="white", fontsize=9)
            dr, dc = ACTION_DELTAS[greedy_action(q, (r, c))]  # 贪心动作对应的方向增量
            # 从格心向贪心方向画一个小箭头（长 0.32 格）
            ax.annotate("", xy=(c + 0.32 * dc, r + 0.32 * dr), xytext=(c, r),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6))
            if env.grid[r][c] == "T":  # 目标格标 T
                ax.text(c, r + 0.25, "T", ha="center", va="center", color="lime", fontsize=12, weight="bold")
            if env.grid[r][c] == "B":  # 起点格标 B
                ax.text(c, r + 0.25, "B", ha="center", va="center", color="cyan", fontsize=12, weight="bold")
            if env.grid[r][c] == "D":  # 危险区标 D
                ax.text(c, r + 0.25, "D", ha="center", va="center", color="red", fontsize=12, weight="bold")

    ax.set_xticks(range(env.width))  # 坐标刻度：0..4
    ax.set_yticks(range(env.height))
    ax.set_title("Q 学习得到的各状态价值与贪心策略")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report_eval(name: str, episodes: list[dict]) -> dict:
    # 打印一组评估试验的汇总指标（复用任务三的 summarize）
    s = summarize(episodes)
    print(f"[{name}] 成功率 {s['success_rate']:.0%}  平均步数 {s['avg_steps']:.1f}  "
          f"平均累计奖励 {s['avg_reward']:.2f}  边界 {s['avg_boundary']:.2f}  "
          f"障碍 {s['avg_obstacle']:.2f}  危险 {s['avg_danger']:.2f}")
    return s


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)  # 确保输出目录存在
    env = GridWorld()  # 默认布局环境

    q, steps_history = train(env)  # 训练：得到 Q 表和每回合步数
    np.save(OUTPUT_DIR / "q_table.npy", q)  # 保存 Q 表（npy 二进制，便于复查）
    plot_learning_curve(steps_history, OUTPUT_DIR / "q_learning_curve.png")  # 训练曲线
    plot_value_and_policy(env, q, OUTPUT_DIR / "q_value_policy.png")  # 价值+策略图

    # 评估 A：ε-greedy(ε=EVAL_EPSILON)，100 次试验（有分布，贴近 README 的记录要求）
    policy = make_policy(q, EVAL_EPSILON, random.Random(SEED))  # ε=0.1 的策略
    episodes = [run_episode(env, policy, EVAL_MAX_STEPS) for _ in range(EVAL_EPISODES)]
    report_eval(f"ε-greedy ε={EVAL_EPSILON}", episodes)  # 打印汇总
    save_episodes_csv(episodes, OUTPUT_DIR / "q_policy_episodes.csv")  # 明细存 CSV

    plot_trajectories(env, episodes, 10, OUTPUT_DIR / "q_policy_trajectories.png",
                      title="Q 策略成功轨迹")  # 画 10 条成功轨迹

    # 评估 B：纯贪心（本环境确定性 ⇒ 100 次试验完全相同，报告最优路径指标）
    greedy_episodes = [run_episode(env, make_policy(q, 0.0, random.Random(SEED)), EVAL_MAX_STEPS)
                       for _ in range(EVAL_EPISODES)]
    report_eval("纯贪心", greedy_episodes)  # 应得 8 步、零碰撞
    print(f"  贪心轨迹步数 = {greedy_episodes[0]['steps']}（理论最短 8 步）")

    print(f"输出目录：{OUTPUT_DIR}/  q_table.npy, q_learning_curve.png, q_value_policy.png, "
          f"q_policy_episodes.csv, q_policy_trajectories.png")


if __name__ == "__main__":  # 直接运行本文件时执行训练+评估
    main()
