"""四状态 MDP 折扣因子扫描 —— 任务一的补充分析。

对 README 图 1 的四状态链，取一组折扣因子 γ，分别用线性法与迭代法求解
状态值函数 V = (I − γP)⁻¹r，观察 γ 对结果的影响：

- 价值排序：γ 小时价值排序与即时奖励排序一致（"近视"）；γ 大时"跳板"
  状态 S3 反超即时奖励最高的 S2（"远视"），临界点用二分法精确求出；
- 价值尺度：V(s) ≈ g/(1−γ) + h(s)，其中 g 为稳态分布下的单位步平均奖励
  （整条链的"奖励速率"），h(s) 为与 γ 基本无关的常数偏置；
- 计算代价：迭代法收敛速度由压缩系数 γ 决定，γ→1 时迭代次数近似以
  1/(1−γ) 增长；线性法求解时间与 γ 无关。

输出：outputs/analysis/mdp_gamma_sweep.csv（每个 γ 一行）
      outputs/analysis/mdp_gamma.png（三个面板：原始价值 / 减去尺度主项的偏置 / 迭代次数）
运行：uv run python sweep_mdp_gamma.py
"""

# 允许类型标注使用现代写法
from __future__ import annotations

import csv  # 每个 γ 的结果写成一行
from pathlib import Path  # 输出路径

import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境下用非交互后端

import matplotlib.pyplot as plt  # 绘图（须在 use("Agg") 之后导入）
import numpy as np  # 数值计算

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 负号用 ASCII 减号渲染

import mdp  # 复用任务一的转移矩阵、奖励与两种解法

GAMMA_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]  # 扫描的折扣因子（与分析一相同的网格）
OUTPUT_DIR = Path("outputs") / "analysis"  # 与其他分析结果放在一起


def stationary_distribution() -> tuple[np.ndarray, float]:
    """求稳态分布 π（满足 π = πP）与长期平均每步奖励 g = π·r。

    稳态分布刻画"长期来看每条状态停留的时间比例"，是理解 V 值尺度
    （V ≈ g/(1−γ) + 偏置）的关键量。
    """
    p = mdp.transition_matrix()  # 4×4 转移矩阵 P
    n = len(mdp.STATES)  # 状态数
    # π(P − I) = 0 且 Σπ = 1：把归一化约束作为第 n+1 行凑成方阵，用最小二乘求解
    a = np.vstack([p.T - np.eye(n), np.ones(n)])  # 5×4 方程组
    b = np.array([0.0] * n + [1.0])  # 右端项：前 4 行 =0，末行 =1
    pi = np.linalg.lstsq(a, b, rcond=None)[0]  # 最小二乘解即稳态分布
    return pi, float(pi @ mdp.rewards())  # 同时返回平均每步奖励 g


def crossover_gamma() -> float:
    """二分法求 V(S3) 反超 V(S2) 的临界 γ（即 V(S3) − V(S2) = 0 的根）。

    由 V(S3) = 3 + γ·V(S2) 可知反超条件为 V(S2) < 3/(1−γ)：
    γ 小时下一站价值被大幅折现，γ 大时"接力位置"才体现出优势。
    """

    def diff(gamma: float) -> float:
        # 差值：>0 表示 S3 价值更高
        v = mdp.solve_linear(gamma)
        return float(v[2] - v[1])

    lo, hi = 0.0, 0.999  # diff(0) = 3 − 5 < 0，diff(0.999) > 0，两端异号
    for _ in range(60):  # 60 次二分足以到机器精度
        mid = (lo + hi) / 2
        if diff(mid) >= 0:  # 中点已反超：根在左半区
            hi = mid
        else:  # 未反超：根在右半区
            lo = mid
    return (lo + hi) / 2


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在

    pi, g = stationary_distribution()  # 稳态分布与平均奖励速率
    print(f"稳态分布 π = {pi.round(4)}  （S1, S2, S3, S4 的时间占比）")
    print(f"长期平均奖励 g = {g:.4f} 分/步")

    rows: list[dict] = []  # 每个 γ 一行结果
    for gamma in GAMMA_GRID:  # 逐个 γ 求解
        v_linear = mdp.solve_linear(gamma)  # 线性法（精确解）
        v_iter, iterations = mdp.solve_iterative(gamma)  # 迭代法（含迭代次数）
        max_err = float(np.max(np.abs(v_linear - v_iter)))  # 两法最大分量差
        base = g / (1 - gamma)  # 尺度主项 g/(1−γ)
        row = {  # 记录该 γ 的全部结果
            "gamma": gamma,
            **{f"V_S{i + 1}": round(float(v), 6) for i, v in enumerate(v_linear)},  # V(S1)..V(S4)
            "iterations": iterations,  # 迭代法收敛所用次数
            "max_error": max_err,  # 迭代解与线性解的最大误差
            "base_g/(1-gamma)": round(base, 4),  # 尺度主项
            **{f"bias_S{i + 1}": round(float(v) - base, 4) for i, v in enumerate(v_linear)},  # 偏置 h(s)
        }
        rows.append(row)
        print(f"  γ={gamma:<5} V = {np.round(v_linear, 3)}  迭代 {iterations:>5} 次  "
              f"最大误差 {max_err:.2e}  V−g/(1−γ) = {np.round(v_linear - base, 2)}")

    csv_path = OUTPUT_DIR / "mdp_gamma_sweep.csv"  # 明细 CSV 路径
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cross = crossover_gamma()  # 反超临界点（绘图与报告用）
    print(f"\nV(S3) 反超 V(S2) 的临界折扣因子 γ ≈ {cross:.4f}")

    # ---- 图：三个面板共同展示 γ 的影响 ----
    # 面板 1：V(s) 原始尺度（对数纵轴）——γ→1 时价值量级快速增长；
    # 面板 2：V(s) − g/(1−γ)——减去尺度主项后，S3/S2 的排序反转清晰可见，
    #         且 γ 较大时四条曲线趋稳（偏置与 γ 基本无关）；
    # 面板 3：迭代次数——随 γ→1 近似以 1/(1−γ) 增长。
    gammas = [r["gamma"] for r in rows]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 3.8))

    for i, state in enumerate(mdp.STATES):  # 面板 1：原始价值，对数纵轴
        ax1.semilogy(gammas, [r[f"V_S{i + 1}"] for r in rows], marker="o", label=f"V({state})")
    ax1.axvline(cross, color="gray", linestyle="--", linewidth=1)  # 反超临界线
    ax1.set_xlabel("折扣因子 γ")
    ax1.set_ylabel("V(s)（对数轴）")
    ax1.set_title("价值尺度随 γ→1 快速增长")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize="small", loc="upper left")

    for i, state in enumerate(mdp.STATES):  # 面板 2：减去尺度主项的偏置
        ax2.plot(gammas, [r[f"bias_S{i + 1}"] for r in rows], marker="o", label=f"V({state})−g/(1−γ)")
    ax2.axvline(cross, color="gray", linestyle="--", linewidth=1)  # 反超临界线
    ax2.axhline(0, color="gray", linewidth=0.8)  # 零基准线
    ax2.annotate(f"γ≈{cross:.2f}：\nV(S3) 反超 V(S2)", xy=(cross, 1.41), xytext=(0.30, 0.85),
                 fontsize=9, arrowprops=dict(arrowstyle="->", color="gray", lw=1))
    ax2.set_xlabel("折扣因子 γ")
    ax2.set_ylabel("V(s) − g/(1−γ)")
    ax2.set_title("减去尺度主项后的偏置（排序反转）")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize="small", loc="lower right")

    ax3.plot(gammas, [r["iterations"] for r in rows], marker="s", color="tab:red")
    for gm, it in zip(gammas, [r["iterations"] for r in rows]):  # 逐点标注次数
        ax3.annotate(str(it), (gm, it), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=9, color="tab:red")
    ax3.set_xlabel("折扣因子 γ")
    ax3.set_ylabel("迭代次数（容差 1e-10）")
    ax3.set_title("迭代次数随 γ→1 近似以 1/(1−γ) 增长")
    ax3.grid(alpha=0.3)

    fig.savefig(OUTPUT_DIR / "mdp_gamma.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"结果已写入 {csv_path} 与 {OUTPUT_DIR / 'mdp_gamma.png'}")


if __name__ == "__main__":  # 直接运行本文件时执行扫描
    main()
