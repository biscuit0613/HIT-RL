"""lab4 结果汇总与报告图表生成。

读取 outputs/runs/*.json（experiments.py 的产物），生成：
  * outputs/summary.json —— 报告表格用的跨种子统计；
  * outputs/figures/*.png —— 报告第五节全部插图。

运行：uv run python report_tools.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt
import numpy as np
import torch

import car_env
from models import DeltaModel, DirectModel
from train import DEFAULTS, make_data, predict_with

ROOT = Path(__file__).parent
RUNS = ROOT / "outputs" / "runs"
FIGS = ROOT / "outputs" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# 全图统一风格：两种结构的配色在所有图中保持一致，读者不用反复查图例
C_DIRECT = "#d62728"   # 直接模型：红
C_DELTA = "#1f77b4"    # 增量模型：蓝
C_IDENTITY = "#7f7f7f" # 恒等基线：灰
plt.rcParams.update({
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def load(name: str) -> dict:
    return json.loads((RUNS / f"{name}.json").read_text())


def agg(names: list[str], path: str) -> tuple[float, float]:
    """按点号路径（如 one_step.rmse_x）跨种子求均值与标准差。"""
    vals = []
    for nm in names:
        cur = load(nm)
        for key in path.split("."):
            cur = cur[key]
        vals.append(cur)
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


# ----------------------------------------------------------------------
# 恒等基线：ŝ_{t+1} = s_t（"什么都不预测"的参照物）
# ----------------------------------------------------------------------
def identity_baseline(seed: int = 0, n_data: int = DEFAULTS["n_data"], horizon=50, n_traj=500):
    """一步 RMSE 与滚动 RMSE 曲线（把上一时刻状态原样当作下一时刻状态）。

    直接模型若只学会"复述输入"就落在这里；用它作参照，才能说清两种
    结构各自从基线提升了多少。滚动部分误差同样逐步累积（速度不衰减、
    位置按 v·dt 线性漂移），是理解误差累积的直觉锚点。
    """
    test_z, test_s = make_data(n_data, seed)[2]
    err = test_s - test_z[:, :2]
    rmse = err.numpy().T
    rmse1 = np.sqrt((rmse ** 2).mean(axis=1))  # [一步x, 一步v]

    rng = np.random.default_rng(seed + 7777)  # 与 train.evaluate_rollout 同流
    x0 = rng.uniform(*car_env.X_RANGE, n_traj)
    v0 = rng.uniform(*car_env.V_RANGE, n_traj)
    us = rng.uniform(*car_env.U_RANGE, (n_traj, horizon))
    ex_x, ex_v = [], []
    for i in range(n_traj):
        true = car_env.rollout_true(x0[i], v0[i], us[i])
        pred = np.repeat(true[:1], horizon + 1, axis=0)  # 恒等：预测=初始状态
        d = pred - true
        ex_x.append(d[:, 0]); ex_v.append(d[:, 1])
    rx = np.sqrt((np.stack(ex_x) ** 2).mean(axis=0))
    rv = np.sqrt((np.stack(ex_v) ** 2).mean(axis=0))
    return {"rmse_x": float(rmse1[0]), "rmse_v": float(rmse1[1]),
            "rollout_x": rx.tolist(), "rollout_v": rv.tolist()}


# ----------------------------------------------------------------------
# 图 1：训练曲线（验证集原始单位 RMSE，log 纵轴）
# ----------------------------------------------------------------------
def fig_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for ax, key, label in zip(axes, ("val_rmse_x", "val_rmse_v"), ("位置 x", "速度 v")):
        for mode, color, names in (("direct", C_DIRECT, [f"baseline_direct_s{s}" for s in range(5)]),
                                   ("delta", C_DELTA, [f"baseline_delta_s{s}" for s in range(5)])):
            curves = np.array([load(n)["history"][key] for n in names])
            ep = load(names[0])["history"]["epoch"]
            mean, std = curves.mean(axis=0), curves.std(axis=0)
            ax.plot(ep, mean, color=color, label=f"{'直接' if mode=='direct' else '增量'}模型")
            ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.2)
        ax.set_yscale("log")
        ax.set_xlabel("epoch"); ax.set_ylabel(f"验证 RMSE / {label}（m 或 m/s）")
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("图 1  两种模型的学习曲线（5 种子均值 ± 标准差）")
    fig.savefig(FIGS / "fig_training_curves.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 图 2：一步预测精度（分组柱状 + 恒等基线）
# ----------------------------------------------------------------------
def fig_one_step(idbase):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    fig.suptitle("图 2  实验三：一步预测误差对比（5 种子均值 ± 标准差）", y=1.04)
    styles = [("直接模型", [f"baseline_direct_s{s}" for s in range(5)], C_DIRECT),
              ("增量模型", [f"baseline_delta_s{s}" for s in range(5)], C_DELTA)]
    for ax, dim, ib in zip(axes, ("rmse_x", "rmse_v"), (idbase["rmse_x"], idbase["rmse_v"])):
        means, stds, labels = [], [], []
        for label, names, color in styles:
            m, s = agg(names, f"one_step.{dim}")
            means.append(m); stds.append(s); labels.append(label)
        means.append(ib); stds.append(0.0); labels.append("恒等基线")
        colors = [C_DIRECT, C_DELTA, C_IDENTITY]
        ax.bar(range(3), means, yerr=stds, color=colors, alpha=0.85, capsize=4)
        ax.set_xticks(range(3), labels)
        ax.set_yscale("log")
        ax.set_ylabel("测试集 RMSE（log）")
        for i, m in enumerate(means):
            ax.text(i, m * 1.15, f"{m:.1e}", ha="center", fontsize=8)
    axes[0].set_title("位置 x（m）", pad=2)
    axes[1].set_title("速度 v（m/s）", pad=2)
    fig.savefig(FIGS / "fig_one_step.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 图 3：绝对视角 vs 残差视角（seed 0，验证集）
# ----------------------------------------------------------------------
def load_model(name: str):
    """从 run JSON 重建模型，并按训练时的规则重算 x_std / y_std。

    标准化器没有存进 JSON（由训练集统计量唯一决定），这里用同一份数据
    重新计算，保证绘图用的推理路径与训练时逐位一致。
    """
    r = load(name)
    mode = r["config"]["mode"]
    m = (DirectModel if mode == "direct" else DeltaModel)(r["config"]["hidden"])
    m.load_state_dict({k: torch.tensor(v) for k, v in r["final_state"].items()})
    (ztr, str_), _, _ = make_data(r["config"]["n_data"], r["config"]["seed"])
    m.x_std = ztr.std(dim=0).clamp_min(1e-6)
    target = str_ if mode == "direct" else str_ - ztr[:, :2]
    m.y_std = target.std(dim=0).clamp_min(1e-6)
    if not r["config"]["normalize"]:
        m.x_std, m.y_std = torch.ones(3), torch.ones(2)
    return m.eval(), r, (ztr, str_)


def fig_scatter():
    """三联图：绝对散点（看不出差别）→ 位置/速度残差对真实速度（差别立现）。

    左：两模型 ŝ_{t+1} vs s_{t+1} 叠加在 ±5 m 轴跨度下完全重合，说明绝对量
    散点会系统性高估模型质量；中/右：改用残差口径 ê−s'，同一坐标下直接
    模型残差散布 ±0.03 m 且对速度呈"两端大"结构，增量模型被压到零带。
    """
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
    md, rd, _ = load_model("baseline_direct_s0")
    mg, rg, _ = load_model("baseline_delta_s0")
    zva, sva = make_data(rd["config"]["n_data"], rd["config"]["seed"])[1]  # 验证集
    with torch.no_grad():
        ed = predict_with(md, zva, "direct") - sva
        eg = predict_with(mg, zva, "delta") - sva
    v = sva[:, 1]

    axes[0].scatter(sva[:, 0], sva[:, 0] + ed[:, 0], s=2, alpha=0.25, color=C_DIRECT, label="直接模型")
    axes[0].scatter(sva[:, 0], sva[:, 0] + eg[:, 0], s=2, alpha=0.25, color=C_DELTA, label="增量模型")
    lim = [float(sva[:, 0].min()), float(sva[:, 0].max())]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlabel("真实 $x_{t+1}$（m）"); axes[0].set_ylabel("预测 $\\hat{x}_{t+1}$")
    axes[0].set_title("绝对视角：两模型完全重合", fontsize=10)
    axes[0].legend(fontsize=8)

    for ax, dim, lbl, unit in ((axes[1], 0, "位置残差 $\\hat{x}'-x'$", "m"),
                               (axes[2], 1, "速度残差 $\\hat{v}'-v'$", "m/s")):
        ax.scatter(v, ed[:, dim], s=2, alpha=0.25, color=C_DIRECT,
                   label=f"直接 RMSE={np.sqrt((ed[:, dim]**2).mean()):.1e}")
        ax.scatter(v, eg[:, dim], s=2, alpha=0.4, color=C_DELTA,
                   label=f"增量 RMSE={np.sqrt((eg[:, dim]**2).mean()):.1e}")
        ax.axhline(0, color="black", lw=0.8, ls="--")
        half = float(ed[:, dim].abs().max()) * 1.1
        ax.set_ylim(-half, half)
        ax.set_xlabel("真实 $v$（m/s）"); ax.set_ylabel(f"{lbl}（{unit}）")
        ax.set_title(lbl, fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("图 3  验证集一步预测：绝对视角（左）与残差视角（中、右，seed 0）", y=1.03)
    fig.savefig(FIGS / "fig_residuals.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 图 5：滚动轨迹示例
# ----------------------------------------------------------------------
def fig_rollout_trajs():
    """4 条示例轨迹：真实 vs 两种模型的 H 步滚动预测（位置与速度）。"""
    d, f = load("baseline_delta_s0"), load("baseline_direct_s0")
    h = d["rollout"]["horizon"]
    t = np.arange(h + 1)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), sharex=True)
    for col, (idx, name) in enumerate([(0, "轨迹 A"), (3, "轨迹 B")]):
        for row, (dim, lbl) in enumerate([(0, "位置 x（m）"), (1, "速度 v（m/s）")]):
            ax = axes[row][col]
            ax.plot(t, np.array(d["rollout"]["example_true"])[:, :, dim][idx],
                    color="black", lw=1.6, label="真实")
            ax.plot(t, np.array(d["rollout"]["example_pred"])[:, :, dim][idx],
                    color=C_DELTA, lw=1.2, ls="--", label="增量模型")
            ax.plot(t, np.array(f["rollout"]["example_pred"])[:, :, dim][idx],
                    color=C_DIRECT, lw=1.2, ls=":", label="直接模型")
            ax.set_ylabel(lbl); ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel(f"滚动步数 t（Δt=0.1 s）")
            if col == 1 and row == 0:
                ax.legend(fontsize=8)
        axes[0][col].set_title(name)
    fig.suptitle("图 5  实验四：多步滚动预测轨迹示例（seed 0）", y=1.01)
    fig.savefig(FIGS / "fig_rollout_trajs.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 图 4：误差累积曲线（报告核心图）
# ----------------------------------------------------------------------
def fig_error_accumulation(idbase):
    """逐步 RMSE 随滚动步数的演化（log 纵轴），5 种子均值 ± 标准差。

    看点：①两种结构一步误差的差距如何随步数放大/缩小；②恒等基线给出
    "完全躺平"的误差水平，模型只有低于它才算学到东西；③误差大致呈
    近似指数/线性增长——这就是模型强化学习限制滚动视野的原因。
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    sets = [("直接模型", [f"baseline_direct_s{s}" for s in range(5)], C_DIRECT),
            ("增量模型", [f"baseline_delta_s{s}" for s in range(5)], C_DELTA)]
    for ax, key, lbl, curve in zip(axes,
                                   ("rmse_x_per_step", "rmse_v_per_step"),
                                   ("位置", "速度"),
                                   (idbase["rollout_x"], idbase["rollout_v"])):
        for name, ns, color in sets:
            arr = np.array([load(n)["rollout"][key] for n in ns])
            mean, std = arr.mean(axis=0), arr.std(axis=0)
            ax.plot(np.arange(len(mean)), mean, color=color, label=name)
            ax.fill_between(np.arange(len(mean)), mean - std, mean + std, color=color, alpha=0.2)
        ax.plot(range(len(curve)), curve, color=C_IDENTITY, ls="--", lw=1, label="恒等基线")
        ax.set_yscale("log")
        ax.set_xlabel("滚动步数 t"); ax.set_ylabel(f"{lbl} RMSE（log）")
        ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.suptitle("图 4  实验四：滚动预测误差的累积（5 种子均值 ± 标准差）", y=1.03)
    fig.savefig(FIGS / "fig_error_accumulation.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 图 6：数据量扫描
# ----------------------------------------------------------------------
def fig_data_sweep():
    """样本效率：一步 RMSE 与 H 步 RMSE 随训练数据量的变化（3 种子）。"""
    sizes = [2_000, 10_000, 40_000]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for mode, color, names_tpl, label in (("direct", C_DIRECT, "data{}_direct_s{}", "直接模型"),
                                          ("delta", C_DELTA, "data{}_delta_s{}", "增量模型")):
        ys1, ys2 = [], []
        for n in sizes:
            ns = [f"baseline_{mode}_s{s}" if n == 40_000 else names_tpl.format(n, s) for s in range(3)]
            ys1.append(agg(ns, "one_step.rmse_x"))
            ys2.append(agg(ns, "rollout.final_rmse_x"))
        for ax, ys, ttl in ((axes[0], ys1, "一步预测 RMSE（x）"), (axes[1], ys2, "50 步滚动 RMSE（x）")):
            ax.errorbar(sizes, [m for m, _ in ys], [s for _, s in ys],
                        marker="o", color=color, ls="-", label=label)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xticks(sizes, ["2k", "10k", "40k"])
            ax.minorticks_off()
            ax.set_xlabel("训练数据总量（条）"); ax.set_title(ttl, fontsize=10)
            ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    fig.suptitle("图 6  数据量扫描：增量模型的优势随数据量如何变化（3 种子）", y=1.03)
    fig.savefig(FIGS / "fig_data_sweep.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 图 7：标准化消融
# ----------------------------------------------------------------------
def fig_nonorm_ablation():
    """关闭输入/目标标准化后，两种结构的一步与滚动误差对比（3 种子）。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for ax, dim, ttl in ((axes[0], "one_step.rmse_x", "一步 RMSE（x）"),
                         (axes[1], "rollout.final_rmse_x", "50 步滚动 RMSE（x）")):
        for i, (mode, color, label) in enumerate((("direct", C_DIRECT, "直接"), ("delta", C_DELTA, "增量"))):
            base = agg([f"baseline_{mode}_s{s}" for s in range(3)], dim)
            non = agg([f"nonorm_{mode}_s{s}" for s in range(3)], dim)
            # 每格两根柱：左=开启标准化（实色），右=关闭标准化（斜纹）
            ax.bar(2 * i - 0.18, base[0], width=0.36, yerr=base[1],
                   color=color, alpha=0.9, capsize=3)
            ax.bar(2 * i + 0.18, non[0], width=0.36, yerr=non[1],
                   color=color, alpha=0.4, hatch="//", capsize=3)
        ax.set_xticks([0, 2], ["直接模型", "增量模型"])
        if ax is axes[0]:  # 图例只需一份
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor="gray", alpha=0.9, label="开启标准化"),
                               Patch(facecolor="gray", alpha=0.4, hatch="//", label="关闭标准化")],
                      fontsize=8, loc="upper right")
        ax.set_yscale("log"); ax.set_title(ttl, fontsize=10); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("图 7  标准化消融：实色=开启标准化，斜纹=关闭（3 种子均值）", y=1.03)
    fig.savefig(FIGS / "fig_nonorm_ablation.png"); plt.close(fig)


# ----------------------------------------------------------------------
# 汇总统计
# ----------------------------------------------------------------------
def main():
    idbase = identity_baseline()
    summary = {"identity_baseline": idbase, "baseline": {}}
    for mode in ("direct", "delta"):
        ns = [f"baseline_{mode}_s{s}" for s in range(5)]
        summary["baseline"][mode] = {
            "one_step": {k: agg(ns, f"one_step.{k}") for k in ("rmse_x", "rmse_v", "r2_vs_identity_x", "r2_vs_identity_v")},
            "rollout_final": {k: agg(ns, f"rollout.{k}") for k in ("final_rmse_x", "final_rmse_v")},
            "train_seconds": agg(ns, "train_seconds"),
            "params": load(ns[0])["params"],
        }
    # 滚动曲线上几个代表步数（10/25/50）的误差，供报告表格引用
    for mode in ("direct", "delta"):
        ns = [f"baseline_{mode}_s{s}" for s in range(5)]
        for step in (10, 25, 50):
            arr_x = np.array([load(n)["rollout"]["rmse_x_per_step"][step] for n in ns])
            arr_v = np.array([load(n)["rollout"]["rmse_v_per_step"][step] for n in ns])
            summary["baseline"][mode].setdefault("rollout_steps", {})[step] = {
                "rmse_x": [float(arr_x.mean()), float(arr_x.std(ddof=1))],
                "rmse_v": [float(arr_v.mean()), float(arr_v.std(ddof=1))],
            }
    (ROOT / "outputs" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    fig_training_curves()
    fig_one_step(idbase)
    fig_scatter()
    fig_rollout_trajs()
    fig_error_accumulation(idbase)
    fig_data_sweep()
    fig_nonorm_ablation()
    print("summary.json 与全部图表已生成 →", FIGS)


if __name__ == "__main__":
    main()
