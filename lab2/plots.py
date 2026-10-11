"""根据 outputs/runs/*.json 生成报告所需的全部图表。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dqn import QNetwork  # noqa: E402

plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

OUTPUTS = Path(__file__).parent / "outputs"
FIGS = OUTPUTS / "figures"
WINDOW = 20


def load(name: str) -> list[dict]:
    runs = sorted((OUTPUTS / "runs").glob(f"{name}_seed*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in runs]


def smooth(x: np.ndarray, w: int = WINDOW) -> np.ndarray:
    if w <= 1:
        return x
    kernel = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, x[0]), x])
    return np.convolve(pad, kernel, mode="valid")


def band(ax, runs: list[dict], key: str, label: str, color: str, w: int = WINDOW) -> None:
    """多种子均值 ± 标准差带。"""
    series = np.array([smooth(np.nan_to_num(np.array(r[key], dtype=float)), w) for r in runs])
    mean, std = series.mean(axis=0), series.std(axis=0)
    x = np.arange(len(mean))
    ax.plot(x, mean, color=color, label=label, lw=1.6)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, lw=0)


def fig_baseline_curves() -> None:
    runs = load("baseline")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))

    band(axes[0, 0], runs, "returns", "基线", "#1f77b4")
    axes[0, 0].set_title("Episode Return 曲线")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("累计回报")
    axes[0, 0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[0, 0].text(5, 482, "求解阈值 475", fontsize=8, color="grey")

    band(axes[0, 1], runs, "lengths", "基线", "#2ca02c")
    axes[0, 1].set_title("Episode Length 曲线")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("存活步数")

    band(axes[1, 0], runs, "losses", "基线", "#d62728")
    axes[1, 0].set_title("Loss 曲线")
    axes[1, 0].set_xlabel("Episode")
    axes[1, 0].set_ylabel("TD 均方误差")
    axes[1, 0].set_yscale("log")

    band(axes[1, 1], runs, "epsilons", "基线", "#9467bd", w=1)
    axes[1, 1].set_title("Exploration 曲线")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].set_ylabel("ε")

    for ax in axes.ravel():
        ax.grid(alpha=0.25)
    fig.suptitle(f"DQN 基线训练曲线（{len(runs)} 个随机种子，均值 ± 标准差）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "baseline_curves.png")
    plt.close(fig)


def fig_ablation() -> None:
    groups = [
        ("baseline", "完整 DQN", "#1f77b4"),
        ("no_target", "去掉目标网络", "#d62728"),
        ("no_replay", "去掉经验回放", "#ff7f0e"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for name, label, color in groups:
        runs = load(name)
        if not runs:
            continue
        band(axes[0], runs, "returns", label, color)
        band(axes[1], runs, "losses", label, color)

    axes[0].set_title("稳定训练机制消融：Episode Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("累计回报")
    axes[0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[1].set_title("稳定训练机制消融：TD 损失")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("TD 均方误差")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ablation.png")
    plt.close(fig)


def fig_sweep(prefix: str, values: list[str], title: str, fname: str, legend_fmt: str) -> None:
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, v in enumerate(values):
        name = "baseline" if v == "baseline" else f"{prefix}_{v}"
        runs = load(name)
        if not runs:
            continue
        label = legend_fmt.format(v="0.99" if v == "baseline" and prefix == "gamma" else
                                  ("0.995" if v == "baseline" else v))
        band(ax, runs, "returns", label, colors[i % len(colors)])
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel("累计回报")
    ax.axhline(475, ls="--", c="grey", lw=0.9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / fname)
    plt.close(fig)


def fig_greedy_bar() -> None:
    summary = json.loads((OUTPUTS / "summary.json").read_text(encoding="utf-8"))
    order = [n for n in [
        "baseline", "no_target", "no_replay",
        "gamma_0.90", "gamma_0.95", "gamma_1.00",
        "epsdecay_0.980", "epsdecay_0.999",
    ] if n in summary]
    means = [np.mean([r["greedy_mean"] for r in summary[n]]) for n in order]
    stds = [np.std([r["greedy_mean"] for r in summary[n]]) for n in order]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = ["#1f77b4" if n == "baseline" else "#8c8c8c" for n in order]
    ax.bar(range(len(order)), means, yerr=stds, capsize=4, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right", fontsize=9)
    ax.axhline(475, ls="--", c="red", lw=0.9)
    ax.text(len(order) - 0.4, 482, "475", fontsize=8, color="red")
    ax.set_ylabel("贪婪策略平均回报")
    ax.set_title("训练后贪婪策略评估（每组 100 回合，跨种子均值 ± 标准差）")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGS / "greedy_eval.png")
    plt.close(fig)


def fig_policy() -> None:
    """在状态空间切片上可视化学到的 Q 值与贪婪策略。"""
    runs = load("baseline")
    sd = {k: torch.tensor(v) for k, v in runs[0]["state_dict"].items()}
    net = QNetwork(4, 2, (64, 64))
    net.load_state_dict(sd)
    net.eval()

    n = 200
    theta = np.linspace(-0.21, 0.21, n)
    theta_dot = np.linspace(-2.0, 2.0, n)
    TH, TD = np.meshgrid(theta, theta_dot)
    states = np.stack(
        [np.zeros(TH.size), np.zeros(TH.size), TH.ravel(), TD.ravel()], axis=1
    ).astype(np.float32)
    with torch.no_grad():
        q = net(torch.from_numpy(states)).numpy()

    vmax = q.max(axis=1).reshape(n, n)
    adv = (q[:, 1] - q[:, 0]).reshape(n, n)
    greedy = q.argmax(axis=1).reshape(n, n)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ext = [theta[0], theta[-1], theta_dot[0], theta_dot[-1]]

    im0 = axes[0].imshow(vmax, origin="lower", aspect="auto", extent=ext, cmap="viridis")
    axes[0].set_title(r"状态价值 $\max_a Q(s,a)$")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(adv, origin="lower", aspect="auto", extent=ext, cmap="coolwarm")
    axes[1].set_title(r"$Q(s,\rm{右}) - Q(s,\rm{左})$")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(greedy, origin="lower", aspect="auto", extent=ext, cmap="coolwarm")
    axes[2].set_title("贪婪策略（蓝=左推，红=右推）")
    fig.colorbar(im2, ax=axes[2], ticks=[0, 1])

    for ax in axes:
        ax.set_xlabel(r"摆杆角度 $\theta$ (rad)")
        ax.set_ylabel(r"角速度 $\dot{\theta}$ (rad/s)")
        ax.axvline(0, c="k", lw=0.6, alpha=0.5)
        ax.axhline(0, c="k", lw=0.6, alpha=0.5)
    fig.suptitle(r"状态空间切片（固定 $x=0,\ \dot{x}=0$）上的 Q 值与策略", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "policy.png")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig_baseline_curves()
    fig_ablation()
    fig_sweep("gamma", ["0.90", "0.95", "baseline", "1.00"],
              "折扣因子 γ 的影响", "sweep_gamma.png", "γ = {v}")
    fig_sweep("epsdecay", ["0.980", "baseline", "0.999"],
              "ε 衰减系数的影响", "sweep_epsdecay.png", "ε decay = {v}")
    fig_greedy_bar()
    fig_policy()
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
