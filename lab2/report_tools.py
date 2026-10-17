"""实验数据汇总与报告图表生成工具。

用法：
    uv run python report_tools.py

一次完成三件事：
    outputs/analysis.json —— 各组配置的汇总指标
    终端统计表            —— 可直接抄进报告的数值
    outputs/figures/*     —— 报告用图，以及验收演示用的 GIF

统计指标：
    greedy_mean   训练结束后纯贪婪策略 100 回合的平均回报（跨种子均值 ± 标准差）
    solve_rate    贪婪评估中回报 >= 475 的回合占比
    max_rate      贪婪评估中跑满 500 步的回合占比
    train_last50  训练最后 50 回合的平均回报（含 ε=0.05 探索噪声）
    auc           训练回报曲线在 800 回合上的平均值，反映“学得多快”
    final_mean    未经验证集挑选、训练末端参数的贪婪评估均值（看崩溃程度）
    conv_ep       验证集贪婪评估首次达到 475 的回合数，每 25 回合评估一次
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation, patches  # noqa: E402

from dqn import QNetwork  # noqa: E402

OUTPUTS = Path(__file__).parent / "outputs"
FIGS = OUTPUTS / "figures"
WINDOW = 20  # 训练曲线滑动平均窗口（回合）

# 输出顺序与报告中的表格、图例一致。
ORDER = [
    "baseline", "no_target", "recent", "no_replay",
    "gamma_0.90", "gamma_0.95", "gamma_1.00",
    "epsdecay_0.980", "epsdecay_0.999",
]

plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


# ---------------------------------------------------------------------------
# 读取训练结果
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_runs(name: str) -> list[dict]:
    """读取某组配置的所有种子结果，按种子号排序。

    缓存结果，避免每个图都重复读一遍 JSON；函数内不修改这些 dict。
    """
    paths = sorted((OUTPUTS / "runs").glob(f"{name}_seed*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def best_run(name: str = "baseline") -> dict:
    """取某组配置中贪婪评估均值最高的种子，用于策略可视化。"""
    runs = load_runs(name)
    if not runs:
        raise SystemExit(f"缺少 {name} 的训练结果，请先运行：uv run python experiments.py")
    return max(runs, key=lambda r: r["greedy_eval"]["mean"])


def load_net(run: dict) -> QNetwork:
    """把 run 中保存的网络参数恢复成 QNetwork。"""
    sd = {k: torch.tensor(v) for k, v in run["state_dict"].items()}
    net = QNetwork(4, 2, (64, 64))
    net.load_state_dict(sd)
    net.eval()
    return net


# ---------------------------------------------------------------------------
# 统计汇总
# ---------------------------------------------------------------------------
def first_val_reach(run: dict, threshold: float = 475) -> int | None:
    """验证集贪婪回报首次达到阈值的回合号；未达到返回 None。

    训练回报带有 ε=0.05 的随机动作，天然达不到 475，因此收敛回合改用
    验证集贪婪评估来判断。评估每 25 回合做一次，分辨率即为 25 回合。
    """
    for row in run.get("val_history", []):
        if row["mean"] >= threshold:
            return int(row["episode"])
    return None


def summarize(name: str) -> dict | None:
    """把一组配置的所有种子汇总成一行统计指标。"""
    runs = load_runs(name)
    if not runs:
        return None

    greedy_means = np.array([r["greedy_eval"]["mean"] for r in runs])
    solve_rates = np.array([r["greedy_eval"]["solve_rate"] for r in runs])
    max_rates = np.array([r["greedy_eval"]["max_rate"] for r in runs])
    last50 = np.array([np.mean(r["returns"][-50:]) for r in runs])
    auc = np.array([np.mean(r["returns"]) for r in runs])
    final_means = np.array([r["final_eval"]["mean"] for r in runs])
    conv = [first_val_reach(r) for r in runs]
    solved = [c for c in conv if c is not None]
    seconds = np.array([r.get("train_seconds", float("nan")) for r in runs])

    return {
        "name": name,
        "n_seeds": len(runs),
        # 跨种子的均值 ± 标准差；std 用总体标准差 ddof=0，与误差棒一致。
        "greedy_mean": float(greedy_means.mean()),
        "greedy_std": float(greedy_means.std()),
        "greedy_seeds": greedy_means.round(1).tolist(),
        "solve_rate": float(solve_rates.mean()),
        "max_rate": float(max_rates.mean()),
        "train_last50": float(last50.mean()),
        "auc": float(auc.mean()),
        "final_mean": float(final_means.mean()),
        "final_seeds": final_means.round(1).tolist(),
        "checkpoint_gain": float((greedy_means - final_means).mean()),
        "conv_episodes": solved,
        "conv_mean": float(np.mean(solved)) if solved else None,
        "conv_solved_seeds": f"{len(solved)}/{len(conv)}",
        "train_seconds": float(np.nanmean(seconds)),
    }


# ---------------------------------------------------------------------------
# 贪婪回合与模型效果统计
# ---------------------------------------------------------------------------
def greedy_rollout(net: QNetwork, seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """用纯贪婪策略跑一个回合，返回 (观测序列, 动作序列, 是否跑满 500 步)。

    观测序列形状为 (T+1, 4)，包含初始观测与每一步之后的观测，
    因此 x[t]、θ[t] 与动作 a[t] 的时间对齐关系是：a[t] 作用于状态 t，
    得到状态 t+1。
    """
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    obs_list, act_list = [obs], []
    done = truncated = False
    while not (done or truncated):
        with torch.no_grad():
            a = int(net(torch.from_numpy(obs.astype(np.float32))).argmax().item())
        obs, _, done, truncated, _ = env.step(a)
        obs_list.append(obs)
        act_list.append(a)
    env.close()
    return np.array(obs_list), np.array(act_list), bool(truncated and not done)


def pick_demo_rollout(net: QNetwork) -> tuple[int, np.ndarray, np.ndarray, bool]:
    """在固定候选种子里找第一个跑满 500 步的回合，作为可视化样本。"""
    for seed in range(2026, 2076):
        obs, acts, full = greedy_rollout(net, seed)
        if full:
            return seed, obs, acts, full
    obs, acts, full = greedy_rollout(net, 2026)
    return 2026, obs, acts, full


def model_effect(net: QNetwork, seed: int, obs: np.ndarray,
                 acts: np.ndarray, full: bool) -> dict:
    """汇总“模型效果可视化”所需的数值：轨迹统计与动作裕度。"""
    x, theta = obs[:, 0], obs[:, 2]
    switches = int(np.sum(acts[1:] != acts[:-1])) if len(acts) > 1 else 0

    # 实际轨迹上两个动作的 Q 差。差越小，说明网络在该状态下越“无所谓”，
    # argmax 的结果越接近数值上的平局。
    with torch.no_grad():
        q_traj = net(torch.from_numpy(obs.astype(np.float32))).numpy()
    adv_traj = q_traj[:, 1] - q_traj[:, 0]

    return {
        "seed": int(seed),
        "full_episode": bool(full),
        "steps": int(len(acts)),
        "return": float(len(acts)),
        "max_abs_x": float(np.max(np.abs(x))),
        "max_abs_theta": float(np.max(np.abs(theta))),
        "mean_abs_theta": float(np.mean(np.abs(theta))),
        "action_switches": switches,
        "right_action_ratio": float(np.mean(acts == 1)) if len(acts) else None,
        "mean_abs_adv": float(np.mean(np.abs(adv_traj))),
        "median_abs_adv": float(np.median(np.abs(adv_traj))),
        "frac_abs_adv_above_0.1": float(np.mean(np.abs(adv_traj) > 0.1)),
    }


# ---------------------------------------------------------------------------
# 通用绘图工具
# ---------------------------------------------------------------------------
def smooth(x: np.ndarray, w: int = WINDOW) -> np.ndarray:
    """简单滑动平均。

    前面补 w-1 个首值再卷积，使输出长度与输入相同，避免曲线起点塌陷。
    """
    if w <= 1:
        return x
    kernel = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, x[0]), x])
    return np.convolve(pad, kernel, mode="valid")


def band(ax, runs: list[dict], key: str, label: str, color: str,
         w: int = WINDOW) -> None:
    """画跨种子的均值曲线与 ±1 标准差阴影带。

    先处理 NaN（前几个回合还没有 loss），再逐种子平滑，
    最后在相同回合坐标上求均值和标准差。
    """
    series = []
    for r in runs:
        arr = np.array(r[key], dtype=float)
        if np.isnan(arr).all():
            continue
        if np.isnan(arr).any():
            # 训练前几个回合还没开始梯度更新，loss 记为 NaN。这里用第一个有效值
            # 回填而不是填 0，否则对数纵轴上会出现一段虚假的向下尖峰。
            first = int(np.argmax(~np.isnan(arr)))
            arr[:first] = arr[first]
            idx = np.where(np.isnan(arr), 0, np.arange(arr.size))
            np.maximum.accumulate(idx, out=idx)
            arr = arr[idx]
        series.append(smooth(arr, w))
    if not series:
        return
    series = np.array(series)
    mean, std = series.mean(axis=0), series.std(axis=0)
    x = np.arange(len(mean))
    ax.plot(x, mean, color=color, label=label, lw=1.6)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, lw=0)


def draw_cartpole(ax, x: float, theta: float, action: int | None = None) -> None:
    """在给定坐标系里画出小车与摆杆的示意图。

    CartPole 的物理参数：轨道半长 2.4，摆杆半长 0.5（总长 1.0）。
    θ 以竖直向上为 0、向右为正，因此杆端坐标为 (x + L·sinθ, L·cosθ)。
    """
    ax.plot([-2.4, 2.4], [0, 0], color="#888888", lw=1.2, zorder=1)
    cart_w, cart_h = 0.45, 0.22
    rect = patches.FancyBboxPatch(
        (x - cart_w / 2, 0), cart_w, cart_h,
        boxstyle="round,pad=0.02", fc="#4c78a8", ec="black", lw=0.8, zorder=2,
    )
    ax.add_patch(rect)
    L = 1.0
    pole_x = [x, x + L * np.sin(theta)]
    pole_y = [cart_h, cart_h + L * np.cos(theta)]
    ax.plot(pole_x, pole_y, color="#d62728", lw=4, solid_capstyle="round", zorder=3)
    ax.plot([x], [cart_h], marker="o", ms=4, color="black", zorder=4)
    if action is not None:
        dx = 0.55 if action == 1 else -0.55
        ax.annotate(
            "", xy=(x + dx, 0.11), xytext=(x, 0.11),
            arrowprops=dict(arrowstyle="->", lw=1.3, color="#2ca02c"),
            zorder=5,
        )
    ax.set_xlim(-2.7, 2.7)
    ax.set_ylim(-0.25, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# 图 1：基线训练曲线
# ---------------------------------------------------------------------------
def fig_baseline_curves() -> None:
    runs = load_runs("baseline")
    if not runs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))

    # (a) Episode Return：直接反映策略好坏，虚线为 475 的“已解决”阈值。
    band(axes[0, 0], runs, "returns", "基线", "#1f77b4")
    axes[0, 0].set_title("Episode Return 曲线")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("累计回报")
    axes[0, 0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[0, 0].text(5, 482, "求解阈值 475", fontsize=8, color="grey")

    # (b) Episode Length：CartPole 每一步奖励为 1，因此与 Return 等价，
    # 但用“存活步数”表述更直观。
    band(axes[0, 1], runs, "lengths", "基线", "#2ca02c")
    axes[0, 1].set_title("Episode Length 曲线")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("存活步数")

    # (c) Loss：对数纵轴。Q 值的量级会随策略变好而增大，
    # 不能简单地把“loss 变大”理解为训练变差。
    band(axes[1, 0], runs, "losses", "基线", "#d62728")
    axes[1, 0].set_title("Loss 曲线")
    axes[1, 0].set_xlabel("Episode")
    axes[1, 0].set_ylabel("TD 损失（Huber）")
    axes[1, 0].set_yscale("log")

    # (d) Exploration：ε 按回合乘性衰减，约 600 回合后到达下限 0.05。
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


# ---------------------------------------------------------------------------
# 图 2：验证集曲线与最优检查点
# ---------------------------------------------------------------------------
def fig_validation() -> None:
    """左图：每个种子的验证集贪婪回报；右图：末端参数与最优参数的对比。

    训练回报含 ε=0.05 的随机动作，天花板远低于 500；验证集用 ε=0，
    因此能直接看出策略本身何时学好、之后是否崩溃。
    """
    runs = load_runs("baseline")
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(runs)))

    for i, r in enumerate(runs):
        hist = r["val_history"]
        eps = [h["episode"] for h in hist]
        means = [h["mean"] for h in hist]
        axes[0].plot(eps, means, lw=1.2, color=colors[i], alpha=0.85,
                     label=f"seed {r['config']['seed']}")
        j = int(np.argmax(means))
        axes[0].scatter([eps[j]], [means[j]], marker="*", s=120,
                        color=colors[i], edgecolor="black", zorder=3)
    axes[0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[0].set_xlabel("训练回合")
    axes[0].set_ylabel("验证集贪婪回报")
    axes[0].set_ylim(0, 520)
    axes[0].set_title("验证集曲线（★ 为选中的最优检查点）")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2)

    x = np.arange(len(runs))
    width = 0.38
    finals = [r["final_eval"]["mean"] for r in runs]
    bests = [r["greedy_eval"]["mean"] for r in runs]
    axes[1].bar(x - width / 2, finals, width, label="训练末端参数", color="#d62728")
    axes[1].bar(x + width / 2, bests, width, label="验证集最优参数", color="#1f77b4")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"seed {r['config']['seed']}" for r in runs])
    axes[1].axhline(475, ls="--", c="grey", lw=0.9)
    axes[1].set_ylabel("测试集贪婪回报")
    axes[1].set_ylim(0, 520)
    axes[1].set_title("训练末端与最优检查点的测试表现")
    axes[1].grid(alpha=0.25, axis="y")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGS / "validation_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 3：稳定机制消融
# ---------------------------------------------------------------------------
def fig_ablation() -> None:
    groups = [
        ("baseline", "完整 DQN", "#1f77b4"),
        ("no_target", "去掉目标网络", "#d62728"),
        ("recent", "仅去掉随机打乱", "#2ca02c"),
        ("no_replay", "去掉经验回放（批=1）", "#ff7f0e"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for name, label, color in groups:
        runs = load_runs(name)
        if not runs:
            continue
        band(axes[0], runs, "returns", label, color)
        band(axes[1], runs, "losses", label, color)

    axes[0].set_title("消融实验：Episode Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("累计回报")
    axes[0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[1].set_title("消融实验：TD 损失")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("TD 损失（Huber）")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 4/5：超参数扫描
# ---------------------------------------------------------------------------
def fig_sweep(series: list[tuple[str, str]], title: str, fname: str,
              legend_title: str) -> None:
    """通用扫描图：series 为 (配置组名, 图例标签) 列表。"""
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for i, (name, label) in enumerate(series):
        runs = load_runs(name)
        if not runs:
            continue
        band(ax, runs, "returns", label, colors[i % len(colors)])
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel("累计回报")
    ax.axhline(475, ls="--", c="grey", lw=0.9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, title=legend_title)
    fig.tight_layout()
    fig.savefig(FIGS / fname)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 6：贪婪策略评估柱状图
# ---------------------------------------------------------------------------
def fig_greedy_bar() -> None:
    names = [n for n in ORDER if load_runs(n)]
    if not names:
        return
    means, stds = [], []
    for name in names:
        vals = np.array([r["greedy_eval"]["mean"] for r in load_runs(name)])
        means.append(vals.mean())
        stds.append(vals.std())

    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    colors = ["#1f77b4" if n == "baseline" else "#8c8c8c" for n in names]
    ax.bar(range(len(names)), means, yerr=stds, capsize=4, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.axhline(475, ls="--", c="red", lw=0.9)
    ax.text(len(names) - 0.45, 482, "475", fontsize=8, color="red")
    ax.set_ylabel("贪婪策略平均回报")
    ax.set_ylim(0, 520)
    ax.set_title("训练后贪婪策略评估（每组 100 回合，跨种子均值 ± 标准差）")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGS / "greedy_eval.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 7：状态切片上的 Q 值与贪婪策略
# ---------------------------------------------------------------------------
def fig_policy(net: QNetwork) -> None:
    """固定 x=0, ẋ=0，在 (θ, θ̇) 平面上画 Q 值、动作偏好与贪婪策略。

    三个热图分别回答：
      (a) 从该状态出发能拿到的价值有多大；
      (b) 两个动作的 Q 差，黑线为零，其两侧就是两种动作；
      (c) 直接看 argmax 后的动作分区。
    底部在不同 θ̇ 上画 Q 差随 θ 的剖面，零交点是该角速度下的切换角度。
    切换面附近两个动作的价值差很小，热图颜色按 ±3 截断，否则边界会被
    少数极端状态淹没。
    """
    n = 200
    theta = np.linspace(-0.21, 0.21, n)
    theta_dot = np.linspace(-2.0, 2.0, n)
    TH, TD = np.meshgrid(theta, theta_dot)
    states = np.stack(
        [np.zeros(TH.size), np.zeros(TH.size), TH.ravel(), TD.ravel()], axis=1
    ).astype(np.float32)
    with torch.no_grad():
        q = net(torch.from_numpy(states)).numpy()

    vmax = q.max(axis=1).reshape(n, n)          # V(s) = max_a Q(s,a)
    adv = (q[:, 1] - q[:, 0]).reshape(n, n)     # Q(右) - Q(左)
    greedy = q.argmax(axis=1).reshape(n, n)
    ext = [theta[0], theta[-1], theta_dot[0], theta_dot[-1]]

    fig = plt.figure(figsize=(10.5, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(vmax, origin="lower", aspect="auto", extent=ext, cmap="viridis")
    ax0.set_title(r"状态价值 $\max_a Q(s,a)$")
    fig.colorbar(im0, ax=ax0)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(adv, origin="lower", aspect="auto", extent=ext,
                     cmap="coolwarm", vmin=-3, vmax=3)
    ax1.contour(TH, TD, adv, levels=[0], colors="k", linewidths=0.9)
    ax1.set_title("动作优势：Q(s, 右推) − Q(s, 左推)")
    fig.colorbar(im1, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(greedy, origin="lower", aspect="auto", extent=ext, cmap="coolwarm")
    ax2.contour(TH, TD, adv, levels=[0], colors="k", linewidths=0.9)
    ax2.set_title("贪婪策略（蓝=左推，红=右推，黑线为切换边界）")
    fig.colorbar(im2, ax=ax2, ticks=[0, 1])

    for ax in (ax0, ax1, ax2):
        ax.set_xlabel(r"摆杆角度 $\theta$ (rad)")
        ax.set_ylabel(r"角速度 $\dot{\theta}$ (rad/s)")
        ax.axvline(0, c="k", lw=0.6, alpha=0.5)
        ax.axhline(0, c="k", lw=0.6, alpha=0.5)

    # (d) 不同角速度下的 Q 差剖面：曲线穿零的位置就是切换角度。
    ax3 = fig.add_subplot(gs[1, :])
    for td_value in (-2, -1, 0, 1, 2):
        i = int(np.argmin(np.abs(theta_dot - td_value)))
        line, = ax3.plot(theta, adv[i, :], lw=1.5,
                         label=rf"$\dot{{\theta}}={td_value:+d}$ rad/s")
        row = adv[i, :]
        idx = np.flatnonzero(np.sign(row[:-1]) != np.sign(row[1:]))
        if idx.size:
            j = idx[0]
            t0, t1 = theta[j], theta[j + 1]
            v0, v1 = row[j], row[j + 1]
            cross = t0 - v0 * (t1 - t0) / (v1 - v0) if v1 != v0 else 0.5 * (t0 + t1)
            ax3.scatter([cross], [0], s=22, color=line.get_color(), zorder=3)
    ax3.axhline(0, c="k", lw=0.8)
    ax3.axvline(0, c="k", lw=0.6, alpha=0.5)
    ax3.set_xlabel(r"摆杆角度 $\theta$ (rad)")
    ax3.set_ylabel("Q(右) − Q(左)")
    ax3.set_ylim(-3, 3)
    ax3.set_title("不同角速度下的动作优势剖面（圆点为切换角度，纵轴截断到 ±3）")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8, ncol=5)

    fig.suptitle(r"状态空间切片（固定 $x=0,\ \dot{x}=0$）上的 Q 值与贪婪策略", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "policy.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 8/9：模型效果可视化——一次贪婪回合的轨迹、快照与动画
# ---------------------------------------------------------------------------
def fig_rollout(seed: int, obs: np.ndarray, acts: np.ndarray, full: bool) -> None:
    """把一次贪婪回合画成时间序列、姿态快照和 GIF。"""
    x, theta = obs[:, 0], obs[:, 2]
    t = np.arange(len(x))
    n_steps = len(acts)

    # ---- 位置、角度、动作时间序列与状态相图 ----
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.2))
    axes[0].plot(t, x, color="#1f77b4", lw=1.2)
    axes[0].axhline(2.4, ls="--", c="grey", lw=0.9)
    axes[0].axhline(-2.4, ls="--", c="grey", lw=0.9)
    axes[0].set_title("小车位置 $x$")
    axes[0].set_xlabel("时间步")
    axes[0].set_ylabel("位置 (m)")
    axes[0].set_ylim(-2.6, 2.6)

    axes[1].plot(t, theta, color="#d62728", lw=1.2)
    axes[1].axhline(0.2095, ls="--", c="grey", lw=0.9)
    axes[1].axhline(-0.2095, ls="--", c="grey", lw=0.9)
    axes[1].set_title(r"摆杆角度 $\theta$")
    axes[1].set_xlabel("时间步")
    axes[1].set_ylabel("角度 (rad)")
    axes[1].set_ylim(-0.24, 0.24)

    # 动作画成阶梯图：+1 表示右推，-1 表示左推（为了视觉上居中）。
    axes[2].step(t[:-1], np.where(acts == 1, 1, -1), where="post",
                 color="#2ca02c", lw=1.0)
    axes[2].set_yticks([-1, 1])
    axes[2].set_yticklabels(["左", "右"])
    axes[2].set_ylim(-1.4, 1.4)
    axes[2].set_title("动作序列（前 120 步）")
    axes[2].set_xlabel("时间步")
    axes[2].set_xlim(0, min(120, n_steps))

    # 相图：把 (θ, θ̇) 平面上的实际轨迹按动作着色，可看出策略在状态空间
    # 中走出的极限环，以及左右推之间的切换位置。
    axes[3].plot(theta[:-1], obs[:-1, 3], color="grey", lw=0.5, alpha=0.35)
    axes[3].scatter(theta[:-1], obs[:-1, 3], c=acts, cmap="coolwarm",
                    s=7, vmin=0, vmax=1)
    axes[3].set_title("状态相图（蓝=左推，红=右推）")
    axes[3].set_xlabel(r"摆杆角度 $\theta$ (rad)")
    axes[3].set_ylabel(r"角速度 $\dot{\theta}$ (rad/s)")

    for ax in axes:
        ax.grid(alpha=0.25)
    status = "跑满 500 步" if full else f"第 {n_steps} 步终止"
    fig.suptitle(f"贪婪策略一次评估回合（seed={seed}，{status}）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "rollout_curves.png")
    plt.close(fig)

    # ---- 6 个时刻的姿态快照 ----
    # 等间隔取 5 个动作时刻时可能恰好全是同一个动作，读起来像策略只会推一边。
    # 这里在目标时刻附近找一个期望动作，让快照交替展示左推和右推。
    times = []
    for k, target in enumerate(np.linspace(0, n_steps - 1, 5, dtype=int)):
        desired = k % 2
        lo, hi = max(0, target - 30), min(n_steps - 1, target + 30)
        cand = np.arange(lo, hi + 1)
        fits = cand[acts[cand] == desired]
        times.append(int(fits[np.argmin(np.abs(fits - target))]) if fits.size else int(target))
    times.append(n_steps)
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.6))
    for ax, k in zip(axes.ravel(), times):
        # 状态 k 对应的动作是 acts[k]；到达最终状态时没有动作。
        a = int(acts[k]) if k < n_steps else None
        draw_cartpole(ax, x[k], theta[k], a)
        ax.set_title(
            f"t={k}  x={x[k]:+.2f}  θ={theta[k]:+.3f}"
            + ("" if a is None else ("  推右" if a == 1 else "  推左")),
            fontsize=9,
        )
    fig.suptitle("贪婪策略控制过程：关键时刻的小车与摆杆姿态", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "rollout_frames.png")
    plt.close(fig)

    make_gif(obs, acts)


def make_gif(obs: np.ndarray, acts: np.ndarray) -> None:
    """把已录好的贪婪回合画成 GIF，便于验收时直接播放。"""
    n_steps = len(acts)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.axis("off")

    def update(k: int):
        ax.clear()
        ax.axis("off")
        a = int(acts[k]) if k < n_steps else None
        draw_cartpole(ax, obs[k, 0], obs[k, 2], a)
        ax.set_title(f"t = {k}   θ = {obs[k, 2]:+.3f} rad", fontsize=10)

    # 每 5 步取一帧，500 步约 100 帧，播放约 10 秒。
    frames = list(range(0, n_steps + 1, 5))
    anim = animation.FuncAnimation(fig, update, frames=frames, interval=100)
    anim.save(FIGS / "cartpole_greedy.gif", writer=animation.PillowWriter(fps=10))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 入口：一次生成统计表和全部图表
# ---------------------------------------------------------------------------
def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)

    # ---------- 统计汇总 ----------
    rows = [s for name in ORDER if (s := summarize(name)) is not None]
    if not rows:
        raise SystemExit("没有找到训练结果，请先运行：uv run python experiments.py")

    net = load_net(best_run("baseline"))
    seed, obs, acts, full = pick_demo_rollout(net)
    me = model_effect(net, seed, obs, acts, full)
    payload = {"groups": rows, "model_effect": me}
    (OUTPUTS / "analysis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    header = (
        f"{'config':16s} {'seeds':>5s} {'greedy mean±std':>18s} "
        f"{'solve':>6s} {'500步':>6s} {'final':>7s} {'增益':>7s} "
        f"{'last50':>8s} {'AUC':>7s} {'conv ep':>9s} {'solved':>7s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        conv = f"{r['conv_mean']:.0f}" if r["conv_mean"] is not None else "—"
        print(
            f"{r['name']:16s} {r['n_seeds']:5d} "
            f"{r['greedy_mean']:8.1f} ± {r['greedy_std']:5.1f} "
            f"{r['solve_rate']:6.0%} {r['max_rate']:6.0%} "
            f"{r['final_mean']:7.1f} {r['checkpoint_gain']:7.1f} "
            f"{r['train_last50']:8.1f} {r['auc']:7.1f} "
            f"{conv:>9s} {r['conv_solved_seeds']:>7s}"
        )

    print(
        f"\n模型效果：seed={me['seed']} steps={me['steps']} "
        f"max|x|={me['max_abs_x']:.2f} max|θ|={me['max_abs_theta']:.3f} "
        f"mean|θ|={me['mean_abs_theta']:.3f} 切换={me['action_switches']} "
        f"右推占比={me['right_action_ratio']:.0%}"
    )
    print(
        f"动作裕度：mean|ΔQ|={me['mean_abs_adv']:.4f} "
        f"median={me['median_abs_adv']:.4f} "
        f"|ΔQ|>0.1 的步数占比={me['frac_abs_adv_above_0.1']:.1%}"
    )
    print(f"\nwritten to {OUTPUTS / 'analysis.json'}")

    # ---------- 图表 ----------
    fig_baseline_curves()
    fig_validation()
    fig_ablation()
    fig_sweep(
        [
            ("gamma_0.90", "γ = 0.90"),
            ("gamma_0.95", "γ = 0.95"),
            ("baseline", "γ = 0.99"),
            ("gamma_1.00", "γ = 1.00"),
        ],
        "折扣因子 γ 的影响", "sweep_gamma.png", "γ",
    )
    fig_sweep(
        [
            ("epsdecay_0.980", "ε 衰减 = 0.980"),
            ("baseline", "ε 衰减 = 0.995"),
            ("epsdecay_0.999", "ε 衰减 = 0.999"),
        ],
        "ε 衰减系数的影响", "sweep_epsdecay.png", "ε decay",
    )
    fig_greedy_bar()
    fig_policy(net)
    fig_rollout(seed, obs, acts, full)
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
