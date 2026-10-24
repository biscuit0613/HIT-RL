"""实验数据汇总与报告图表生成工具。

用法：
    uv run python report_tools.py

一次完成三件事：
    outputs/analysis.json —— 各组配置的汇总指标
    终端统计表            —— 可直接抄进报告的数值
    outputs/figures/*     —— 报告用图，以及验收演示用的 GIF

统计指标：
    greedy_mean   训练结束后贪婪（argmax）策略 100 回合的平均回报（跨种子均值 ± 标准差）
    solve_rate    贪婪评估中回报 >= 475 的回合占比
    max_rate      贪婪评估中跑满 500 步的回合占比
    train_last50  训练最后 50 回合的平均回报（动作仍按 π 随机采样）
    auc           训练回报曲线全程平均值，反映"学得多快"
    conv_update   验证集贪婪评估首次达到 475 的更新轮数，每 10 轮评估一次
    explained_variance  训练全程回合上 Critic 预测的解释方差
                  EV = 1 − Var(G−V)/Var(G)（收敛段 G 方差趋近 0，EV 只在
                  全程上有意义）
    critic_mae_last     训练后 1/4 回合上 |V(s₀) − G₀| 平均绝对误差
    clip_frac_end 训练后 1/4 轮的平均截断比例（PPO 专项）

PPO 与 DQN 日志结构的差异：DQN 全部指标按"回合"对齐；PPO 的探索度、
损失、ratio 等都产生于"更新轮"（一轮 = 采 8 条完整回合 + 多次小批量优化），
因此图中有"回合"与"更新轮"两条横轴，绘图时分别处理。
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

from ppo import ActorCritic, Config  # noqa: E402

OUTPUTS = Path(__file__).parent / "outputs"
FIGS = OUTPUTS / "figures"
WINDOW_EP = 40   # 逐回合曲线的滑动平均窗口（回合）
WINDOW_UPD = 10  # 逐更新轮曲线的滑动平均窗口（轮）

# 输出顺序与报告中的表格、图例一致。
ORDER = [
    "baseline", "no_clip", "no_entropy", "no_gae",
    "clip_0.10", "clip_0.30",
    "lambda_0.80", "lambda_1.00",
    "lr_1e-04", "lr_1e-03",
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


def load_net(run: dict) -> ActorCritic:
    """把 run 中保存的网络参数恢复成 ActorCritic。"""
    cfg = Config()
    net = ActorCritic(4, 2, cfg)
    net.actor.load_state_dict(
        {k: torch.tensor(v) for k, v in run["state_dict"]["actor"].items()})
    net.critic.load_state_dict(
        {k: torch.tensor(v) for k, v in run["state_dict"]["critic"].items()})
    net.actor.eval()
    net.critic.eval()
    return net


# ---------------------------------------------------------------------------
# 统计汇总
# ---------------------------------------------------------------------------
def first_val_reach(run: dict, threshold: float = 475) -> int | None:
    """验证集贪婪回报首次达到阈值的更新轮数；未达到返回 None。

    训练回合的动作按 π 随机采样，策略学好后熵仍 >0，采样回报天然低于
    贪婪回报，因此收敛轮数改用验证集贪婪评估判断。每 10 轮评估一次，
    分辨率即为 10 轮。
    """
    for row in run.get("val_history", []):
        if row["mean"] >= threshold:
            return int(row["update"])
    return None


def explained_variance(run: dict) -> float:
    """全程回合上 Critic 的预测质量 EV = 1 − Var(G−V)/Var(G)。

    G 是回合起始状态的实际折扣回报，V 是采集时 Critic 的预测。
    EV→1 表示 Critic 几乎完全解释了回报的波动；EV≤0 表示预测不如直接用均值。
    注意：EV 只在训练全程上有意义——策略收敛后所有回合的 G 几乎相同
    （都是 500 步截断 → G≈99.2），分母方差趋近 0，只看后段会得到
    无意义的巨大负值。后段的预测质量改用平均绝对误差 |V−G| 衡量。
    """
    v = np.array(run["ep_v_pred"])
    g = np.array(run["ep_disc_return"])
    var_resid = float(np.var(g - v))
    var_g = float(np.var(g))
    return 1.0 - var_resid / (var_g + 1e-12)


def critic_mae_last_quarter(run: dict) -> float:
    """训练后 1/4 回合上 |V(s₀) − G₀| 的平均值（收敛段的预测误差）。"""
    v = np.array(run["ep_v_pred"][-500:])
    g = np.array(run["ep_disc_return"][-500:])
    return float(np.mean(np.abs(v - g)))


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
    ev = np.array([explained_variance(r) for r in runs])
    mae = np.array([critic_mae_last_quarter(r) for r in runs])
    clip_end = np.array([np.mean(r["clip_fracs"][-60:]) for r in runs])
    ent_end = np.array([np.mean(r["entropies"][-60:]) for r in runs])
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
        "explained_variance": float(ev.mean()),
        "critic_mae_last": float(mae.mean()),
        "clip_frac_end": float(clip_end.mean()),
        "entropy_end": float(ent_end.mean()),
        "conv_updates": solved,
        "conv_mean": float(np.mean(solved)) if solved else None,
        "conv_solved_seeds": f"{len(solved)}/{len(conv)}",
        "train_seconds": float(np.nanmean(seconds)),
    }


# ---------------------------------------------------------------------------
# 贪婪回合与模型效果统计
# ---------------------------------------------------------------------------
def greedy_rollout(net: ActorCritic, seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """用纯贪婪策略（argmax π）跑一个回合，返回 (观测序列, 动作序列, 是否跑满 500 步)。

    观测序列形状为 (T+1, 4)，包含初始观测与每一步之后的观测。
    """
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    obs_list, act_list = [obs], []
    done = truncated = False
    while not (done or truncated):
        with torch.no_grad():
            logits = net.actor(torch.from_numpy(obs.astype(np.float32)))
            a = int(logits.argmax().item())
        obs, _, done, truncated, _ = env.step(a)
        obs_list.append(obs)
        act_list.append(a)
    env.close()
    return np.array(obs_list), np.array(act_list), bool(truncated and not done)


def pick_demo_rollout(net: ActorCritic) -> tuple[int, np.ndarray, np.ndarray, bool]:
    """在固定候选种子里找第一个跑满 500 步的回合，作为可视化样本。"""
    for seed in range(2026, 2076):
        obs, acts, full = greedy_rollout(net, seed)
        if full:
            return seed, obs, acts, full
    obs, acts, full = greedy_rollout(net, 2026)
    return 2026, obs, acts, full


def model_effect(net: ActorCritic, seed: int, obs: np.ndarray,
                 acts: np.ndarray, full: bool) -> dict:
    """汇总"模型效果可视化"所需的数值：轨迹统计与动作概率裕度。"""
    x, theta = obs[:, 0], obs[:, 2]
    switches = int(np.sum(acts[1:] != acts[:-1])) if len(acts) > 1 else 0

    # 实际轨迹上两个动作的概率差 |2π(右)−1|。差越小越接近平局，
    # 相当于 DQN 报告里的"动作裕度"，这里换成策略概率的表述。
    with torch.no_grad():
        probs = torch.softmax(
            net.actor(torch.from_numpy(obs.astype(np.float32))), dim=1).numpy()
    margin = np.abs(probs[:, 1] - probs[:, 0])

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
        "mean_prob_margin": float(np.mean(margin)),
        "median_prob_margin": float(np.median(margin)),
        "frac_margin_above_0.5": float(np.mean(margin > 0.5)),
        "entropy_traj": float(np.mean(
            -np.sum(probs * np.log(probs + 1e-12), axis=1))),
    }


# ---------------------------------------------------------------------------
# 通用绘图工具
# ---------------------------------------------------------------------------
def smooth(x: np.ndarray, w: int) -> np.ndarray:
    """简单滑动平均。

    前面补 w-1 个首值再卷积，使输出长度与输入相同，避免曲线起点塌陷。
    """
    if w <= 1:
        return x
    kernel = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, x[0]), x])
    return np.convolve(pad, kernel, mode="valid")


def band(ax, runs: list[dict], key: str, label: str, color: str,
         w: int = WINDOW_EP) -> None:
    """画跨种子的均值曲线与 ±1 标准差阴影带。

    先处理 NaN，再逐种子平滑，最后在相同坐标上求均值和标准差。
    """
    series = []
    for r in runs:
        arr = np.array(r[key], dtype=float)
        if np.isnan(arr).all():
            continue
        if np.isnan(arr).any():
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
# 图 1：基线训练曲线（报告要求的四条主曲线）
# ---------------------------------------------------------------------------
def fig_baseline_curves() -> None:
    """2×2：Episode Return / Actor 探针概率 / Critic 损失 / Exploration(策略熵)。"""
    runs = load_runs("baseline")
    if not runs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))

    # (a) Episode Return：横轴是回合编号（每轮更新采集 8 条回合）。
    band(axes[0, 0], runs, "returns", "基线 PPO", "#1f77b4")
    axes[0, 0].set_title("Episode Return 曲线（逐回合）")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("累计回报")
    axes[0, 0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[0, 0].text(5, 482, "求解阈值 475", fontsize=8, color="grey")

    # (b) Actor 在探针状态上输出"右推"概率的变化：从 0.5 附近出发，
    # 两条镜像探针状态最终走向两个极端，说明策略学到了倾斜方向与推力的关系。
    for i, (pname, color) in enumerate(
            zip(["theta+0.1", "theta-0.1"], ["#d62728", "#2ca02c"])):
        series = np.array([smooth(np.array(r["probe_probs"][pname]), 5)
                           for r in runs])
        mean, std = series.mean(axis=0), series.std(axis=0)
        x = np.arange(len(mean))
        label = r"探针 $\theta=+0.1$" if pname == "theta+0.1" else r"探针 $\theta=-0.1$"
        axes[0, 1].plot(x, mean, color=color, lw=1.6, label=label)
        axes[0, 1].fill_between(x, mean - std, mean + std, color=color,
                                alpha=0.18, lw=0)
    axes[0, 1].axhline(0.5, ls="--", c="grey", lw=0.9)
    axes[0, 1].set_title("Actor 策略概率 π(右推|s) 变化曲线（逐更新轮）")
    axes[0, 1].set_xlabel("Update")
    axes[0, 1].set_ylabel(r"$\pi$(右推 | 探针状态)")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].legend(fontsize=8)

    # (c) Critic 损失：对数纵轴。V 值量级随策略变好而增大（~0 到 ~99），
    # 不能简单把"loss 变大"理解为训练变差。
    band(axes[1, 0], runs, "critic_losses", "基线 PPO", "#9467bd", w=WINDOW_UPD)
    axes[1, 0].set_title("Critic 损失曲线（逐更新轮）")
    axes[1, 0].set_xlabel("Update")
    axes[1, 0].set_ylabel("价值损失（Huber）")
    axes[1, 0].set_yscale("log")

    # (d) Exploration：PPO 没有 ε，探索强度用策略熵刻画。
    # 2 动作分布的熵上限 ln2≈0.693（完全随机），下限 0（确定性策略）。
    band(axes[1, 1], runs, "entropies", "基线 PPO", "#ff7f0e", w=WINDOW_UPD)
    axes[1, 1].axhline(np.log(2), ls="--", c="grey", lw=0.9)
    axes[1, 1].text(5, 0.70, "最大熵 ln2", fontsize=8, color="grey")
    axes[1, 1].set_title("Exploration 曲线：策略熵（逐更新轮）")
    axes[1, 1].set_xlabel("Update")
    axes[1, 1].set_ylabel("平均熵 (nats)")

    for ax in axes.ravel():
        ax.grid(alpha=0.25)
    fig.suptitle(f"PPO 基线训练曲线（{len(runs)} 个随机种子，均值 ± 标准差）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "baseline_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 2：Critic 预测未来回报情况
# ---------------------------------------------------------------------------
def fig_critic_prediction() -> None:
    """左：V(s0) 预测与实际折扣回报的逐回合曲线；右：后 1/4 回合散点 + 对角线。"""
    runs = load_runs("baseline")
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    band(axes[0], runs, "ep_v_pred", "Critic 预测 $V(s_0)$", "#1f77b4")
    band(axes[0], runs, "ep_disc_return", "实际折扣回报 $G_0$", "#d62728")
    axes[0].set_title("Critic 预测 vs 实际（回合起点，逐回合）")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel(r"折扣回报 $\sum \gamma^t r_t$")
    axes[0].legend(fontsize=8)

    # 散点：全部训练回合（4 条曲线 × 5 种子）。早期 V 明显滞后于实际回报，
    # 点落在对角线下方；收敛后 G 几乎恒为 99.2，点贴在对角线附近一小簇内。
    all_v, all_g = [], []
    for r in runs:
        all_v += r["ep_v_pred"]
        all_g += r["ep_disc_return"]
    all_v, all_g = np.array(all_v), np.array(all_g)
    axes[1].scatter(all_v, all_g, s=3, alpha=0.10, color="#1f77b4")
    lo = min(all_v.min(), all_g.min()) - 2
    hi = max(all_v.max(), all_g.max()) + 2
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=0.9, label="理想预测 V=G")
    mae = np.mean([critic_mae_last_quarter(r) for r in runs])
    axes[1].set_title(f"全部训练回合：预测 vs 实际（后 1/4 段 MAE={mae:.1f}）")
    axes[1].set_xlabel(r"$V(s_0)$ 预测")
    axes[1].set_ylabel(r"$G_0$ 实际")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGS / "critic_prediction.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 3：PPO 专项——策略比例与截断情况
# ---------------------------------------------------------------------------
def fig_ppo_diagnostics() -> None:
    """2×2：ratio 均值 / ratio 峰值 / 截断比例 / 近似 KL，PPO 的核心健康指标。"""
    runs = load_runs("baseline")
    if not runs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))

    band(axes[0, 0], runs, "ratio_means", "mean r(θ)", "#1f77b4", w=WINDOW_UPD)
    axes[0, 0].axhline(1.0, ls="--", c="grey", lw=0.9)
    axes[0, 0].set_title("新旧策略概率比均值（逐更新轮）")
    axes[0, 0].set_xlabel("Update")
    axes[0, 0].set_ylabel("mean r = π/π_old")

    band(axes[0, 1], runs, "ratio_maxs", "max r(θ)", "#d62728", w=WINDOW_UPD)
    axes[0, 1].axhline(1.2, ls="--", c="grey", lw=0.9)
    axes[0, 1].text(5, 1.21, "截断上界 1+ε", fontsize=8, color="grey")
    axes[0, 1].set_title("概率比峰值：是否顶到截断边界")
    axes[0, 1].set_xlabel("Update")
    axes[0, 1].set_ylabel("max r")

    band(axes[1, 0], runs, "clip_fracs", "clip fraction", "#2ca02c", w=WINDOW_UPD)
    axes[1, 0].set_title("截断样本占比（专项分析）")
    axes[1, 0].set_xlabel("Update")
    axes[1, 0].set_ylabel("被截断 minibatch 样本比例")

    band(axes[1, 1], runs, "kls", "approx KL", "#9467bd", w=WINDOW_UPD)
    axes[1, 1].set_title("近似 KL 散度：策略单步漂移量")
    axes[1, 1].set_xlabel("Update")
    axes[1, 1].set_ylabel("½·mean((r−1)²)")

    for ax in axes.ravel():
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"PPO 专项分析：策略比例与截断情况（{len(runs)} 个种子）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "ppo_diagnostics.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 4：验证集曲线与最优检查点
# ---------------------------------------------------------------------------
def fig_validation() -> None:
    """每个种子的验证集贪婪回报曲线 + 最优检查点位置。"""
    runs = load_runs("baseline")
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(runs)))

    for i, r in enumerate(runs):
        hist = r["val_history"]
        ups = [h["update"] for h in hist]
        means = [h["mean"] for h in hist]
        ax.plot(ups, means, lw=1.2, color=colors[i], alpha=0.85,
                label=f"seed {r['config']['seed']}")
        # 与 train.py 的检查点规则一致：并列时取"最新"的那个（argmax 取的是最早，故反向找）
        j = len(means) - 1 - int(np.argmax(means[::-1]))
        ax.scatter([ups[j]], [means[j]], marker="*", s=120,
                   color=colors[i], edgecolor="black", zorder=3)
    ax.axhline(475, ls="--", c="grey", lw=0.9)
    ax.set_xlabel("更新轮 Update")
    ax.set_ylabel("验证集贪婪回报")
    ax.set_ylim(0, 520)
    ax.set_title("验证集曲线（★ 为选中的最优检查点）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "validation_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 5：稳定机制消融
# ---------------------------------------------------------------------------
def fig_ablation() -> None:
    groups = [
        ("baseline", "完整 PPO", "#1f77b4"),
        ("no_clip", "去掉截断", "#d62728"),
        ("no_entropy", "去掉熵奖励", "#2ca02c"),
        ("no_gae", "λ=0（单步 TD 优势）", "#ff7f0e"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for name, label, color in groups:
        runs = load_runs(name)
        if not runs:
            continue
        band(axes[0], runs, "returns", label, color)
        band(axes[1], runs, "entropies", label, color, w=WINDOW_UPD)

    axes[0].set_title("消融实验：Episode Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("累计回报")
    axes[0].axhline(475, ls="--", c="grey", lw=0.9)
    axes[1].set_title("消融实验：策略熵")
    axes[1].set_xlabel("Update")
    axes[1].set_ylabel("平均熵 (nats)")
    axes[1].axhline(np.log(2), ls="--", c="grey", lw=0.9)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 6：超参数扫描（三组并排一张图，省版面）
# ---------------------------------------------------------------------------
def fig_sweep_all(panels: list[tuple[list[tuple[str, str]], str, str]]) -> None:
    """panels 为 (系列列表, 子图标题, 图例标题) 的三元组，横向并排输出。"""
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, axes = plt.subplots(1, len(panels), figsize=(12.6, 3.7))
    for ax, (series, title, legend_title) in zip(axes, panels):
        for i, (name, label) in enumerate(series):
            runs = load_runs(name)
            if not runs:
                continue
            band(ax, runs, "returns", label, colors[i % len(colors)])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Episode", fontsize=9)
        ax.set_ylabel("累计回报", fontsize=9)
        ax.axhline(475, ls="--", c="grey", lw=0.9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, title=legend_title, title_fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "sweep_all.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 9：贪婪策略评估柱状图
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
# 图 10：状态切片上的策略概率与 Critic 价值
# ---------------------------------------------------------------------------
def fig_policy(net: ActorCritic) -> None:
    """固定 x=0, ẋ=0，在 (θ, θ̇) 平面上画策略概率、决策边界与 V(s)。

    三个热图分别回答：
      (a) π(右推|s)：颜色即概率，策略对每个状态的"倾向"；
      (b) 决策边界：π=0.5 的等值线（贪婪策略的切换面）；
      (c) V(s)：Critic 学到的状态价值分布——越接近竖直向上价值越高。
    底部在不同 θ̇ 上画 π(右推) 随 θ 的剖面，穿零点即切换角度。
    这正是"基于策略的方法"与 DQN 报告"Q 值切片"的对应物：
    这里直接可视化的是概率本身，不需要 argmax 间接提取。
    """
    n = 200
    theta = np.linspace(-0.21, 0.21, n)
    theta_dot = np.linspace(-2.0, 2.0, n)
    TH, TD = np.meshgrid(theta, theta_dot)
    states = np.stack(
        [np.zeros(TH.size), np.zeros(TH.size), TH.ravel(), TD.ravel()], axis=1
    ).astype(np.float32)
    with torch.no_grad():
        probs = torch.softmax(net.actor(torch.from_numpy(states)), dim=1).numpy()
        v = net.critic(torch.from_numpy(states)).numpy()
    p_right = probs[:, 1].reshape(n, n)
    vmax_grid = v.reshape(n, n)
    ext = [theta[0], theta[-1], theta_dot[0], theta_dot[-1]]

    fig = plt.figure(figsize=(10.5, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(p_right, origin="lower", aspect="auto", extent=ext,
                     cmap="coolwarm", vmin=0, vmax=1)
    ax0.set_title(r"策略概率 $\pi$(右推 | s)")
    fig.colorbar(im0, ax=ax0)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(p_right, origin="lower", aspect="auto", extent=ext,
                     cmap="coolwarm", vmin=0, vmax=1)
    # π=0.5 等值线：采样策略下两个动作概率相等的状态集合，
    # 也是贪婪（argmax）策略的切换边界。
    ax1.contour(TH, TD, p_right - 0.5, levels=[0], colors="k", linewidths=1.2)
    ax1.set_title("决策边界（黑线：π=0.5 等值线）")
    fig.colorbar(im1, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(vmax_grid, origin="lower", aspect="auto", extent=ext,
                     cmap="viridis")
    ax2.set_title(r"Critic 价值 $V(s)$")
    fig.colorbar(im2, ax=ax2)

    for ax in (ax0, ax1, ax2):
        ax.set_xlabel(r"摆杆角度 $\theta$ (rad)")
        ax.set_ylabel(r"角速度 $\dot{\theta}$ (rad/s)")
        ax.axvline(0, c="k", lw=0.6, alpha=0.5)
        ax.axhline(0, c="k", lw=0.6, alpha=0.5)

    # (d) 不同角速度下的 π(右推) 剖面：曲线穿 0.5 的位置就是切换角度。
    ax3 = fig.add_subplot(gs[1, :])
    for td_value in (-2, -1, 0, 1, 2):
        i = int(np.argmin(np.abs(theta_dot - td_value)))
        line, = ax3.plot(theta, p_right[i, :], lw=1.5,
                         label=rf"$\dot{{\theta}}={td_value:+d}$ rad/s")
        row = p_right[i, :] - 0.5
        idx = np.flatnonzero(np.sign(row[:-1]) != np.sign(row[1:]))
        if idx.size:
            j = idx[0]
            t0, t1 = theta[j], theta[j + 1]
            v0, v1 = row[j], row[j + 1]
            cross = t0 - v0 * (t1 - t0) / (v1 - v0) if v1 != v0 else 0.5 * (t0 + t1)
            ax3.scatter([cross], [0.5], s=22, color=line.get_color(), zorder=3)
    ax3.axhline(0.5, c="k", lw=0.8, ls="--")
    ax3.axvline(0, c="k", lw=0.6, alpha=0.5)
    ax3.set_xlabel(r"摆杆角度 $\theta$ (rad)")
    ax3.set_ylabel(r"$\pi$(右推 | s)")
    ax3.set_ylim(0, 1)
    ax3.set_title("不同角速度下的策略概率剖面（圆点为 π=0.5 的切换角度）")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8, ncol=5)

    fig.suptitle(r"状态空间切片（固定 $x=0,\ \dot{x}=0$）上的策略概率与 Critic 价值",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "policy.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 11/12：模型效果可视化——一次贪婪回合的轨迹、快照与动画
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

    axes[2].step(t[:-1], np.where(acts == 1, 1, -1), where="post",
                 color="#2ca02c", lw=1.0)
    axes[2].set_yticks([-1, 1])
    axes[2].set_yticklabels(["左", "右"])
    axes[2].set_ylim(-1.4, 1.4)
    axes[2].set_title("动作序列（前 120 步）")
    axes[2].set_xlabel("时间步")
    axes[2].set_xlim(0, min(120, n_steps))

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

    # ---- 关键时刻的姿态快照 ----
    # 等间隔取时刻时可能恰好全是同一个动作，这里在目标时刻附近
    # 找一个期望动作，让快照交替展示左推和右推。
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
        f"{'config':14s} {'seeds':>5s} {'greedy mean±std':>18s} "
        f"{'solve':>6s} {'500步':>6s} {'last50':>8s} {'AUC':>7s} "
        f"{'conv upd':>9s} {'solved':>7s} {'EV':>6s} {'MAE末':>7s} "
        f"{'clip末':>7s} {'熵末':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        conv = f"{r['conv_mean']:.0f}" if r["conv_mean"] is not None else "—"
        print(
            f"{r['name']:14s} {r['n_seeds']:5d} "
            f"{r['greedy_mean']:8.1f} ± {r['greedy_std']:5.1f} "
            f"{r['solve_rate']:6.0%} {r['max_rate']:6.0%} "
            f"{r['train_last50']:8.1f} {r['auc']:7.1f} "
            f"{conv:>9s} {r['conv_solved_seeds']:>7s} "
            f"{r['explained_variance']:6.2f} {r['critic_mae_last']:7.1f} "
            f"{r['clip_frac_end']:7.1%} {r['entropy_end']:6.3f}"
        )

    print(
        f"\n模型效果：seed={me['seed']} steps={me['steps']} "
        f"max|x|={me['max_abs_x']:.2f} max|θ|={me['max_abs_theta']:.3f} "
        f"mean|θ|={me['mean_abs_theta']:.3f} 切换={me['action_switches']} "
        f"右推占比={me['right_action_ratio']:.0%}"
    )
    print(
        f"动作概率裕度：mean|2π−1|={me['mean_prob_margin']:.3f} "
        f"median={me['median_prob_margin']:.3f} "
        f"裕度>0.5 的步数占比={me['frac_margin_above_0.5']:.1%} "
        f"轨迹平均熵={me['entropy_traj']:.3f}"
    )
    print(f"\nwritten to {OUTPUTS / 'analysis.json'}")

    # ---------- 图表 ----------
    fig_baseline_curves()
    fig_critic_prediction()
    fig_ppo_diagnostics()
    fig_validation()
    fig_ablation()
    fig_sweep_all(
        [
            ([("clip_0.10", "ε = 0.10"), ("baseline", "ε = 0.20"),
              ("clip_0.30", "ε = 0.30")], "截断范围 ε", "clip ε"),
            ([("no_gae", "λ = 0（TD(0)）"), ("lambda_0.80", "λ = 0.80"),
              ("baseline", "λ = 0.95"), ("lambda_1.00", "λ = 1.00（MC）")],
             "GAE λ", "GAE λ"),
            ([("lr_1e-04", "lr = 1e-4"), ("baseline", "lr = 3e-4"),
              ("lr_1e-03", "lr = 1e-3")], "学习率", "lr"),
        ]
    )
    fig_greedy_bar()
    fig_policy(net)
    fig_rollout(seed, obs, acts, full)
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
