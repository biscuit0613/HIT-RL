"""状态转移模型的训练与评估（lab4 主训练脚本）。

一次训练任务的完整流程：
    1. 生成/加载数据：随机采样 (s_t, u_t)，用真实动力学算 s_{t+1}，
       按 70/15/15 切成训练/验证/测试集；
    2. 建模：direct（实验一，直接回归 s_{t+1}）或 delta（实验二，回归
       s_{t+1} − s_t 再残差合成），两者网络结构、参数量完全一致；
    3. 训练：小批量 Adam + 余弦退火，逐 epoch 记录验证集原始单位 RMSE；
    4. 评估：一步预测 RMSE（实验三）、多步滚动预测误差曲线（实验四）。

可单独运行做调试：
    uv run python train.py --mode delta --seed 0
批量实验矩阵请运行 experiments.py，图表生成请运行 report_tools.py。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import car_env
from models import DeltaModel, DirectModel, count_parameters

# ---------------- 默认超参数（基线配置，报告表 1） ----------------
DEFAULTS = dict(
    n_data=40_000,     # 总样本数（40000 → 训练 28000 / 验证 6000 / 测试 6000）
    hidden=128,        # 隐藏层宽度（两层同宽）
    epochs=200,        # 训练轮数
    batch_size=256,
    lr=1e-3,           # Adam 初始学习率，余弦退火到 0
    weight_decay=1e-4, # 轻微 L2 正则
    horizon=50,        # 多步滚动预测长度 H
    n_rollout=500,     # 滚动预测的独立轨迹条数
    normalize=True,    # 是否按训练集统计量标准化（消融项之一）
)


def set_seed(seed: int):
    """同时固定 NumPy 与 PyTorch 的随机流。

    数据采样、minibatch 洗牌、网络初始化三处随机性都只由这一个种子决定，
    保证"同配置不同种子只差随机性、同种子不同配置只差被消融的因素"。
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def make_data(n_data: int, seed: int):
    """生成并划分数据集，返回 (train, val, test) 三个 (Z, S_next) 张量组。

    数据由 seed 派生（seed*1000+7），因此同一 seed 下 direct / delta 两种
    模型看到完全相同的三块数据，结构对比才公平。
    """
    z, s_next = car_env.generate_dataset(n_data, seed=seed * 1000 + 7)
    (ztr, str_), (zva, sva), (zte, ste) = car_env.split_dataset(z, s_next, seed=seed)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return ((t(ztr), t(str_)), (t(zva), t(sva)), (t(zte), t(ste)))


def predict_with(model, z, mode: str) -> torch.Tensor:
    """批量一步预测（原始物理单位）：输入 [x,v,u]，返回 hat{s}_{t+1}。

    delta 模式在这里做残差合成 hat{s}' = s + g(z/sigma x)·sigma Delta。把合成写在这一个
    函数里，训练监控、测试评估、滚动预测三条路径共用同一份实现，
    不会出现"评估代码和模型定义不一致"的经典错误。
    """
    out = model(z / model.x_std) * model.y_std
    if mode == "delta":
        return z[:, :2] + out
    return out


# ----------------------------------------------------------------------
# 训练
# ----------------------------------------------------------------------
def train_one(mode: str, seed: int, **overrides):
    """训练一个模型并返回全部记录（历史曲线 + 一步/滚动评估结果）。

    参数：
        mode  —— "direct"（实验一）或 "delta"（实验二）；
        seed  —— 随机种子（决定数据、初始化、minibatch 顺序）；
        overrides —— 覆盖 DEFAULTS 的任意超参（数据量/宽度/轮数/是否归一化…）。
    """
    cfg = {**DEFAULTS, **overrides}
    if mode not in ("direct", "delta"):
        raise ValueError(f"未知模式 {mode}，应为 direct 或 delta")
    set_seed(seed)
    (train_z, train_s), (val_z, val_s), (test_z, test_s) = make_data(cfg["n_data"], seed)

    # ---- 归一化器：只除标准差、不减均值 ----
    # 不减均值是刻意的：x/v/u 本身关于 0 对称，去均值无收益；而增量模型
    # 必须在原始空间做 s + Δs 的残差合成，输入若被平移，合成公式就错了。
    x_std = train_z.std(dim=0).clamp_min(1e-6) if cfg["normalize"] else torch.ones(3)
    delta_train = train_s - train_z[:, :2]
    # direct 回归绝对量 σ_{s'}；delta 回归增量 σ_Δ。增量各维尺度差大，
    # 各自归一后 MSE 对位置/速度两维权重才相当。
    y_std = (train_s if mode == "direct" else delta_train).std(dim=0).clamp_min(1e-6)
    if not cfg["normalize"]:
        y_std = torch.ones(2)

    model = (DirectModel if mode == "direct" else DeltaModel)(cfg["hidden"])
    model.x_std, model.y_std = x_std, y_std

    # 回归目标（标准化空间内）
    y_train = (train_s if mode == "direct" else delta_train) / y_std

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed) 

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_rmse_x": [], "val_rmse_v": []}
    n = train_z.shape[0]
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            loss = loss_fn(model(train_z[idx] / x_std), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()

        # 验证损失统一换算回"原始物理单位 RMSE"（两种模型都最终预测 s_{t+1}，
        # 因此该口径下 direct 与 delta 的学习曲线可直接比较）
        model.eval()
        with torch.no_grad():
            val_rmse = ((predict_with(model, val_z, mode) - val_s) ** 2).mean(dim=0).sqrt()
        history["epoch"].append(epoch)
        history["train_loss"].append(total / n)
        history["val_loss"].append(float(val_rmse.mean()))
        history["val_rmse_x"].append(float(val_rmse[0]))
        history["val_rmse_v"].append(float(val_rmse[1]))

    train_seconds = time.time() - t0

    # ---- 实验三：一步预测（测试集，原始物理单位） ----
    model.eval()
    with torch.no_grad():
        err = predict_with(model, test_z, mode) - test_s
        rmse = err.pow(2).mean(dim=0).sqrt()
        mae = err.abs().mean(dim=0)
        # R²（相对"恒等基线"ŝ_{t+1}=s_t）：直接模型若只学会复述输入，
        # 相对恒等基线的增益为 0；该指标把"预测绝对量"与"预测变化量"
        # 的难易差异量化出来。
        ss_base = (test_s - test_z[:, :2]).pow(2).sum(dim=0)
        r2 = 1.0 - err.pow(2).sum(dim=0) / ss_base
    one_step = {
        "rmse_x": float(rmse[0]), "rmse_v": float(rmse[1]),
        "mae_x": float(mae[0]), "mae_v": float(mae[1]),
        "r2_vs_identity_x": float(r2[0]), "r2_vs_identity_v": float(r2[1]),
    }

    # ---- 实验四：多步滚动预测 ----
    rollout = evaluate_rollout(model, mode, cfg, seed)

    return {
        "config": {"mode": mode, "seed": seed, **cfg},
        "params": count_parameters(model),
        "train_seconds": train_seconds,
        "history": history,
        "one_step": one_step,
        "rollout": rollout,
        # 权重转 numpy 列表后才能 JSON 序列化（report_tools 重绘散点图用）
        "final_state": {k: v.numpy().tolist() for k, v in model.state_dict().items()},
    }


# ----------------------------------------------------------------------
# 实验四：多步滚动预测
# ----------------------------------------------------------------------
def evaluate_rollout(model, mode: str, cfg: dict, seed: int):
    """H 步滚动预测：ŝ_{t+1} = f_θ(ŝ_t, u_t)，第 2 步起喂模型自己的预测。

    与一步预测的本质区别：一步预测每步都喂*真实*状态，误差不传递；
    滚动预测把模型当作环境使用（模型强化学习/MPC 的用法），自身误差会
    作为下一步输入被再次放大或缩小——误差随步数累积的曲线就是模型的
    "有效预测视野"。

    初始状态与动作序列用独立种子（seed+7777）采样，与训练/测试数据无交集；
    真实轨迹由 car_env.step 同步仿真产生，作为对照。
    """
    rng = np.random.default_rng(seed + 7777)
    h, n_traj = cfg["horizon"], cfg["n_rollout"]
    x0 = rng.uniform(*car_env.X_RANGE, n_traj)
    v0 = rng.uniform(*car_env.V_RANGE, n_traj)
    us = rng.uniform(*car_env.U_RANGE, (n_traj, h))

    # 真实轨迹 (n, H+1, 2)，第 0 列为给定初始状态
    true_traj = np.stack([car_env.rollout_true(x0[i], v0[i], us[i]) for i in range(n_traj)])

    model.eval()
    with torch.no_grad():
        s_hat = torch.as_tensor(true_traj[:, 0], dtype=torch.float32)  # ŝ_0 = s_0
        pred_traj = [s_hat.numpy()]
        for t in range(h):
            u = torch.as_tensor(us[:, t], dtype=torch.float32).unsqueeze(-1)
            z = torch.cat([s_hat, u], dim=-1)
            s_hat = predict_with(model, z, mode)
            pred_traj.append(s_hat.numpy())
    pred_traj = np.stack(pred_traj, axis=1)  # 沿时间轴堆 → (n, H+1, 2)

    err = pred_traj - true_traj      # 预测误差定义：ŝ_t − s_t
    rmse_t = np.sqrt((err ** 2).mean(axis=0))  # 逐步 RMSE，第 0 步恒为 0
    return {
        "horizon": h,
        "rmse_x_per_step": rmse_t[:, 0].tolist(),
        "rmse_v_per_step": rmse_t[:, 1].tolist(),
        "final_rmse_x": float(rmse_t[-1, 0]),
        "final_rmse_v": float(rmse_t[-1, 1]),
        # 保存少量示例轨迹供绘图（全部轨迹写进 JSON 会过大且图上不可读）
        "example_true": true_traj[:8].tolist(),
        "example_pred": pred_traj[:8].tolist(),
    }


# ----------------------------------------------------------------------
# 命令行入口（单组调试）
# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="训练单个状态转移模型（调试用）")
    p.add_argument("--mode", choices=["direct", "delta"], default="delta")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-data", type=int, default=DEFAULTS["n_data"])
    p.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--no-normalize", action="store_true", help="关闭标准化（消融）")
    p.add_argument("--out", type=str, default=None, help="结果 JSON 输出路径")
    args = p.parse_args()

    res = train_one(args.mode, args.seed, n_data=args.n_data, hidden=args.hidden,
                    epochs=args.epochs, normalize=not args.no_normalize)
    res.pop("final_state")  # 调试输出不携带权重
    print(json.dumps({k: v for k, v in res.items() if k != "history"},
                     ensure_ascii=False, indent=2)[:2000])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
