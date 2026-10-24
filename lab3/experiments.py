"""批量实验：基线、稳定机制消融、超参数扫描。

每组配置在多个随机种子下重复训练，最终用"均值 ± 标准差"报告，
避免用单次侥幸的训练曲线下结论。所有结果写到 outputs/runs/*.json，
已存在的同名结果默认跳过，便于中断后续跑。

实验设计的考察点（对应报告"实验结果和分析"）：
  消融 —— PPO 的三大稳定机制是否必要：
    no_clip    去掉截断，直接优化无界概率比目标（预期：策略漂移失控）
    no_entropy 去掉熵奖励（预期：过早确定化、局部收敛）
    no_gae     λ=0，优势退化为单步 TD（预期：高回报段优势被 Critic 吞掉，变慢）
  扫描 —— PPO 特有超参数与学习率的影响：
    clip_0.10 / clip_0.30   截断范围 ε 的松紧
    lambda_0.80 / lambda_1.00  GAE 的 λ（λ=1 即纯蒙特卡洛）
    lr_1e-4 / lr_1e-3        学习率（策略梯度对 lr 敏感的教科书验证）
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import torch

from ppo import Config
from train import OUTPUTS, save, train

# 基线/消融对结论最重要，用 5 个种子；参数扫描组合多，用 3 个种子。
SEEDS_MAIN = [0, 1, 2, 3, 4]
SEEDS_SWEEP = [0, 1, 2]

# 所有组共用的基础配置；具体组只改需要考察的那一个字段。
BASE = Config(updates=250, name="baseline")


def build_grid() -> list[Config]:
    """构造完整的实验矩阵。"""
    cfgs: list[Config] = []

    # ---------- 基线 + 消融：每种 5 个种子 ----------
    for s in SEEDS_MAIN:
        cfgs.append(replace(BASE, name="baseline", seed=s))
        cfgs.append(replace(BASE, name="no_clip", seed=s, use_clip=False))
        cfgs.append(replace(BASE, name="no_entropy", seed=s, use_entropy=False))
        cfgs.append(replace(BASE, name="no_gae", seed=s, gae_lambda=0.0))

    # ---------- 截断范围 ε 扫描：3 个种子（0.2 即基线） ----------
    for e in (0.10, 0.30):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"clip_{e:.2f}", seed=s, clip_eps=e))

    # ---------- GAE λ 扫描：3 个种子（0.95 即基线，0 已在消融中） ----------
    for lm in (0.80, 1.00):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"lambda_{lm:.2f}", seed=s,
                                gae_lambda=lm))

    # ---------- 学习率扫描：3 个种子（3e-4 即基线） ----------
    for lr in (1e-4, 1e-3):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"lr_{lr:.0e}", seed=s, lr=lr))

    return cfgs


def run_one(cfg: Config) -> tuple[str, int, float, float]:
    """训练一组配置并返回 (组名, 种子, 贪婪评估均值, 求解率)。

    已存在输出文件时直接复用，避免重复计算；这也是中断后能续跑的原因。
    """
    # 每个工作进程单线程，进程级并行即可吃满多核，避免线程超订。
    torch.set_num_threads(1)
    path = OUTPUTS / "runs" / f"{cfg.name}_seed{cfg.seed}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        g = data["greedy_eval"]
        return cfg.name, cfg.seed, g["mean"], g["solve_rate"]

    t0 = time.time()
    result = train(cfg)
    save(result, path)
    g = result["greedy_eval"]
    print(
        f"[{cfg.name} seed{cfg.seed}] greedy {g['mean']:6.1f} "
        f"solve {g['solve_rate']:5.0%}  ({time.time() - t0:.0f}s)",
        flush=True,
    )
    return cfg.name, cfg.seed, g["mean"], g["solve_rate"]


def main() -> None:
    grid = build_grid()
    # 最多 16 个进程并行；机器核数更少时按任务数缩减。
    n_workers = min(16, len(grid))
    print(f"running {len(grid)} configurations on {n_workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(run_one, grid))
    print(f"\nall done in {time.time() - t0:.0f}s")

    # 汇总成 summary.json，供统计表和柱状图直接读取。
    summary: dict[str, list] = {}
    for name, seed, mean, solve in results:
        summary.setdefault(name, []).append(
            {"seed": seed, "greedy_mean": mean, "solve_rate": solve}
        )
    out = OUTPUTS / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'config':16s} {'greedy mean':>12s} {'solve rate':>11s}")
    for name, rows in summary.items():
        m = sum(r["greedy_mean"] for r in rows) / len(rows)
        s = sum(r["solve_rate"] for r in rows) / len(rows)
        print(f"{name:16s} {m:12.1f} {s:10.0%}")


if __name__ == "__main__":
    main()
