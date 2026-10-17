"""批量实验：基线、稳定机制消融、折扣因子扫描、ε 衰减扫描。

每组配置在多个随机种子下重复训练，最终用"均值 ± 标准差"报告，
避免用单次侥幸的训练曲线下结论。所有结果写到 outputs/runs/*.json，
已存在的同名结果默认跳过，便于中断后续跑。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from dqn import Config
from train import OUTPUTS, save, train

# 基线/消融对稳定性最重要，用 5 个种子；参数扫描组合多，用 3 个种子。
SEEDS_MAIN = [0, 1, 2, 3, 4]
SEEDS_SWEEP = [0, 1, 2]

# 所有组共用的基础配置；具体组只改需要考察的那一个字段。
BASE = Config(episodes=800, name="baseline")


def build_grid() -> list[Config]:
    """构造完整的实验矩阵。

    组别设计：
      baseline   —— 完整 DQN（经验回放 + 目标网络 + ε-greedy）
      no_target  —— 去掉目标网络，TD 目标改用在线网络计算
      recent     —— 保留 64 条的批量与每步一次更新，但取最近连续样本，
                    只去掉随机打乱（用于单独考察样本相关性）
      no_replay  —— replay_mode="online"，每步只用最新一条转移更新
      gamma_x    —— 折扣因子取 0.90 / 0.95 / 1.00
      epsdecay_x —— ε 衰减系数取 0.980 / 0.999
    """
    cfgs: list[Config] = []

    # ---------- 基线 + 消融：每种 5 个种子 ----------
    for s in SEEDS_MAIN:
        cfgs.append(replace(BASE, name="baseline", seed=s))
        cfgs.append(replace(BASE, name="no_target", seed=s, use_target_network=False))
        cfgs.append(replace(BASE, name="recent", seed=s, replay_mode="recent"))
        cfgs.append(replace(BASE, name="no_replay", seed=s, replay_mode="online"))

    # ---------- 折扣因子扫描：3 个种子 ----------
    # 0.99 就是基线，不必重跑；只补 0.90 / 0.95 / 1.00。
    for g in (0.90, 0.95, 1.00):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"gamma_{g:.2f}", seed=s, gamma=g))

    # ---------- ε 衰减系数扫描：3 个种子 ----------
    for d in (0.980, 0.999):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"epsdecay_{d:.3f}", seed=s, eps_decay=d))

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

    print(f"\n{'config':22s} {'greedy mean':>12s} {'solve rate':>11s}")
    for name, rows in summary.items():
        m = sum(r["greedy_mean"] for r in rows) / len(rows)
        s = sum(r["solve_rate"] for r in rows) / len(rows)
        print(f"{name:22s} {m:12.1f} {s:10.0%}")


if __name__ == "__main__":
    main()
