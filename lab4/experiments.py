"""lab4 实验矩阵：批量训练所有配置（报告第四节实验设计的完整落地）。

实验矩阵（共 30 组训练，两组对比共用同一批随机种子）：

  A. 基线对比（核心实验一~四）
     direct / delta × 5 种子，n_data=40000、hidden=128、epochs=200
     → 一步预测 RMSE、多步滚动误差累积、学习曲线。

  B. 数据量扫描（样本效率）
     direct / delta × n_data ∈ {2000, 10000, 40000} × 3 种子
     （40000 复用基线种子 0/1/2 的结果）
     → 回答"增量模型的优势会不会随数据变多而消失"。

  C. 消融：关闭标准化
     direct / delta × normalize=False × 3 种子
     → 展示多尺度输入不做归一化时两种模型各自的退化程度。

每个配置的结果写成 outputs/runs/<名字>.json，已存在的自动跳过（支持
中断续跑）。多进程并行：torch 每进程限 2 线程，避免线程超订。

运行：uv run python experiments.py
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RUNS_DIR = Path(__file__).parent / "outputs" / "runs"

# 基线用 5 个种子，扫描/消融用 3 个种子（结论方向一致时不必多花钱）
BASE_SEEDS = (0, 1, 2, 3, 4)
SWEEP_SEEDS = (0, 1, 2)


def build_matrix() -> list[tuple[str, dict]]:
    """返回 (配置名, 训练参数) 列表；配置名即输出文件名，需全局唯一。"""
    jobs: list[tuple[str, dict]] = []

    # A. 基线：两种结构 × 5 种子
    for mode in ("direct", "delta"):
        for seed in BASE_SEEDS:
            jobs.append((f"baseline_{mode}_s{seed}", dict(mode=mode, seed=seed)))

    # B. 数据量扫描（40000 已由基线覆盖，只补小/中两档）
    for mode in ("direct", "delta"):
        for n in (2_000, 10_000):
            for seed in SWEEP_SEEDS:
                jobs.append((f"data{n}_{mode}_s{seed}",
                             dict(mode=mode, seed=seed, n_data=n)))

    # C. 消融：关闭标准化
    for mode in ("direct", "delta"):
        for seed in SWEEP_SEEDS:
            jobs.append((f"nonorm_{mode}_s{seed}",
                         dict(mode=mode, seed=seed, normalize=False)))
    return jobs


def run_job(name: str, kwargs: dict) -> str:
    """工作进程入口：训练一组并落盘。torch 线程数必须在导入后立刻限制。"""
    import torch
    torch.set_num_threads(2)
    from train import train_one

    out = RUNS_DIR / f"{name}.json"
    if out.exists():  # 断点续跑：完成过就直接跳过
        return f"[skip] {name}"
    res = train_one(**kwargs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False))
    return (f"[done] {name}  参数 {res['params']}  用时 {res['train_seconds']:.1f}s  "
            f"一步RMSE x={res['one_step']['rmse_x']:.4f} v={res['one_step']['rmse_v']:.4f}  "
            f"H步RMSE x={res['rollout']['final_rmse_x']:.3f} v={res['rollout']['final_rmse_v']:.3f}")


def _worker(job):
    """ProcessPoolExecutor 只接受可 pickled 的顶层函数，这里拆包后转发。"""
    return run_job(*job)


def main():
    jobs = build_matrix()
    print(f"实验矩阵共 {len(jobs)} 组训练")
    with ProcessPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as ex:
        for line in ex.map(_worker, jobs):
            print(line, flush=True)
    print("全部完成，结果位于", RUNS_DIR)


if __name__ == "__main__":
    main()
