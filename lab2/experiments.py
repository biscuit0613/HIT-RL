"""实验矩阵：基线、稳定机制消融、折扣因子扫描、ε 衰减扫描，每组多随机种子重复。"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from dqn import Config
from train import OUTPUTS, save, train

SEEDS_MAIN = [0, 1, 2, 3, 4]
SEEDS_SWEEP = [0, 1, 2]

BASE = Config(episodes=800, name="baseline")


def build_grid() -> list[Config]:
    cfgs: list[Config] = []

    for s in SEEDS_MAIN:
        cfgs.append(replace(BASE, name="baseline", seed=s))
        cfgs.append(replace(BASE, name="no_target", seed=s, use_target_network=False))
        cfgs.append(replace(BASE, name="no_replay", seed=s, use_replay=False))

    for g in (0.90, 0.95, 1.00):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"gamma_{g:.2f}", seed=s, gamma=g))

    for d in (0.980, 0.999):
        for s in SEEDS_SWEEP:
            cfgs.append(replace(BASE, name=f"epsdecay_{d:.3f}", seed=s, eps_decay=d))

    return cfgs


def run_one(cfg: Config) -> tuple[str, int, float, float]:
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
    print(f"running {len(grid)} configurations on {min(16, len(grid))} workers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(run_one, grid))
    print(f"\nall done in {time.time() - t0:.0f}s")

    summary: dict[str, list] = {}
    for name, seed, mean, solve in results:
        summary.setdefault(name, []).append({"seed": seed, "greedy_mean": mean, "solve_rate": solve})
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
