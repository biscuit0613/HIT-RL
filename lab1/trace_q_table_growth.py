"""Q 表从零建立过程回放 —— 任务四的验收讲解材料。

与 q_learning.train() 完全同构地复现 seed=42 的训练（同 ε 衰减、同更新
顺序），逐步记录并打印：

1. 第 0 回合（ε=1.0 纯随机）每一步的 Q 更新明细——展示「全 0 起步、
   第一步只看得见即时奖励（Q = 0.1r）、每步只改刚走过的那一条边」；
2. 若干关键条目随训练回合成长的完整记录——展示正信息从终点、负信息从
   边界/障碍/危险区沿走过的边同时扩散；
3. 与 outputs/q_table.npy 的一致性校验（np.allclose，应逐位一致）。

只打印、不写文件；q_table.npy 缺失时跳过校验（先运行 q_learning.py）。

运行：uv run python trace_q_table_growth.py
"""

# 允许类型标注使用现代写法
from __future__ import annotations

import random  # 与 train() 相同的独立随机源
from pathlib import Path  # 定位 q_table.npy 做校验

import numpy as np  # Q 表用 numpy 数组

from gridworld import ACTION_NAMES, ACTIONS, GridWorld  # 环境、动作与可读名
from q_learning import (  # 复用训练超参与 ε-greedy 动作选择，保证同构
    ALPHA,
    EPSILON_END,
    EPSILON_START,
    GAMMA,
    SEED,
    TRAIN_EPISODES,
    TRAIN_MAX_STEPS,
    epsilon_greedy_action,
)

OUTPUT_DIR = Path("outputs")  # 与 q_learning.py 相同的输出目录


def main() -> None:
    env = GridWorld()  # 默认布局环境
    rng = random.Random(SEED)  # 与 train() 相同：seed=42 独立随机源
    q = np.zeros((env.height, env.width, len(ACTIONS)))  # Q 表：与 train() 一样全 0 起步

    # 要全程跟踪的四个关键条目：终点入门口 / 其左邻格 / 危险区直下口 / 绕行动作
    tracked = {
        (4, 3, 3): "Q((4,3),右)  [紧邻目标的入门口]",
        (3, 3, 1): "Q((3,3),下)  [入门口左边一格]",
        (3, 4, 1): "Q((3,4),下)  [危险区 D 直下目标]",
        (2, 4, 2): "Q((2,4),左)  [绕行危险区的关键动作]",
    }
    # 每个条目的成长史：列表元素为 (回合号, 旧值, 新值)
    track_log: dict[str, list[tuple[int, float, float]]] = {v: [] for v in tracked.values()}

    total_updates = 0  # 全程总更新次数
    goals = 0  # 到达目标的训练回合数
    ep0_rows: list[tuple] = []  # 第 0 回合的逐步骤记录
    ep0_edges: set[tuple[int, int, int]] = set()  # 第 0 回合触达的不同 (s,a) 边
    nz_step1 = nz_ep0 = 0  # 第 1 步后 / 第 0 回合结束时的非零条目数
    top_ep0: list[tuple[float, tuple[int, int, int]]] = []  # 第 0 回合末的最大值条目

    for episode in range(TRAIN_EPISODES):  # 与 train() 相同的双层循环
        # 与 train() 一致的线性 ε 衰减：第 0 回合 ε=1.0，最后一回合 ε=0.05
        epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * episode / max(1, TRAIN_EPISODES - 1)
        s = env.reset()  # 每回合从起点 B 重新出发
        for step in range(1, TRAIN_MAX_STEPS + 1):
            a = epsilon_greedy_action(q, s, epsilon, rng)  # ε-greedy 选动作
            s_next, r, done, info = env.step(a)  # 与环境交互一步
            # 与 train() 逐位一致的 TD 更新（终止状态不 bootstrap）
            bootstrap = 0.0 if done else GAMMA * float(np.max(q[s_next[0], s_next[1]]))
            target = r + bootstrap  # TD 目标
            key = (s[0], s[1], a)  # 本步更新的条目
            old = q[key]  # 更新前的值
            q[key] += ALPHA * (target - old)  # Q ← Q + α(目标 − Q)
            new = q[key]  # 更新后的值
            total_updates += 1

            if episode == 0:  # 第 0 回合逐步留档（验收讲解的主要素材）
                ep0_rows.append((step, s, a, info["event"], r, s_next, done, target, old, new))
                ep0_edges.add(key)
                if step == 1:
                    nz_step1 = int(np.count_nonzero(q))  # 第 1 步后：应为 1/100
            for k, name in tracked.items():  # 记录被跟踪条目的每次更新
                if key == k:
                    track_log[name].append((episode, old, new))
            if done:  # 到达目标，本回合结束
                goals += 1
                break
            s = s_next
        if episode == 0:  # 第 0 回合刚结束时给 Q 表拍快照
            nz_ep0 = int(np.count_nonzero(q))
            top_ep0 = sorted(((q[tuple(ix)], tuple(ix)) for ix in np.argwhere(q != 0)),
                             reverse=True)[:3]

    # ---- 第 0 回合逐步骤表 ----
    print(f"=== 第 0 回合（ε={EPSILON_START:.2f} 纯随机探索，seed={SEED}）===")
    hdr_next = "s'"  # 表头里 s′ 单独拼，避免 f-string 转义引号
    print(f"{'步':>3}  {'状态':<8} {'动作':<6} {'事件':<9} {'r':>5}  {hdr_next:<8} {'done':<5} "
          f"{'TD目标':>8}  {'旧值':>8}  {'新值':>8}")
    for (k, s, a, ev, r, sn, done, tgt, old, new) in ep0_rows:
        print(f"{k:>3}  {str(s):<8} {ACTION_NAMES[a]:<6} {ev:<9} {r:>5.1f}  {str(sn):<8} "
              f"{str(done):<5} {tgt:>8.4f}  {old:>8.4f}  {new:>8.4f}")

    print(f"\n第 1 步之后：非零条目 = {nz_step1}/{q.size}（唯一非零 = Q((0,0),上) = −0.5）")
    print(f"第 0 回合结束（共 {len(ep0_rows)} 步）：非零条目 = {nz_ep0}/{q.size}；"
          f"本回合触达不同 (s,a) 边 = {len(ep0_edges)}")
    for rank, (v, (r_, c_, a_)) in enumerate(top_ep0, 1):
        print(f"  回合末第 {rank} 大 Q 值：{v:.4f} @ Q(({r_},{c_}),{ACTION_NAMES[a_]})")

    traj = [(0, 0)] + [row[5] for row in ep0_rows]  # 起点 + 每步到达的 s′
    print("轨迹：" + " → ".join(f"({r_},{c_})" for r_, c_ in traj))

    # ---- 关键条目的成长史（每个条目最多展示 8 + 3 条，中间省略） ----
    print("\n=== 关键条目的成长史（每次被更新时 old → new）===")
    for name, events in track_log.items():
        print(f"{name}：共被更新 {len(events)} 次")
        shown = events if len(events) <= 14 else events[:8] + [None] + events[-3:]
        for e in shown:
            if e is None:
                print("       ...")
                continue
            ep, old, new = e
            print(f"   ep{ep:>3}: {old:>10.6f} → {new:>10.6f}")

    # ---- 与正式训练结果核对（q_table.npy 由 q_learning.py 生成） ----
    saved_path = OUTPUT_DIR / "q_table.npy"
    if saved_path.exists():
        saved = np.load(saved_path)  # 正式训练保存的 Q 表
        print(f"\n最终 Q 表与 {saved_path} 完全一致：{np.allclose(q, saved)}")
    else:
        print(f"\n未找到 {saved_path}，跳过一致性校验（先运行 q_learning.py）")
    print(f"训练统计：{TRAIN_EPISODES} 回合，总更新 {total_updates} 次，到达目标 {goals} 回合；"
          f"最终非零条目 {np.count_nonzero(q)}/{q.size}")


if __name__ == "__main__":  # 直接运行本文件时执行回放
    main()
