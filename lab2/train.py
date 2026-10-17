"""CartPole-v1 上的 DQN 训练循环与贪婪策略评估。

训练循环的结构（每一步）：
    选动作 → 与环境交互 → 把转移存入回放池 → 从池中采样做一次梯度更新
    → 到达终止/截断条件则结束本回合 → 回合末衰减 ε。

关键细节：CartPole 的 500 步上限返回的是 truncated 而不是 terminated。
截断时的后继状态仍有价值，所以回放池里只记录 terminated，避免 TD 目标
把"时间到了"误当成"状态真的结束"，从而系统性低估 Q 值。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dqn import Config, DQNAgent

# 所有实验产物统一放在 lab2/outputs 下：
#   outputs/runs/*.json   每组配置、每个种子的完整训练记录
#   outputs/figures/*.png 报告用图
OUTPUTS = Path(__file__).parent / "outputs"


def train(cfg: Config, progress: bool = False) -> dict:
    """按给定配置训练一个 DQN，并返回可序列化的完整记录。

    返回的 dict 包含：
      config       —— 本次训练的全部超参数（便于事后核对）
      returns      —— 每个回合的累计回报
      lengths      —— 每个回合的存活步数
      losses       —— 每个回合的平均 TD 损失（该回合内所有梯度步的平均）
      epsilons     —— 每个回合结束时的 ε
      val_history  —— 每 eval_every 个回合的验证集贪婪评估记录
      greedy_eval  —— 训练结束后纯贪婪策略跑 100 回合的统计结果
      state_dict   —— 在线网络参数（用于复现策略可视化）
      train_seconds—— 训练耗时（秒）
    """
    env = gym.make("CartPole-v1")
    agent = DQNAgent(env.observation_space.shape[0] , int(env.action_space.n), cfg)

    # 逐回合记录，长度均为 cfg.episodes。
    returns, lengths, losses, epsilons = [], [], [], []
    t0 = time.time()

    # 验证集用于"早停 + 最优模型选择"：每 25 个回合评估一次，
    # 只保留验证回报最高的网络。验证种子固定且与最终测试种子不重叠。
    best_val, best_ep, best_state = -1.0, None, None
    val_seed_base = 900_000 + cfg.seed * 1_000
    val_history = []

    # 训练循环，这里一共涉及三种时间步：
    #  1. 环境步steps：每个回合最多 cfg.max_steps，每次 env.step()，推进一步物理仿真，t+=0.02s
    #  2. 回合步episode：摆杆倒下（terminated）或到 500 环境步(truncated)，重置环境，ε 衰减一次 
    #  3. 模型梯度更新步learn_steps： 每个环境步都做一次 learn()，但 warm-up 期内 learn() 返回 None。

    for ep in range(cfg.episodes):
        # 每个回合用"由主种子派生"的独立种子重置，保证不同配置在相同回合
        # 面对相同的初始状态序列，减少配置间比较时的随机波动。
        obs, _ = env.reset(seed=cfg.seed * 10_000 + ep)
        ep_return, ep_losses, ep_len = 0.0, [], 0

        for _ in range(cfg.max_steps):
            # ---------- 1. 选动作并交互 ----------
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)

            # ---------- 2. 存入回放池 ----------
            # 注意这里传的是 terminated，不是 terminated or truncated（见文件头说明）。
            agent.buffer.push(obs, action, reward, next_obs, terminated)

            # ---------- 3. 梯度更新 ----------
            # warm-up 未满时 learn() 返回 None；之后每个环境步更新一次。
            loss = agent.learn()
            if loss is not None:
                ep_losses.append(loss)

            ep_return += float(reward)
            ep_len += 1
            obs = next_obs
            if terminated or truncated:
                break

        # ---------- 4. 回合收尾 ----------
        agent.decay_epsilon()
        returns.append(ep_return)
        lengths.append(ep_len)
        # 每回合记录该回合内的平均 loss；早回合还没开始学习，记为 NaN。
        losses.append(float(np.mean(ep_losses)) if ep_losses else float("nan"))
        epsilons.append(agent.epsilon)

        # ---------- 5. 验证集评估与最优模型保存 ----------
        if (
            cfg.use_best_checkpoint
            and cfg.eval_every > 0
            and (ep + 1) % cfg.eval_every == 0
        ):
            val = evaluate(
                agent, episodes=cfg.val_episodes, seed_base=val_seed_base
            )
            # 记录验证集曲线，事后可以看清训练后期的性能变化与最优检查点位置。
            val_history.append(
                {
                    "episode": ep + 1,
                    "mean": val["mean"],
                    "solve_rate": val["solve_rate"],
                }
            )
            if val["mean"] > best_val:
                best_val = val["mean"]
                best_ep = ep + 1
                # 深拷贝参数，避免后续训练把已保存的最优网络改掉。
                best_state = {
                    k: v.detach().clone() for k, v in agent.online.state_dict().items()
                }

        if progress and (ep + 1) % 100 == 0:
            recent = np.mean(returns[-100:])
            print(
                f"  ep {ep + 1:4d}  return(100ep avg) {recent:6.1f}  "
                f"eps {agent.epsilon:.3f}",
                flush=True,
            )

    train_seconds = time.time() - t0
    env.close()

    test_seed_base = cfg.seed * 977 + 500_000
    # 先评估"训练结束时的最终网络"，用于对比早停前后的差异（崩溃程度）。
    final_eval = evaluate(agent, episodes=100, seed_base=test_seed_base)

    # 用验证集上最好的参数替换最终参数；训练崩溃的种子可借此恢复。
    if best_state is not None:
        agent.online.load_state_dict(best_state)
        agent.target.load_state_dict(best_state)

    # 关闭探索，用纯贪婪策略在独立测试种子上评估 100 回合。
    greedy = evaluate(agent, episodes=100, seed_base=test_seed_base)

    return {
        "config": cfg.to_dict(),
        "returns": returns,
        "lengths": lengths,
        "losses": losses,
        "epsilons": epsilons,
        "val_history": val_history,
        "greedy_eval": greedy,
        "final_eval": final_eval,
        "best_val_mean": float(best_val) if best_ep else None,
        "best_episode": best_ep,
        "state_dict": {k: v.tolist() for k, v in agent.online.state_dict().items()},
        "train_seconds": train_seconds,
    }


def evaluate(agent: DQNAgent, episodes: int = 100, seed_base: int = 0) -> dict:
    """用纯贪婪策略（ε=0）评估训练好的网络。

    单独新建一个环境，从 seed_base 开始取固定种子序列，保证同一配置的
    评估可复现、不同配置之间的评估条件一致。
    """
    env = gym.make("CartPole-v1")
    rets = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed_base + i)
        total = 0.0
        while True:
            action = agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        rets.append(total)
    env.close()

    rets_arr = np.array(rets)
    return {
        "returns": rets,
        "mean": float(rets_arr.mean()),          # 平均回报
        "std": float(rets_arr.std()),            # 回报标准差
        "solve_rate": float((rets_arr >= 475).mean()),  # "解决"回合占比（CartPole 常用阈值）
        "max_rate": float((rets_arr >= 500).mean()),    # 跑满 500 步的回合占比
    }


def save(result: dict, path: Path) -> None:
    """把训练结果写成 JSON；父目录不存在时自动创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")


def main() -> None:
    """单组实验的命令行入口，便于调试；批量实验走 experiments.py。"""
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=Config.episodes)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, default="baseline")
    args = p.parse_args()

    # 单线程：CartPole 的网络很小，多线程反而有调度开销；
    # 批量实验时并行粒度是"进程"，每个进程限制为单线程可避免线程超订。
    torch.set_num_threads(1)
    cfg = Config(episodes=args.episodes, seed=args.seed, name=args.name)
    result = train(cfg, progress=True)
    save(result, OUTPUTS / "runs" / f"{cfg.name}_seed{cfg.seed}.json")
    g = result["greedy_eval"]
    print(
        f"greedy eval: mean {g['mean']:.1f} ± {g['std']:.1f}, "
        f"solve rate {g['solve_rate']:.0%}"
    )


if __name__ == "__main__":
    main()
