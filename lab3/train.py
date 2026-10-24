"""CartPole-v1 上的 PPO 训练循环与贪婪策略评估。

一轮更新的完整结构（对应报告"实验流程设计"）：
    用当前策略连续采集 episodes_per_update 条完整回合（记录每步的
    状态、动作、log π_old、V(s)、奖励、是否终止）
    → 按回合计算 GAE 优势与回报目标
    → 重复 epochs 个 epoch、每 epoch 切 minibatch 做截断策略优化
    → 清空缓冲区，进入下一轮。

与 DQN（lab2）训练循环的两点本质差异：
    1. 没有回放池，也没有 ε-greedy——数据"新鲜"用一轮就丢，探索完全
       来自策略分布的随机采样与熵奖励；
    2. CartPole 的 500 步截断在 GAE 里同样不能当终止：截断处的后继状态
       仍有价值，必须自举 V(s')，只有杆倒/出界（terminated）才置零。

日志设计直接对齐实验报告的图表要求：
    Episode Return 曲线          —— returns（逐回合）
    Actor 给定状态策略概率曲线    —— probe_probs（探针状态上 π(右推|s) 逐轮变化）
    Critic 损失曲线              —— critic_losses（逐轮）
    Critic 预测未来回报情况      —— ep_v_pred vs ep_disc_return（回合起点预测 vs 实际折扣回报）
    Exploration 曲线             —— entropies（策略熵逐轮变化）
    PPO 专项：策略比例及截断情况 —— ratio_means / ratio_maxs / clip_fracs / kls
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ppo import Config, PPOAgent, RolloutBuffer

# 所有实验产物统一放在 lab3/outputs 下：
#   outputs/runs/*.json   每组配置、每个种子的完整训练记录
#   outputs/figures/*.png 报告用图
OUTPUTS = Path(__file__).parent / "outputs"

# 探针状态：固定两个"杆略向右 / 略向左倾斜、小车静止于原点"的状态，
# 每轮更新后查询 Actor 的输出概率。理想策略应给"逆倾斜方向"更高概率
# （θ>0 时向右推把杆顶回竖直——CartPole 的力学是推右使杆相对左倒，
# 具体方向由训练自己学出来），曲线能直观展示策略从"五五开"到
# "旗帜鲜明"的收敛过程。
PROBES = {
    "theta+0.1": np.array([0.0, 0.0, 0.1, 0.0], dtype=np.float32),
    "theta-0.1": np.array([0.0, 0.0, -0.1, 0.0], dtype=np.float32),
}


def train(cfg: Config, progress: bool = False) -> dict:
    """按给定配置训练一个 PPO，并返回可序列化的完整记录。

    返回的 dict 包含（逐回合同一条时间轴 / 逐更新轮另一条时间轴）：
      逐回合:  returns, lengths, ep_v_pred, ep_disc_return
      逐更新轮: actor_losses, critic_losses, entropies,
                ratio_means, ratio_maxs, clip_fracs, kls,
                probe_probs, probe_values
      其他:    config, val_history, greedy_eval, final_eval,
               state_dict, train_seconds
    """
    env = gym.make("CartPole-v1")
    agent = PPOAgent(env.observation_space.shape[0], int(env.action_space.n), cfg)
    buffer = RolloutBuffer(cfg, agent.rng)
    gamma = cfg.gamma

    # ---------- 逐回合记录 ----------
    returns: list[float] = []        # 每条回合的未折扣累计回报
    lengths: list[int] = []          # 每条回合的步数
    ep_v_pred: list[float] = []      # 采集时 Critic 对回合起始状态的 V(s0) 估计
    ep_disc_return: list[float] = [] # 该回合实际的折扣回报 Σ γ^t r_t
    # ---------- 逐更新轮记录 ----------
    upd_log_keys = ("actor_loss", "critic_loss", "entropy", "ratio_mean",
                    "ratio_max", "clip_frac", "approx_kl")
    upd_logs = {k: [] for k in upd_log_keys}
    probe_probs = {name: [] for name in PROBES}
    probe_values = []

    t0 = time.time()
    # 验证集用于"最优模型选择"：每 eval_every 轮评估一次，保留验证回报最高
    # 的参数。验证种子固定且与最终测试种子完全不重叠。
    best_val, best_upd, best_state = -1.0, None, None
    val_seed_base = 900_000 + cfg.seed * 1_000
    val_history = []

    for upd in range(cfg.updates):
        # ================= 阶段 1：轨迹采集（纯 on-policy） =================
        last_value = 0.0
        for _ in range(cfg.episodes_per_update):
            ep_index = len(returns)
            obs, _ = env.reset(seed=cfg.seed * 10_000 + ep_index)
            buffer.begin_episode()
            # 采集前先把"起点的 V 预测"记下，与回合结束后的实际折扣回报配对，
            # 得到 Critic 预测质量曲线（预测 vs 实际）。
            ep_v_pred.append(agent.value_of(obs))
            ep_return, disc, steps = 0.0, 0.0, 0

            while steps < cfg.max_steps:
                # 按 π(·|s) 随机采样动作；同时存下 log π_old 与 V(s)。
                action, logp, value = agent.select_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                # 注意传 terminated 而不是 terminated or truncated（见文件头）。
                buffer.add(obs, action, reward, logp, value, terminated)

                ep_return += float(reward)
                disc += (gamma ** steps) * float(reward)
                steps += 1
                obs = next_obs
                if terminated or truncated:
                    break

            # 回合以"截断"结束时，后继状态仍有价值：把它的 V 作为自举值。
            last_value = 0.0 if terminated else agent.value_of(obs)
            returns.append(ep_return)
            lengths.append(steps)
            ep_disc_return.append(disc)

        # ================= 阶段 2：GAE + 截断策略优化 =================
        stats = agent.update(buffer, last_value)
        buffer.clear()
        for k in upd_log_keys:
            upd_logs[k].append(stats[k])

        # ---------- 探针：Actor 概率与 Critic 预测的逐轮快照 ----------
        for name, s in PROBES.items():
            probe_probs[name].append(float(agent.policy_prob(s)[1]))  # P(右推)
        probe_values.append(agent.value_of(PROBES["theta+0.1"]))

        # ---------- 验证集评估与最优模型保存 ----------
        if cfg.use_best_checkpoint and (upd + 1) % cfg.eval_every == 0:
            val = evaluate(agent, episodes=cfg.val_episodes,
                           seed_base=val_seed_base)
            val_history.append({"update": upd + 1, "mean": val["mean"],
                                "solve_rate": val["solve_rate"]})
            # 并列时取更新的检查点（>= 而非 >）：贪婪评估很早就可能摸到 500 分，
            # 若保留"最先达到"的检查点，存下来的会是训练早期的网络，
            # 与训练末期的策略概率/价值预测都对不上。
            if val["mean"] >= best_val:
                best_val = val["mean"]
                best_upd = upd + 1
                # 深拷贝参数，避免后续训练把已保存的最优网络改掉。
                best_state = {
                    "actor": {k: v.detach().clone()
                              for k, v in agent.ac.actor.state_dict().items()},
                    "critic": {k: v.detach().clone()
                               for k, v in agent.ac.critic.state_dict().items()},
                }

        if progress and (upd + 1) % 25 == 0:
            recent = np.mean(returns[-50:])
            print(
                f"  upd {upd + 1:4d}  return(50ep avg) {recent:6.1f}  "
                f"entropy {stats['entropy']:.3f}  clip {stats['clip_frac']:.1%}",
                flush=True,
            )

    train_seconds = time.time() - t0
    env.close()

    test_seed_base = cfg.seed * 977 + 500_000
    # 先评估"训练结束时的最终网络"，用于对比最优检查点前后的差异。
    final_eval = evaluate(agent, episodes=100, seed_base=test_seed_base)

    # 用验证集上最好的参数替换最终参数（PPO 一般稳定，此机制主要防偶发发散）。
    if best_state is not None:
        agent.load_state_dict(best_state)

    # 关闭随机性，用纯贪婪（argmax）策略在独立测试种子上评估 100 回合。
    greedy = evaluate(agent, episodes=100, seed_base=test_seed_base)

    return {
        "config": cfg.to_dict(),
        "returns": returns,
        "lengths": lengths,
        "ep_v_pred": ep_v_pred,
        "ep_disc_return": ep_disc_return,
        "actor_losses": upd_logs["actor_loss"],
        "critic_losses": upd_logs["critic_loss"],
        "entropies": upd_logs["entropy"],
        "ratio_means": upd_logs["ratio_mean"],
        "ratio_maxs": upd_logs["ratio_max"],
        "clip_fracs": upd_logs["clip_frac"],
        "kls": upd_logs["approx_kl"],
        "probe_probs": probe_probs,
        "probe_values": probe_values,
        "val_history": val_history,
        "greedy_eval": greedy,
        "final_eval": final_eval,
        "best_val_mean": float(best_val) if best_upd else None,
        "best_update": best_upd,
        "state_dict": agent.state_dict(),
        "train_seconds": train_seconds,
    }


def evaluate(agent: PPOAgent, episodes: int = 100, seed_base: int = 0) -> dict:
    """用纯贪婪策略（argmax π）评估训练好的网络。

    单独新建一个环境，从 seed_base 开始取固定种子序列，保证同一配置的
    评估可复现、不同配置之间的评估条件一致。
    注意评估指标与训练回报不可直接比较：训练时动作按 π 随机采样，
    策略学好后熵仍 >0，采样回报会略低于贪婪回报。
    """
    env = gym.make("CartPole-v1")
    rets = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed_base + i)
        total = 0.0
        while True:
            action, _, _ = agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        rets.append(total)
    env.close()

    rets_arr = np.array(rets)
    return {
        "returns": rets,
        "mean": float(rets_arr.mean()),                 # 平均回报
        "std": float(rets_arr.std()),                   # 回报标准差
        "solve_rate": float((rets_arr >= 475).mean()),  # "解决"回合占比
        "max_rate": float((rets_arr >= 500).mean()),    # 跑满 500 步的回合占比
    }


def save(result: dict, path: Path) -> None:
    """把训练结果写成 JSON；父目录不存在时自动创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")


def main() -> None:
    """单组实验的命令行入口，便于调试；批量实验走 experiments.py。"""
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=Config.updates)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, default="baseline")
    args = p.parse_args()

    # 单线程：CartPole 的网络很小，多线程反而有调度开销；
    # 批量实验时并行粒度是"进程"，每个进程限制为单线程可避免线程超订。
    torch.set_num_threads(1)
    cfg = Config(updates=args.updates, seed=args.seed, name=args.name)
    result = train(cfg, progress=True)
    save(result, OUTPUTS / "runs" / f"{cfg.name}_seed{cfg.seed}.json")
    g = result["greedy_eval"]
    print(
        f"greedy eval: mean {g['mean']:.1f} ± {g['std']:.1f}, "
        f"solve rate {g['solve_rate']:.0%}"
    )


if __name__ == "__main__":
    main()
