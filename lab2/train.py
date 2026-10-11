"""CartPole-v1 上的 DQN 训练循环与贪婪策略评估。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dqn import Config, DQNAgent

OUTPUTS = Path(__file__).parent / "outputs"


def train(cfg: Config, progress: bool = False) -> dict:
    env = gym.make("CartPole-v1")
    agent = DQNAgent(
        env.observation_space.shape[0], int(env.action_space.n), cfg
    )

    returns, lengths, losses, epsilons = [], [], [], []

    for ep in range(cfg.episodes):
        obs, _ = env.reset(seed=cfg.seed * 10_000 + ep)
        ep_return, ep_losses, ep_len = 0.0, [], 0

        for _ in range(cfg.max_steps):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)

            # 只有 terminated 才是真正的终止状态；truncated 是 500 步时限，
            # 此时后继状态仍有价值，必须继续自举，否则会系统性低估 Q。
            agent.buffer.push(obs, action, reward, next_obs, terminated)

            loss = agent.learn()
            if loss is not None:
                ep_losses.append(loss)

            ep_return += float(reward)
            ep_len += 1
            obs = next_obs
            if terminated or truncated:
                break

        agent.decay_epsilon()
        returns.append(ep_return)
        lengths.append(ep_len)
        losses.append(float(np.mean(ep_losses)) if ep_losses else float("nan"))
        epsilons.append(agent.epsilon)

        if progress and (ep + 1) % 100 == 0:
            recent = np.mean(returns[-100:])
            print(f"  ep {ep + 1:4d}  return(100ep avg) {recent:6.1f}  eps {agent.epsilon:.3f}")

    env.close()

    greedy = evaluate(agent, episodes=100, seed_base=cfg.seed * 977 + 500_000)

    return {
        "config": cfg.to_dict(),
        "returns": returns,
        "lengths": lengths,
        "losses": losses,
        "epsilons": epsilons,
        "greedy_eval": greedy,
        "state_dict": {k: v.tolist() for k, v in agent.online.state_dict().items()},
    }


def evaluate(agent: DQNAgent, episodes: int = 100, seed_base: int = 0) -> dict:
    """训练结束后用纯贪婪策略评估（ε=0）。"""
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
        "mean": float(rets_arr.mean()),
        "std": float(rets_arr.std()),
        "solve_rate": float((rets_arr >= 475).mean()),
        "max_rate": float((rets_arr >= 500).mean()),
    }


def save(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=Config.episodes)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, default="baseline")
    args = p.parse_args()

    torch.set_num_threads(1)
    cfg = Config(episodes=args.episodes, seed=args.seed, name=args.name)
    result = train(cfg, progress=True)
    save(result, OUTPUTS / "runs" / f"{cfg.name}_seed{cfg.seed}.json")
    g = result["greedy_eval"]
    print(f"greedy eval: mean {g['mean']:.1f} ± {g['std']:.1f}, solve rate {g['solve_rate']:.0%}")


if __name__ == "__main__":
    main()
