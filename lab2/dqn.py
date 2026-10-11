"""DQN 核心组件：Q 网络、经验回放、智能体。

超参数默认值对齐老师给出的 MATLAB 参考实现（DQN_Cliffwalk_adam.m），
网络结构由 Cliff Walking 的 2->64->64->4 平移到 CartPole 的 4->64->64->2。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn as nn


@dataclass
class Config:
    # 训练规模
    episodes: int = 800
    max_steps: int = 500

    # 学习
    gamma: float = 0.99
    lr: float = 1e-3
    loss_type: str = "huber"  # huber | mse
    grad_clip: float = 10.0

    # 经验回放
    buffer_capacity: int = 10_000
    warmup: int = 500
    batch_size: int = 64

    # 目标网络
    target_update_freq: int = 200

    # ε-greedy
    eps_start: float = 1.0
    eps_min: float = 0.05
    eps_decay: float = 0.995

    # 网络
    hidden: tuple[int, int] = (64, 64)

    # 消融开关
    use_target_network: bool = True
    # uniform = 完整经验回放；recent = 同批大小但取连续样本（只去掉"去相关"）；
    # online  = 纯在线更新，每步只用当前这一条转移（教科书意义上的"没有经验回放"）
    replay_mode: str = "uniform"

    # 训练期周期性贪婪评估
    eval_every: int = 25
    eval_episodes: int = 20

    # 标识
    name: str = "baseline"
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class QNetwork(nn.Module):
    """状态 -> 每个动作的 Q 值。输出层不加激活，Q 值可正可负。"""

    def __init__(self, n_obs: int, n_actions: int, hidden: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """定容循环缓冲区，存 (s, a, r, s', terminated)。"""

    def __init__(self, capacity: int, n_obs: int, rng: np.random.Generator) -> None:
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(self, obs, action, reward, next_obs, done) -> None:
        i = self._pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _gather(self, idx: np.ndarray):
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )

    def sample(self, batch_size: int):
        """随机均匀采样，打破样本间的时序相关性。"""
        idx = self.rng.integers(0, self._size, size=batch_size)
        return self._gather(idx)

    def recent(self, batch_size: int):
        """取最近 batch_size 条连续样本（用于"去掉经验回放"的消融）。

        与 sample() 保持相同的批大小和梯度步数，唯一的差别是样本高度相关，
        这样消融分离出来的就只有"相关性"这一个因素。
        """
        n = min(batch_size, self._size)
        idx = (self._pos - 1 - np.arange(n)) % self._size
        return self._gather(idx)


class DQNAgent:
    def __init__(self, n_obs: int, n_actions: int, cfg: Config) -> None:
        self.cfg = cfg
        self.n_actions = n_actions
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.online = QNetwork(n_obs, n_actions, cfg.hidden)
        self.target = QNetwork(n_obs, n_actions, cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.loss_fn = nn.MSELoss()
        self.buffer = ReplayBuffer(cfg.buffer_capacity, n_obs, self.rng)

        self.epsilon = cfg.eps_start
        self.learn_steps = 0

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q = self.online(torch.from_numpy(np.asarray(obs, dtype=np.float32)))
        return int(torch.argmax(q).item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.cfg.eps_min, self.epsilon * self.cfg.eps_decay)

    def learn(self) -> float | None:
        """一次梯度更新，返回本次 loss；样本不足则返回 None。"""
        cfg = self.cfg
        if len(self.buffer) < cfg.warmup:
            return None

        if cfg.use_replay:
            obs, actions, rewards, next_obs, dones = self.buffer.sample(cfg.batch_size)
        else:
            obs, actions, rewards, next_obs, dones = self.buffer.recent(cfg.batch_size)

        q = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            bootstrap_net = self.target if cfg.use_target_network else self.online
            next_q = bootstrap_net(next_obs).max(dim=1).values
            td_target = rewards + cfg.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(q, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_steps += 1
        if cfg.use_target_network and self.learn_steps % cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return float(loss.item())
