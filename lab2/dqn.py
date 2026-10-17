"""DQN 核心组件：配置、Q 网络、经验回放池与智能体。

本文件只放"与训练流程无关"的零件，训练循环在 train.py：
    Config      —— 全部超参数集中在一个 dataclass 里，方便做消融与参数扫描；
    QNetwork    —— 全连接 MLP，输入 4 维状态，输出 2 个动作的 Q 值；
    ReplayBuffer—— 定容循环缓冲区，支持随机采样和"取最近样本"两种读取方式；
    DQNAgent    —— 把网络、优化器、回放池、ε-greedy 和目标网络同步串起来。

超参数默认值参照老师给出的 MATLAB 参考实现（DQN_Cliffwalk_adam.m），
网络结构由 Cliff Walking 的 2→64→64→4 平移到 CartPole 的 4→64→64→2。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class Config:
    """一次训练所需的全部超参数。

    使用 dataclass 的好处：可以用 dataclasses.replace(cfg, gamma=0.9) 生成
    "只改一个字段"的新配置，参数扫描和消融实验不必复制一长串参数。
    """

    # ---------- 训练规模 ----------
    episodes: int = 800          # 训练回合数
    max_steps: int = 500         # 每回合最大步数，与 CartPole-v1 的截断上限一致

    # ---------- 学习 ----------
    gamma: float = 0.99          # 折扣因子：越接近 1，越重视远期奖励
    lr: float = 1e-3             # Adam 学习率
    loss_type: str = "huber"     # huber | mse；Huber 对离群 TD 误差更不敏感
    grad_clip: float = 1.0       # 梯度范数裁剪阈值，防止个别 batch 把网络拉崩

    # ---------- 经验回放 ----------
    buffer_capacity: int = 50_000  # 回放池最多存多少条转移
    warmup: int = 500              # 池内样本数达到该值后才开始梯度更新
    batch_size: int = 64           # 每次梯度更新采样的转移条数

    # ---------- 目标网络 ----------
    # 每隔多少次"梯度更新"把在线网络的参数整体复制给目标网络。
    target_update_freq: int = 500

    # ---------- ε-greedy 探索 ----------
    eps_start: float = 1.0       # 初始探索率：一开始几乎全随机
    eps_min: float = 0.05        # 探索率下限：后期仍保留少量随机动作
    eps_decay: float = 0.995     # 每个回合结束后 ε ← max(eps_min, ε·decay)

    # ---------- 网络结构 ----------
    hidden: tuple[int, int] = (64, 64)  # 两个隐藏层，每层 64 个神经元

    # ---------- 消融开关 ----------
    use_target_network: bool = True
    # replay_mode 控制"如何从回放池取样本"，用于消融：
    #   uniform —— 随机均匀采样一个 batch（完整 DQN 的做法，打破时序相关性）
    #   recent  —— 取最近 batch_size 条连续样本（批大小、梯度步数都与 uniform
    #              相同，只去掉"随机打乱"这一项，用于单独考察样本相关性的影响）
    #   online  —— 每步只拿最新的一条转移更新（批大小为 1，即教科书意义上的
    #              "没有经验回放"，同时改变了批大小与样本相关性）
    replay_mode: str = "uniform"

    # ---------- 模型选择 ----------
    # DQN 训练后期可能性能崩溃；每 eval_every 个回合用验证集做一次贪婪评估，
    # 保留验证回报最高的网络参数。验证种子与最终测试种子完全不重叠。
    use_best_checkpoint: bool = True
    eval_every: int = 25
    val_episodes: int = 20

    # ---------- 标识 ----------
    name: str = "baseline"       # 实验组名称，用于输出文件名和图例
    seed: int = 0                # 随机种子，用于多种子重复实验

    def to_dict(self) -> dict:
        """转成普通 dict 后可直接写进 JSON，便于随实验结果一起存档。"""
        return asdict(self)


class QNetwork(nn.Module):
    """动作值网络：状态 → 每个动作的 Q 值。

    结构 4 → 64 → 64 → 2：
      * 输入层 4 个节点对应 CartPole 的 (x, ẋ, θ, θ̇)；
      * 两个隐藏层使用 ReLU，提供非线性拟合能力；
      * 输出层 2 个节点分别对应"向左推"和"向右推"的 Q 值。
    输出层刻意不加激活函数：Q 值是折扣累计奖励的估计，可正可负、无上界。
    """

    def __init__(self, n_obs: int, n_actions: int, hidden: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1),   # 4 → 64
            nn.ReLU(),
            nn.Linear(h1, h2),      # 64 → 64
            nn.ReLU(),
            nn.Linear(h2, n_actions),  # 64 → 2，输出每个动作的 Q(s,a)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入形状 (N, 4)，输出形状 (N, 2)，每一行是两个动作的 Q 值。"""
        return self.net(x)


class ReplayBuffer:
    """定容循环缓冲区，存放转移 (s, a, r, s', done)。

    实现要点：
      * 预分配 NumPy 数组而不是 Python list/deque，采样时可以直接用花式索引；
      * 写满后新样本覆盖最旧样本（_pos 对 capacity 取模），内存占用恒定；
      * 存的是 `terminated` 而不是 `terminated or truncated`：500 步截断
        并不代表状态真的终止，其后继状态仍有价值，TD 目标必须继续自举。
    """

    def __init__(self, capacity: int, n_obs: int, rng: np.random.Generator) -> None:
        self.capacity = capacity
        self.rng = rng
        # 各字段分开存，采样时按同一个索引数组一次取出，避免存 tuple 列表。
        self.obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self._pos = 0    # 下一个写入位置
        self._size = 0   # 当前有效样本数（未写满时 < capacity）

    def __len__(self) -> int:
        return self._size

    def push(self, obs, action, reward, next_obs, done) -> None:
        """写入一条转移；缓冲区满后自动覆盖最旧的一条。"""
        i = self._pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _gather(self, idx: np.ndarray):
        """按索引数组取出一个 batch，并转换成 PyTorch 张量。

        NumPy 数组到张量用 torch.from_numpy 共享内存，不复制数据。
        """
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )

    def sample(self, batch_size: int):
        """随机均匀采样一个 batch（完整 DQN 的读取方式）。

        随机采样把连续时间步之间的强相关样本打散，使梯度更接近
        "对经验分布求期望"，这是经验回放稳定训练的关键。
        """
        idx = self.rng.integers(0, self._size, size=batch_size)
        return self._gather(idx)

    def recent(self, batch_size: int):
        """取最近 batch_size 条连续样本（消融用）。

        与 sample() 保持相同的批大小和每步一次更新，唯一差别是样本来自
        相邻时间步、高度相关。这样消融分离出来的就只有"样本相关性"一项。
        """
        n = min(batch_size, self._size)
        # 从最新位置倒着数 n 条；取模处理环形缓冲区回绕。
        idx = (self._pos - 1 - np.arange(n)) % self._size
        return self._gather(idx)

    def latest(self, batch_size: int = 1):
        """只取最新的一条（或几条）转移，用于 "online" 无回放消融。"""
        n = min(batch_size, self._size)
        idx = (self._pos - 1 - np.arange(n)) % self._size
        return self._gather(idx)


class DQNAgent:
    """DQN 智能体：封装在线网络Online Network、目标网络Target Network、优化器、回放池与 ε 调度。
    这里最值得注意的是，Online Network 和 Target Network 是两个结构相同、参数不同的神经网络。
    """

    def __init__(self, n_obs: int, n_actions: int, cfg: Config) -> None:
        self.cfg = cfg
        self.n_actions = n_actions
        # 用独立的 NumPy 随机数生成器控制 ε-greedy 和采样，便于按 seed 复现。
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)

        # 在线网络：每步被梯度更新，用来选动作和计算 Q(s,a)。
        self.online = QNetwork(n_obs, n_actions, cfg.hidden)
        # 目标网络：结构与在线网络完全相同，参数定期复制，只用来算 TD 目标。
        self.target = QNetwork(n_obs, n_actions, cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        # 目标网络不参与训练，设为 eval 模式
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        # 损失函数在 learn() 里按 loss_type 选择；这里先占位。
        self.loss_fn = nn.HuberLoss() if cfg.loss_type == "huber" else nn.MSELoss()
        self.buffer = ReplayBuffer(cfg.buffer_capacity, n_obs, self.rng)

        self.epsilon = cfg.eps_start
        self.learn_steps = 0  # 已执行的梯度更新次数，用于目标网络同步计数

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        """ε-greedy 动作选择。
        这个玩意每个环境步都要调用一次，而每回合衰减一次，越小的 ε 越倾向于利用当前 Q 网络并argmax，越大的 ε 越倾向于随机探索。
        greedy=True 时完全按网络输出取 argmax，用于训练后的策略评估；
        训练时以概率 ε 均匀随机探索，否则利用当前 Q 网络。
        """
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions)) # 随机选，完全不看 Q
        # 网络输入要求 float32；单条观测先转成张量，输出形状为 (1, n_actions)。
        # 否则，以epsilon概率随机探索，以1-epsilon概率选择当前Q网络输出的最大动作。
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32))
            q = self.online(x)
        return int(torch.argmax(q).item())

    def decay_epsilon(self) -> None:
        """每个回合结束后按乘性系数衰减 ε，但不低于 eps_min。"""
        self.epsilon = max(self.cfg.eps_min, self.epsilon * self.cfg.eps_decay)

    def learn(self) -> float | None:
        """执行一次梯度更新，返回本次 loss；缓冲区样本不足时返回 None。

        步骤：
          1. 从回放池取一个 batch（uniform/recent/online 三种模式）；
          2. 用在线网络online 计算 Q(s, a)；
          3. 用目标网络target 计算 TD 目标 y = r + γ·max_a' Q_target(s', a')，
             终止状态不 bootstrap；
          4. 最小化 (Q(s,a) - y)²（或 Huber），反传更新在线网络；
          5. 每 target_update_freq 次更新把在线网络参数复制给目标网络。
        """
        cfg = self.cfg
        if len(self.buffer) < cfg.warmup:
            return None # 缓冲区样本不足，先不更新网络
        # 缓冲区够了，就可以开始梯度更新了。下面的步骤 1~5 对应上面注释。
        # ---------- 1. 取样本 ----------
        if cfg.replay_mode == "uniform":
            obs, actions, rewards, next_obs, dones = self.buffer.sample(cfg.batch_size)
        elif cfg.replay_mode == "recent":
            obs, actions, rewards, next_obs, dones = self.buffer.recent(cfg.batch_size)
        elif cfg.replay_mode == "online":
            obs, actions, rewards, next_obs, dones = self.buffer.latest(1)
        else:
            raise ValueError(f"unknown replay_mode: {cfg.replay_mode}")

        # ---------- 2. 在线网络的 Q(s, a) ----------
        # 输出是 (batch, n_actions)，gather 按动作索引取出对应那一列，
        # 再 squeeze 掉动作维，得到形状 (batch,) 的 Q(s,a)。
        # print(obs.shape) # 这里应该是 (batch, 4)
        q = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        # print(q.shape) # 这里应该是 (batch,2) 经过 gather 后变成 (batch,)
        # 并不需要这 64 个状态下两个动作的全部 Q 值来计算当前损失。我们只关心每条经验中，智能体当时实际执行的那个动作的 Q 值。

        # ---------- 3. TD 目标 ----------
        # 目标网络只前向、不求导；消融“去掉目标网络”时改用在线网络：
        # 此时目标会随参数更新而漂移，训练更容易发散。
        with torch.no_grad():
            bootstrap_net = self.target if cfg.use_target_network else self.online
            next_q = bootstrap_net(next_obs).max(dim=1).values
            # (1 - done)：终止状态的未来价值为 0，不再加 γ·max Q。
            td_target = rewards + cfg.gamma * next_q * (1.0 - dones)

        # ---------- 4. 损失、反传与优化 ----------
        # online network的q和td_target的形状都是(batch,)；loss_fn 会自动把它们广播成(batch,1)。它们之间的差距就是 TD 误差：
        loss = self.loss_fn(q, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪：按所有参数梯度的总范数裁剪，抑制偶发的大 TD 误差。
        nn.utils.clip_grad_norm_(self.online.parameters(), cfg.grad_clip)
        self.optimizer.step()

        # ---------- 5. 目标网络同步 ----------
        self.learn_steps += 1
        if cfg.use_target_network and self.learn_steps % cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

    #   - 每一步都同步：目标网络永远等于在线网络，等于没有目标网络；                                
    #   - 隔得太久：参考答案太旧，学习会变慢；                          
    #   - 500 次是本实验在稳定性和收敛速度之间的折中。seed 0 整轮训练同步了 185 次。

        return float(loss.item())
