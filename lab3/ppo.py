"""PPO 核心组件：配置、Actor-Critic 网络、轨迹缓冲区与智能体。

本文件只放"与训练流程无关"的零件，训练循环在 train.py：
    Config         —— 全部超参数集中在一个 dataclass 里，方便做消融与参数扫描；
    ActorCritic    —— 参数独立的策略网络（Actor）与价值网络（Critic）；
    RolloutBuffer  —— 存放一批完整轨迹，负责 GAE 优势估计与 minibatch 采样；
    PPOAgent       —— 把网络、优化器、截断目标串起来，一次 update() 完成一轮参数更新。

对应实验要求（策略学习方法实现 CartPole 倒立摆控制）：
    * Actor 输入 4 维状态，输出 2 个动作的对数概率（softmax 后即选择概率）；
    * Critic 输入同样的状态，输出对"未来累计回报"的估计 V(s)，
      既用于 GAE 优势计算，也直接对应报告中"Critic 预测未来回报情况"曲线；
    * 探索不依赖 ε-greedy，而是靠策略本身的随机采样 + 熵正则奖励，
      报告中用策略熵（Exploration 曲线）刻画探索强度的变化。

默认超参数取 PPO-Clip 论文（Schulman et al., 2017）在离散控制任务上的
常用配置：γ=0.99、λ=0.95、ε=0.2、lr=3e-4、每批数据重复优化 10 个 epoch。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.distributions as dist


@dataclass
class Config:
    """一次训练所需的全部超参数。

    使用 dataclass 的好处：可以用 dataclasses.replace(cfg, clip_eps=0.1) 生成
    "只改一个字段"的新配置，参数扫描和消融实验不必复制一长串参数。
    """

    # ---------- 训练规模 ----------
    updates: int = 250             # 参数更新轮数（每轮 = 采集一批轨迹 + 多次小批量优化）
    episodes_per_update: int = 8   # 每轮用当前策略采集的完整回合数
    max_steps: int = 500           # 每回合最大步数，与 CartPole-v1 的截断上限一致

    # ---------- 学习 ----------
    gamma: float = 0.99            # 折扣因子：越接近 1，越重视远期奖励
    gae_lambda: float = 0.95       # GAE 的 λ：偏差-方差折中，0→TD(0)，1→蒙特卡洛
    lr: float = 3e-4               # Adam 学习率
    grad_clip: float = 0.5         # 梯度范数裁剪阈值，防止个别 batch 把网络拉崩

    # ---------- PPO 专属 ----------
    clip_eps: float = 0.2          # 截断范围：新旧策略概率比被限制在 [0.8, 1.2]
    epochs: int = 10               # 每批轨迹重复优化多少个 epoch（off-policy 复用）
    minibatch_size: int = 256      # 每个 epoch 内再切分的 minibatch 大小
    value_coef: float = 0.5        # 价值损失在总损失中的权重
    entropy_coef: float = 0.01     # 熵奖励权重：鼓励策略保持随机性（探索）

    # ---------- 网络结构 ----------
    hidden: tuple[int, int] = (64, 64)  # 两个隐藏层，每层 64 个神经元

    # ---------- 消融开关 ----------
    use_clip: bool = True      # False = 去掉截断，直接优化无界的概率比目标
    use_entropy: bool = True   # False = 去掉熵奖励，只看采样探索还剩多少

    # ---------- 模型选择 ----------
    # 每 eval_every 轮更新做一次贪婪验证，记录验证曲线并保留最优参数。
    # 验证种子与最终测试种子完全不重叠。
    use_best_checkpoint: bool = True
    eval_every: int = 10
    val_episodes: int = 20

    # ---------- 标识 ----------
    name: str = "baseline"       # 实验组名称，用于输出文件名和图例
    seed: int = 0                # 随机种子，用于多种子重复实验

    def to_dict(self) -> dict:
        """转成普通 dict 后可直接写进 JSON，便于随实验结果一起存档。"""
        return asdict(self)


class ActorNetwork(nn.Module):
    """策略网络（Actor）：状态 → 每个动作的对数概率。

    结构 4 → 64 → 64 → 2：
      * 输入层 4 个节点对应 CartPole 的 (x, ẋ, θ, θ̇)；
      * 两个隐藏层使用 tanh——PPO 的经典实现（论文附录代码）用 tanh 而非 ReLU，
        输出端接 softmax 得到类别分布；
      * 输出层 2 个节点是"向左推 / 向右推"的 logits，softmax 后即选择概率。
    与 DQN 的本质区别：这里输出的不是动作价值，而是"选每个动作的概率"，
    动作选择靠按概率随机采样，而不是 argmax。
    """

    def __init__(self, n_obs: int, n_actions: int, hidden: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1),   # 4 → 64
            nn.Tanh(),
            nn.Linear(h1, h2),      # 64 → 64
            nn.Tanh(),
            nn.Linear(h2, n_actions),  # 64 → 2，输出每个动作的 logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入形状 (N, 4)，输出形状 (N, 2)，每一行是两个动作的 logits。"""
        return self.net(x)


class CriticNetwork(nn.Module):
    """价值网络（Critic）：状态 → 状态价值 V(s)。

    结构 4 → 64 → 64 → 1，输出标量"从该状态出发的折扣累计回报"估计。
    输出层不加激活函数：V 值可正可负、无上界。
    Critic 不直接参与动作选择，它的作用有两个：
      1. 在 GAE 里充当基线，把"回报的波动"拆成"动作好 / 状态好"两部分；
      2. 其预测值本身就是报告要分析的曲线（Critic 预测未来回报情况）。
    """

    def __init__(self, n_obs: int, hidden: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1),
            nn.Tanh(),
            nn.Linear(h1, h2),
            nn.Tanh(),
            nn.Linear(h2, 1),   # 输出 V(s)，squeeze 掉最后一维后形状 (N,)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ActorCritic:
    """把 Actor 与 Critic 打包：两者参数完全独立，只共享输入状态。

    采用"双网络"而非"共享主干"，是为了让报告中 Actor 概率曲线与 Critic
    损失曲线的含义更干净（Critic 的梯度不会串进策略网络）。
    """

    def __init__(self, n_obs: int, n_actions: int, cfg: Config) -> None:
        self.actor = ActorNetwork(n_obs, n_actions, cfg.hidden)
        self.critic = CriticNetwork(n_obs, cfg.hidden)

    def act_dist(self, obs: np.ndarray | torch.Tensor) -> dist.Categorical:
        """给定单条观测，返回当前策略的动作分布（含每个动作的概率）。"""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        logits = self.actor(x) # 网络输出logits
        return dist.Categorical(logits=logits) # Categorical内部softmax计算概率

    def value(self, obs: np.ndarray | torch.Tensor) -> float:
        """给定单条观测，返回 Critic 对该状态未来回报的估计 V(s)。"""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        with torch.no_grad():
            return float(self.critic(x).item())


class RolloutBuffer:
    """一批完整轨迹的存储与 GAE 计算。

    与 DQN 的回放池的本质区别：这里不跨批复用数据。每轮更新采集的
    轨迹只被当前这轮（的多个 epoch）使用，用完即弃——PPO 依然是
    "近策略"算法，靠截断限制复用带来的偏差，而不是靠回放池打破相关性。

    存储布局：所有回合首尾相接存成大数组，另用 ep_starts 记录每条回合的
    起点索引，GAE 按回合边界分段计算，避免优势跨回合传播。
    """

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.obs: list[np.ndarray] = []       # 每步的状态
        self.actions: list[int] = []          # 每步实际执行的动作
        self.rewards: list[float] = []        # 每步即时奖励
        self.logps: list[float] = []          # 采样时刻旧策略的 log π(a|s)
        self.values: list[float] = []         # 采样时刻 Critic 的 V(s)
        self.terminateds: list[bool] = []     # 是否"真终止"（杆倒/出界），截断不算
        self.ep_starts: list[int] = []        # 每条回合在数组中的起点下标

    def __len__(self) -> int:
        return len(self.obs)

    def add(self, obs, action, reward, logp, value, terminated) -> None:
        """写入一步转移。terminated 只记"真终止"：500 步截断后状态仍有价值，
        GAE 必须继续自举，不能当成未来为 0。"""
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.logps.append(float(logp))
        self.values.append(float(value))
        self.terminateds.append(bool(terminated))

    def begin_episode(self) -> None:
        """标记一条新回合的起点（在 env.reset 之后调用）。"""
        self.ep_starts.append(len(self.obs))

    def compute_returns(self, last_value: float) -> tuple[np.ndarray, np.ndarray]:
        """按回合计算 GAE 优势 Â 与回报目标 R = Â + V。

        GAE（Generalized Advantage Estimation）：
            δ_t = r_t + γ·V(s_{t+1})·(1-done_t) − V(s_t)
            Â_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...（回合内倒序递推）
        λ 越小越偏向单步 TD（低方差、高偏差），越大越偏向蒙特卡洛
        （无偏、高方差）。λ=0.95 是两者的工程折中。

        last_value：本批最后一步若因回合数取满而被截断，其后继状态的 V 估计，
        用于给"没走完的回合"补一个自举项。
        """
        cfg = self.cfg
        gamma, lam = cfg.gamma, cfg.gae_lambda
        n = len(self.obs)
        adv = np.zeros(n, dtype=np.float32)
        values = np.asarray(self.values, dtype=np.float32)
        rewards = np.asarray(self.rewards, dtype=np.float32)
        terminateds = np.asarray(self.terminateds, dtype=np.float32)

        starts = list(self.ep_starts) + [n]
        for i in range(len(self.ep_starts)):
            s, e = starts[i], starts[i + 1]
            # 回合末尾的自举值：真终止 → 0；被 500 步截断 → 后继状态的 V。
            # 整批数据的最后一个回合用调用方传入的 last_value；其余截断回合
            # 用末状态的 V(s_T) 近似 V(s_{T+1})——只差一步物理演化，误差可忽略。
            if terminateds[e - 1] > 0.5:
                next_v = 0.0
            elif i == len(self.ep_starts) - 1:
                next_v = last_value
            else:
                next_v = values[e - 1]
            gae = 0.0
            for t in range(e - 1, s - 1, -1):
                v_cur = values[t]
                v_next = next_v if t == e - 1 else values[t + 1]
                done = terminateds[t]
                delta = rewards[t] + gamma * v_next * (1.0 - done) - v_cur
                # done 之后优势不再向前传播；(1-λ) 项让 λ→1 时退化为纯 MC。
                gae = delta + gamma * lam * (1.0 - done) * gae
                adv[t] = gae
                next_v = v_cur

        returns = adv + values  # 回报目标 R_t = Â_t + V(s_t)，Critic 向它回归
        return adv, returns

    def get(self):
        """把整批数据转成张量，供 update() 切分 minibatch。"""
        return (
            torch.from_numpy(np.stack(self.obs)),
            torch.tensor(self.actions, dtype=torch.long),
            torch.from_numpy(np.asarray(self.logps, dtype=np.float32)),
            torch.from_numpy(np.asarray(self.values, dtype=np.float32)),
        )

    def clear(self) -> None:
        """一轮更新结束后清空，等待下一批轨迹。"""
        for attr in ("obs", "actions", "rewards", "logps", "values",
                     "terminateds", "ep_starts"):
            getattr(self, attr).clear()


class PPOAgent:
    """PPO-Clip 智能体：封装 Actor-Critic、优化器与截断策略优化。

    一次 update(buffer) 的完整流程：
      1. 用 Critic 算好整批的回报目标 returns；
      2. 优势标准化（减均值除标准差），让策略损失与价值损失量级匹配；
      3. 重复 epochs 个 epoch，每个 epoch 随机切 minibatch：
         a. 旧策略采样时的 log π_old(a|s) 已随轨迹存下，当前网络重算 log π(a|s)；
         b. 概率比 r = exp(log π − log π_old)，损失取
            −min(r·Â, clip(r, 1−ε, 1+ε)·Â)——这就是 PPO 的核心；
         c. 价值损失 (V − returns)²，用 Huber 抑制离群回报；
         d. 加熵奖励 −coef·H(π)，防止策略过早收敛成确定性；
      4. 返回这一轮的统计量（ratio、截断比例、KL、熵、两项损失），
         直接对应报告"策略比例及截断情况"的专项分析。
    """

    def __init__(self, n_obs: int, n_actions: int, cfg: Config) -> None:
        self.cfg = cfg
        self.n_actions = n_actions
        # NumPy 随机数控制动作采样与 minibatch 洗牌，torch 种子控制参数初始化。
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.ac = ActorCritic(n_obs, n_actions, cfg)
        # Actor 与 Critic 参数独立，但共用一个优化器、同一个学习率。
        self.optimizer = torch.optim.Adam(
            list(self.ac.actor.parameters()) + list(self.ac.critic.parameters()),
            lr=cfg.lr,
        )
        self.value_loss_fn = nn.HuberLoss(delta=10.0)

    # ------------------------------------------------------------------
    # 动作采样与评估
    # ------------------------------------------------------------------
    def select_action(self, obs: np.ndarray, greedy: bool = False):
        """从当前策略分布中采样动作。

        训练时 greedy=False：按 π(a|s) 随机采样——这就是 PPO 的"探索"来源，
        不需要 ε-greedy；策略分布本身有多随机，探索就有多充分（熵曲线）。
        评估时 greedy=True：取概率最大的动作，考察策略"确定会怎么做"。
        返回 (动作, log π(a|s), V(s))：logp 与 V 都要随轨迹存下，
        前者算概率比，后者算 GAE。
        """
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        with torch.no_grad():
            logits = self.ac.actor(x)
            d = dist.Categorical(logits=logits)
            if greedy:
                action = int(logits.argmax().item())
            else:
                action = int(d.sample().item())
            logp = float(d.log_prob(torch.tensor(action)).item())
            value = float(self.ac.critic(x).item())
        return action, logp, value

    def policy_prob(self, obs: np.ndarray) -> np.ndarray:
        """返回给定状态下两个动作的选择概率 π(·|s)，用于探针曲线。"""
        with torch.no_grad():
            d = self.ac.act_dist(obs)
        return d.probs.numpy()

    def value_of(self, obs: np.ndarray) -> float:
        """Critic 对给定状态未来回报的估计，用于"预测 vs 实际"曲线。"""
        return self.ac.value(obs)

    # ------------------------------------------------------------------
    # 参数更新
    # ------------------------------------------------------------------
    def update(self, buffer: RolloutBuffer, last_value: float) -> dict:
        """对刚采集的一批轨迹执行 PPO 更新，返回本轮统计量。

        统计量含义（报告专项分析直接引用）：
          ratio_mean / ratio_max —— 新旧策略概率比的均值与峰值，理想情况贴近 1；
          clip_frac              —— 被截断的样本占比，即 min 取了截断分支的步数
                                    比例，反映策略更新"撞墙"的程度；
          approx_kl              —— ½·mean((r−1)²)，KL 散度的二阶近似，
                                    衡量新旧策略分布差多远；
          entropy                —— 策略平均熵（nats），探索强度的度量；
          actor_loss / critic_loss —— 两项损失的均值。
        """
        cfg = self.cfg
        obs, actions, old_logps, old_values = buffer.get()
        adv, returns = buffer.compute_returns(last_value)
        returns = torch.from_numpy(returns)
        adv = torch.from_numpy(adv)

        # ---------- 优势标准化 ----------
        # 减均值除标准差：让正负优势对称、量级为 1，
        # 否则 CartPole 后期回报高达 500，策略梯度会被个别大优势样本主导。
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = obs.shape[0]
        stats = {k: [] for k in ("ratio_mean", "ratio_max", "clip_frac",
                                 "approx_kl", "entropy", "actor_loss",
                                 "critic_loss")}
        # 同一批数据重复优化 epochs 遍（复用轨迹），截断保证复用不跑偏。
        for _ in range(cfg.epochs):
            # 每个 epoch 重新洗牌切 minibatch（打破回合内的顺序相关性）。
            idx = self.rng.permutation(n)
            for j in range(0, n, cfg.minibatch_size):
                mb = torch.as_tensor(idx[j:j + cfg.minibatch_size])
                mb_obs = obs[mb]
                mb_act = actions[mb]
                mb_logp0 = old_logps[mb]
                mb_adv = adv[mb]
                mb_ret = returns[mb]

                # ---------- 前向：当前策略与价值 ----------
                logits = self.ac.actor(mb_obs)
                d = dist.Categorical(logits=logits)
                logp = d.log_prob(mb_act)              # 新策略 log π(a|s)
                value = self.ac.critic(mb_obs)         # 新 Critic V(s)

                # ---------- PPO-Clip 策略损失 ----------
                # 概率比 r(θ) = π(a|s) / π_old(a|s) = exp(logp − logp_old)
                ratio = torch.exp(logp - mb_logp0)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps,
                                    1.0 + cfg.clip_eps) * mb_adv
                if cfg.use_clip:
                    # 取 min：优势为正时限制"涨过头"，优势为负时限制"跌过头"，
                    # 任何方向单步更新都被约束在 1±ε 内。
                    actor_loss = -torch.min(surr1, surr2).mean()
                else:
                    # 消融：去掉截断，直接优化教科书式策略梯度目标。
                    actor_loss = -surr1.mean()
                # 被截断样本占比：min 取了 surr2（截断生效）即计 1。
                clipped = (surr1 != surr2).float()
                stats["clip_frac"].append(float(clipped.mean().item()))
                stats["ratio_mean"].append(float(ratio.mean().item()))
                stats["ratio_max"].append(float(ratio.max().item()))
                # KL 二阶近似 E[(r−1)²]/2，工程上用来监控策略漂移速度。
                stats["approx_kl"].append(float(((ratio - 1.0) ** 2).mean().item() / 2))

                # ---------- 价值损失 ----------
                critic_loss = self.value_loss_fn(value, mb_ret)

                # ---------- 熵奖励 ----------
                # 减去熵的负值 = 奖励高熵：分布越均匀熵越大（2 动作上限 ln2≈0.693）。
                # 没有这一项，策略会过早变成"确定向左/向右"，丧失探索。
                entropy = d.entropy().mean()
                if cfg.use_entropy:
                    total = (actor_loss + cfg.value_coef * critic_loss
                             - cfg.entropy_coef * entropy)
                else:
                    total = actor_loss + cfg.value_coef * critic_loss

                # ---------- 反传与优化 ----------
                self.optimizer.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(
                    list(self.ac.actor.parameters())
                    + list(self.ac.critic.parameters()),
                    cfg.grad_clip,
                )
                self.optimizer.step()

                stats["entropy"].append(float(entropy.item()))
                stats["actor_loss"].append(float(actor_loss.item()))
                stats["critic_loss"].append(float(critic_loss.item()))

        # 每个统计量取所有 minibatch 的均值，作为"这一轮更新"的日志值。
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ------------------------------------------------------------------
    # 序列化：保存/恢复网络参数（与 lab2 一致，写进 run JSON）
    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "actor": {k: v.tolist() for k, v in self.ac.actor.state_dict().items()},
            "critic": {k: v.tolist() for k, v in self.ac.critic.state_dict().items()},
        }

    def load_state_dict(self, sd: dict) -> None:
        # 兼容两种来源：JSON 里的 list（转成张量）与训练中途保存的张量（克隆）。
        def to_tensor(v):
            return v.detach().clone() if torch.is_tensor(v) else torch.tensor(v)

        self.ac.actor.load_state_dict(
            {k: to_tensor(v) for k, v in sd["actor"].items()})
        self.ac.critic.load_state_dict(
            {k: to_tensor(v) for k, v in sd["critic"].items()})
