# Actor-Critic 框架讲解（结合第六讲课件）

> 面向 lab3 验收的讲解材料。课件：`../六-actor_critic-A2C-A3C-PPO.pdf`（第六讲，19 页，顺序为 A2C → A3C → PPO）。
> 代码：本实验的 `ppo.py` / `train.py`。文中"课件 P*n*"指该 PDF 的第 n 页。

## 0. 一句话定位

Actor-Critic 是**策略梯度**与**价值函数**两条路线的合流：用一个网络（Actor）直接输出"该做什么"的概率，再用另一个网络（Critic）估计"这个状态值多少分"，把后者当作前者的**评价器**，为策略梯度提供方差更低的权重。A2C、A3C、PPO 都是这个框架的实例，区别只在**优势怎么估**和**一步更新多大**。

---

## 1. 为什么需要它：从 DQN 的困境说起

lab2 的 DQN 学的是 $Q(s,a)$，策略是派生的 $\pi(s)=\arg\max_a Q(s,a)$。这条路线有两个绕不开的问题：

1. **argmax 不可导**，无法对策略参数求梯度，只能靠"价值迭代 + 贪心"间接改进策略；
2. 动作空间一旦连续或组合爆炸，$\arg\max$ 本身就难求；随机策略（机器人、游戏里的混合策略）更是无法用 argmax 表达。

策略梯度方法的思路是：**别绕了，直接把策略本身参数化**。对目标函数

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\Big[\sum_{t=0}^{\infty}\gamma^t r_{t+1}\Big]
$$

求梯度，用对数导数技巧 $\nabla\pi=\pi\,\nabla\log\pi$，得到**策略梯度定理**（课件 P15 给出的形式）：

$$
\nabla_\theta J(\theta)=\mathbb{E}\big[A^{\pi}(s,a)\,\nabla_\theta\log\pi_\theta(a\mid s)\big]
$$

含义极其直白：**这个动作比平均水平好（$A>0$）就增大它的概率，差（$A<0$）就减小**。整个 Actor-Critic 框架就是围绕"如何把 $A$ 估得又准又稳"展开的。

---

## 2. 两个网络的分工（课件 P3）

| | Actor（策略网络 / 演员） | Critic（价值网络 / 评论家） |
| --- | --- | --- |
| 参数 | $\theta$ | $\phi$ |
| 输入 | 状态 $s_t$ | 状态 $s_t$（**同一个状态**） |
| 输出 | 动作分布 $\pi_\theta(\cdot\mid s_t)$ | 标量 $V_\phi(s_t)$ |
| 语义 | 每个动作该选的概率 | 从该状态出发、**按当前 Actor 的策略继续走**，预计能拿多少累计回报 |
| 决策 | **是**，动作按 $\pi_\theta$ 随机采样 | **否**，从不直接选动作 |
| 本实验结构 | 4 → 64 → 64 → 2（tanh） | 4 → 64 → 64 → 1（tanh，输出层不加激活） |
| 本实验代码 | `ppo.py:79` `ActorNetwork` | `ppo.py:107` `CriticNetwork` |

三点容易讲错的地方：

- **Critic 评的是"状态"不是"动作"**。课件 P3 明确写 Critic 输入 $s_t$、输出一个标量。评"状态-动作对"的是 $Q$，那是另一条路线（DDPG 类）。
- **$V_\phi$ 是"当前策略下"的价值**，Actor 一变，Critic 要学的目标就变了 —— 这就是课件 P9 说的"二者相互影响，训练仍可能发生震荡"的根源。
- **两个网络参数独立、只共享输入**（`ppo.py:132` `ActorCritic`）。也可以共享主干以省参数，但那样 Critic 的梯度会串进策略网络，报告里 Actor 概率曲线和 Critic 损失曲线的含义就不干净了。

采样动作的实现：`ppo.py:143` `act_dist()` 返回 `dist.Categorical(logits=...)`，`sample()` 即"按概率随机采样"。**没有 ε-greedy**——探索是策略自带的随机性带来的，这是与 DQN 最直观的区别。

---

## 3. 核心问题：为什么权重用 Advantage，而不是回报或 Q 值（课件 P2「动机」）

最朴素的策略梯度（REINFORCE）是

$$
\nabla_\theta J=\mathbb{E}\big[G_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big]
$$

它是无偏的，但方差极大：$G_t$ 由**整条随机轨迹**决定。一条轨迹里既有"动作好"的成分，也有"这个状态本来就好、后面运气也好"的成分，全被算进权重里 —— 于是一个在好状态下随手做的烂动作也可能被强化。

课件 P2 的问法是："当前状态本身有多好"和"当前动作相对于其他动作究竟有多好"应当分开。定义优势函数

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s),\qquad V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s],\quad Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]
$$

就得到课件 P2 最后框出的"具有优势函数的策略梯度"。

**为什么减去一个 $V(s)$ 不改变梯度期望（基线定理）**：

$$
\mathbb{E}_{a\sim\pi}\big[\nabla_\theta\log\pi_\theta(a\mid s)\,b(s)\big]=b(s)\sum_a\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)=b(s)\nabla_\theta\underbrace{\sum_a\pi_\theta(a\mid s)}_{=1}=0
$$

即：**任何只依赖状态的基线 $b(s)$，加进权重都不引入偏差，只改变方差。** $b=V^\pi$ 是接近最优的选择，而 Critic 存在的意义就是把这个 $b$ 学出来。这一句是 Actor-Critic 最本质的动机，答辩时值得写在黑板上。

---

## 4. Advantage 从哪来：一条偏差—方差谱系

真实的 $Q^\pi,V^\pi$ 都拿不到，所以 Advantage 只能**估计**。课件沿着一串估计器展开：

### 4.1 一步 TD（课件 P3、P4）

$$
A_t=\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
$$

课件 P3 的红字："基础一步 Actor-Critic 中，**TDError 本身就可以作为 Advantage 的估计**"。

课件 P4 给了一个更严谨的表述，值得记住：把 Bellman 方程 $Q^\pi(s_t,a_t)=\mathbb{E}[r_t+\gamma V^\pi(s_{t+1})\mid s_t,a_t]$ 代入 $A^\pi=Q^\pi-V^\pi$，得

$$
\mathbb{E}\big[\delta_t^\pi\mid s_t,a_t\big]=A^\pi(s_t,a_t)
$$

也就是"**TD Error 并非严格等于真实 Advantage；在价值函数准确的前提下，它在给定状态和动作下的条件期望等于 Advantage**"。方差最小，但**有偏**——偏差来源正是 Critic 还不准。

### 4.2 n-step Return（课件 P4、P5）

$$
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V_\phi(s_{t+n}),\qquad A_t=G_t^{(n)}-V_\phi(s_t)
$$

前 $n$ 项奖励来自真实环境，最后一项用 Critic 对第 $n$ 步之后状态的价值估计（bootstrap）。课件 P4 的谱系框：**1-step TD —— n-step TD —— Monte Carlo**，n-step 处在中间。$A_t>0$ 表示"这次实际经历比 Critic 原来预计的更好"，Actor 应增加该动作概率（课件 P5）。

### 4.3 GAE（课件 P18 Step 3）

n-step 的 $n$ 到底取几？GAE 的做法是**不选，全部加权平均**：

$$
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}
$$

展开即 $\hat A_t=\delta_t+\gamma\lambda\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots$，课件 P18 注明"**$\lambda$ 控制偏差和方差**"：

- $\lambda=0$：只剩 $\delta_t$，退化为一步 TD（A2C 的做法），方差小、偏差大；
- $\lambda=1$：退化为蒙特卡洛，无偏、方差大。

实际计算用等价的**倒序递推**（`ppo.py:195` `compute_returns`）：

$$
\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}
$$

这里的 $(1-d_t)$ 是一个容易被忽略但很关键的设计：**截断 ≠ 终止**。杆倒 / 出界（真终止）处必须切断自举（$d_t=1$），而 500 步上限（截断）时系统还活着，要用 $V_\phi(s')$ 继续自举（$d_t=0$）。课件 P13 的 Step 6 说的是同一件事："计算末端 Bootstrap：**未终止** $R=V_\phi(s_{\mathrm{end}})$，**已终止** $R=0$"。本实验在 `ppo.py:220`–`227` 用三分支显式区分了这两种情况。

Critic 的回归目标取 $R_t=\hat A_t+V_\phi(s_t)$（"优势 + 基线"），即 n-step 回报的 GAE 版本。

---

## 5. 三项损失：Actor-Critic 的总目标（课件 P5）

课件 P5 右下角的总损失：

$$
L=L_{\mathrm{Actor}}+c_v L_{\mathrm{Critic}}-\beta H
$$

| 项 | 公式 | 作用 | 本实验代码 |
| --- | --- | --- | --- |
| Actor | $L_{\mathrm{Actor}}=-\hat A_t\log\pi_\theta(a_t\mid s_t)$ | 把 $\hat A$ 当**常数评价权重**，最大化对数似然 | `ppo.py:379`（乘的是 ratio，见 §7） |
| Critic | $L_{\mathrm{Critic}}=\tfrac12\big[V_\phi(s_t)-G_t^{(n)}\big]^2$ | 让价值估计追上真实回报 | `ppo.py:392`（Huber，$\delta=10$） |
| 熵 | $H(\pi_\theta)=-\sum_a\pi_\theta(a\mid s)\log\pi_\theta(a\mid s)$，取 $-\beta H$ | 熵奖励，防止策略过早确定化 | `ppo.py:397`–`400`（$c_2=0.01$） |

课件 P5 中间栏解释了为什么需要熵项："如果只根据 Advantage 不断优化当前最优动作，策略可能过早变得非常确定"，例如 $\pi(a_1\mid s)=0.999,\pi(a_2\mid s)=0.001$ 时，"策略越均匀，熵越大；越确定，熵越小"，于是统一写成需要最小化的 $-\beta H$（$\beta>0$）。**这就是"Actor-Critic 的探索机制"**：不靠 ε-greedy 这种外部扰动，而是策略内生地保持随机性。本实验报告的 Exploration 曲线（策略熵）画的就是这个量，上限 $\ln 2\approx0.693$（二动作均匀分布）。

注意 $c_v,\beta$ 只是**权重**，不是可学习参数；三处梯度在 `ppo.py:407` 一次性 `clip_grad_norm_(0.5)` 后分别用各自的 Adam 更新（`ppo.py:282`）。

---

## 6. A2C 与 A3C：并行采样是"工程增益"，不是"算法增益"

课件用了一半篇幅讲 A2C/A3C，核心是**怎么把采样变快**，算法本身没变（还是 §5 那三项损失）。

- **A2C（Advantage Actor-Critic，课件 P2–P8）**：同时跑 $N$ 个相互独立的环境实例，**共用同一套** $\pi_\theta,V_\phi$；每个环境各跑 $n$ 步；**等待全部环境完成这一批采样**后把样本合在一起算梯度，做一次**同步（Synchronous）**的批量更新 $\theta\leftarrow\theta',\ \phi\leftarrow\phi'$，下一轮所有环境再用新参数。课件 P6 红字："**同步是 A2C 与 A3C 区别的关键**"。
- **A3C（Asynchronous，课件 P10–P14）**：存在一套**全局网络**，每个 Worker 有自己的**局部网络**副本；rollout 开始前 pull 一次参数（$\theta^{(k)}\leftarrow\theta$），算完梯度立刻 push 到全局参数上（$\theta\leftarrow\theta-\alpha_\theta g_\theta^{(k)}$），**不等别人**。课件 P11 特别澄清："A3C 的异步，**不是** Actor 和 Critic 之间异步，**也不是**状态和动作之间异步，**而是多个 Worker 对共享全局参数的更新是异步进行的**"。代价是参数陈旧（stale），好处是梯度多样性可以抵消单条轨迹的高度相关性（课件 P12）。
- **为什么不依赖经验回放池**（课件 P14 优点第三条）：策略梯度要求样本来自**当前**策略；用旧策略的样本会引入偏差，必须做重要性采样修正 —— 这正是 PPO 干的事。所以 on-policy 方法都是"数据用一轮就丢"，靠并行采样补样本效率。
- **Critic 学不动时 Actor 会跟着遭殃**（课件 P9 局限第一条："Actor 的训练高度依赖 Critic 的评价质量"）。本实验有一个现成的反例：`no_gae`（$\lambda=0$，只用一步 TD 优势）组的 Critic 末段 MAE 从基线的 0.66 恶化到 21.6，首次验证满分从 28 轮推迟到 170 轮 —— 因为 $\lambda=0$ 时 Critic 的回归目标 $R_t=\hat A_t+V_\phi(s_t)=\delta_t+V_\phi(s_t)=r_t+\gamma V_\phi(s_{t+1})$ 完全依赖自身上一轮的估计，误差自我传导；而 $\lambda=0.95$ 的目标里掺进了大量真实奖励，Critic 是被真实数据"拽着走"的。**优势估计器和 Critic 目标是耦合的，不能只改一半。**

**本实验的取舍**：CartPole 环境极便宜（一次完整 rollout 毫秒级），2000 个回合在 CPU 上十几分钟就能训完，因此用**单环境串行 rollout + 每轮 8 个回合**代替 A2C 的多环境并行，效果等价（并行只是提高吞吐，不改变梯度期望）。这是答辩时一个合理的"我为什么没写并行"的回答。

**课件 P19 的四联图是很好的证据**：基础 Actor-Critic（纯 REINFORCE + 一步更新）在 CartPole 上存活步数长期震荡在 20～70，**学不起来**；A2C 约 $2\times10^4$ 次更新到 250；A3C 约 $4\times10^5$ 次全局更新到 250；PPO 只用 **5000 次更新就到 350**。样本效率的排序一目了然，也解释了本实验为什么选 PPO。

---

## 7. PPO 在 Actor-Critic 之上加了什么（课件 P15–P18）

课件 P15 的过渡段是整讲的枢纽：基础 AC、A2C、A3C 的共同点都是 Actor + Critic；而它们共同的**未解问题**是——

> "知道策略应该朝哪个方向变化，却没有明确规定一次究竟可以变化多大。"

学习率小则慢，学习率大则"可能一次发生非常大的改变，甚至把一个原来还不错的策略破坏掉"。课件 P15 红字：**PPO 要解决的核心问题，不是重新定义 Actor，也不是重新定义 Critic，而是怎样让 Actor 的策略更新既有效，又不要一次变化得太大。**

做法（课件 P16–P17）：

1. **概率比** $r_t(\theta)=\dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}$ —— "新策略选这个动作的概率是旧策略的多少倍"。代码：`ppo.py:372` `ratio = torch.exp(logp - mb_logp0)`（用对数域相减再取指数，数值稳定）。
2. **代理目标** $L^{\mathrm{PG}}=\mathbb{E}_t[r_t(\theta)A_t]$ —— 为什么是"概率比 × Advantage"：Advantage 说该增还是该减，ratio 说已经改了多少（课件 P16）。
3. **截断** $L^{\mathrm{CLIP}}=\mathbb{E}_t\big[\min\big(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\varepsilon,1+\varepsilon)\hat A_t\big)\big]$ —— "取二者中**更保守**的一个"，课件 P17 称之为"**悲观的、保守的策略改进目标**"。
4. 总损失 $L=-L^{\mathrm{CLIP}}+c_1L_V-c_2H(\pi)$（课件 P18 最后一行，与本实验 `ppo.py:400` 完全一致，$c_1=0.5$、$c_2=0.01$）。

$\min$ 的四种情形（$\varepsilon=0.2$ 时 $r$ 被夹在 $[0.8,1.2]$）：

| $\hat A$ | $r$ 范围 | $\min$ 取到 | 梯度 | 语义 |
| --- | --- | --- | --- | --- |
| $>0$ | $r<1.2$ | $r\hat A$ | 有 | 继续增大该动作概率 |
| $>0$ | $r>1.2$ | $1.2\hat A$（常数） | **无** | 已经涨得够多了，别再涨 |
| $<0$ | $r>0.8$ | $r\hat A$ | 有 | 继续减小该动作概率 |
| $<0$ | $r<0.8$ | $0.8\hat A$（常数） | **无** | 已经砍得够狠了，别再砍 |

关键在于**两种"过头"的情形梯度都为零**：好动作的概率不能无限抬高，坏动作的概率也不能无限压低 —— 截断只在"朝改进方向走过头"时起作用，从不阻止策略往回走。这就是"悲观"的含义。

**这才让"同一批数据复用多个 epoch"变得安全**：Actor-Critic 原本一条轨迹只能用一次，PPO 用 ratio 把"新策略在旧数据上的表现"写成可优化的目标，用 clip 给复用带来的偏差一个上界，于是可以 10 epoch × minibatch(256) 反复榨取同一批轨迹（`ppo.py:325` `update`）。

配套的诊断量（PPO 特有，也是本实验报告第五节的专项分析）：新旧策略概率比、**截断样本占比**（`ppo.py:384` `(surr1 != surr2).float().mean()`）、**近似 KL** $\approx\frac12\mathbb{E}[(r_t-1)^2]$（`ppo.py:388`）。

---

## 8. 本实验代码对照（讲解时可以按这个顺序走）

| 环节 | 概念 | 位置 |
| --- | --- | --- |
| 两个网络 | Actor / Critic 结构与参数独立 | `ppo.py:79` / `107` / `132` |
| 采样 | `Categorical(logits)` 按概率采样 | `ppo.py:143`、`ppo.py:291` `select_action` |
| 记录 | 存 $s,a,r,\log\pi_{\mathrm{old}},V(s),d$ | `ppo.py:156` `RolloutBuffer`、`ppo.py:181` `add` |
| 优势 | GAE 倒序递推 + 截断/终止分支 | `ppo.py:195` `compute_returns`（三分支在 `220`–`227`） |
| 优势标准化 | 减均值除标准差 | `ppo.py:346` |
| Actor 更新 | ratio → clip → min → 取负 | `ppo.py:372`–`379` |
| Critic 更新 | Huber$(V_\phi(s),R)$，$R=\hat A+V$ | `ppo.py:286`、`392` |
| 熵 | $-c_2 H$ | `ppo.py:397`–`400` |
| 稳定性 | 梯度裁剪 0.5 + Adam 3e-4 | `ppo.py:407`、`282` |
| 主循环 | 采集 → 更新 → 验证 → 存检查点 | `train.py:54` `train`（`103` 采样、`116` 自举、`122` 更新、`135` 验证） |

---

## 9. 三句话总结（答辩开场用）

1. **Actor 决定怎么做，Critic 决定做得怎么样**；Critic 不选动作，它作为**基线**进入优势估计，把"状态本身好坏"从梯度权重里减掉，从而在**不引入偏差**的前提下压低方差。
2. 梯度公式 $\nabla J=\mathbb{E}[A\nabla\log\pi]$ 里唯一难算的是 $A$：一步 TD 方差小有偏、蒙特卡洛无偏方差大，**GAE 用 $\lambda$ 在两者之间做指数加权折中**，本实验 $\lambda=0.95$。
3. Actor-Critic 的固有缺陷是"更新步长没有约束、数据用一次就丢"；**PPO 用截断概率比给步长加上界，换来同一批数据可以复用多个 epoch**，这就是它样本效率远高于 A2C/A3C（课件 P19）的原因。

---

## 10. 可能被追问的点

- **Critic 的梯度会不会污染 Actor？** 本实验两网络参数完全独立，只共享输入，损失相加但梯度各走各的（`ppo.py:282` 两个 Adam）。若共享主干则需要讨论干扰。
- **为什么 Critic 用 Huber 而不是 MSE？** CartPole 的 $R_t$ 量级可达 500，早期 $V$ 接近 0，MSE 会产生巨大梯度；Huber（$\delta=10$）在大误差处退化为线性，配合梯度裁剪让价值学习平稳（`ppo.py:286`）。
- **Advantage 为什么要标准化？** 未标准化的优势尺度随训练进度剧烈变化（回报从 20 涨到 500），标准化后 Actor 的有效步长稳定，且与 $\varepsilon=0.2$ 这个截断范围的语义解耦（`ppo.py:346`）。
- **A2C 能不能也用 clip？** 可以，但 A2C 每批数据只更新一次，$r_t(\theta)\equiv1$，clip 不起作用 —— **截断的意义正建立在"数据复用"之上**。
- **熵系数取 0 会怎样？** 本实验做了消融（`no_entropy` 组，5 种子）：AUC 431.4 → 425.3，首次验证满分 28 轮 → 32 轮，末端策略熵 0.247 → 0.243 —— **在 CartPole 上熵项的直接收益很小**，因为动作只有 2 个、随机初始化时熵就接近最大值 $\ln 2$，早期并不缺探索。能看出差别的地方是稳定性：25 次验证中"均值低于 400 分"的次数从平均 1.6 次增到 3.0 次。所以诚实的结论是：熵项在这里主要**平滑训练过程**，而不是提升性能上限；它在动作空间更大、初期容易一头扎进某个动作的任务上才关键。
- **去掉 clip 会怎样？** `no_clip` 组（5 种子）最终也能拿 500，但训练过程明显失控：近似 KL 末 50 轮均值 0.41～44.7（基线约 0.002，差三个数量级）、单轮峰值最高 1970、概率比峰值 275；末端参数（不取检查点）5 个种子里有 1 个掉到 310.7，靠第 230 轮的检查点才救回来；首次验证满分平均 42 轮（基线 28）；Critic 也跟不上被反复推坏的策略，末段 MAE 0.66 → 9.94，末端熵塌到 0.168。这正是课件 P15"一次变化太大会把原来还不错的策略破坏掉"的实测证据。
