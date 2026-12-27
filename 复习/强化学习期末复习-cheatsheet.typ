// ==================================================================
//  强化学习期末复习 Cheat Sheet
//  依据：复习课录音字幕（10月31日）、《强化学习复习》要点、讲义二~九、练习题（一）（二）
//  编译：typst compile 强化学习期末复习-cheatsheet.typ
// ==================================================================

#let c-head = rgb("#1a5276")
#let c-sub = rgb("#2874a6")
#let c-key = rgb("#7d3c98")
#let f-eq = rgb("#eaf2f8")
#let s-eq = rgb("#a9cce3")
#let f-ex = rgb("#fef9e7")
#let s-ex = rgb("#f1c40f")
#let f-warn = rgb("#fdedec")
#let s-warn = rgb("#e6b0aa")
#let f-tab = rgb("#f4f6f7")

#set document(title: "强化学习期末复习 Cheat Sheet")
#set page(paper: "a4", margin: (x: 6mm, y: 6mm, top: 7mm), header: none, footer: none)
#set text(font: ("Noto Sans CJK SC", "DejaVu Sans"), size: 7.4pt, lang: "zh", region: "cn")
#set par(justify: false, leading: 0.42em, spacing: 0.45em)
#set list(indent: 0.9em, spacing: 0.45em)
#set enum(indent: 0.9em, spacing: 0.45em)
#set table(stroke: 0.3pt + rgb("#c8d6e5"), inset: 2pt, fill: (x, y) => if y == 0 { rgb("#d6eaf8") } else { white })
#set heading(numbering: none)

// ---- 版式组件 ----
#let eq(body) = block(width: 100%, fill: f-eq, inset: (x: 3pt, y: 2pt), radius: 1.5pt, stroke: 0.3pt + s-eq, body)
#let ex(head, body) = block(width: 100%, fill: f-ex, inset: (x: 3pt, y: 2.2pt), radius: 1.5pt, stroke: 0.4pt + s-ex, [
  #text(weight: "bold", fill: rgb("#9a7d0a"))[例｜#head] #v(-0.15em)
  #body
])
#let warn(body) = block(width: 100%, fill: f-warn, inset: (x: 3pt, y: 2pt), radius: 1.5pt, stroke: 0.4pt + s-warn, body)
#let chip(body) = box(fill: c-head, radius: 1.5pt, inset: (x: 2.2pt, y: 0.6pt), text(6.6pt, white, weight: "bold", body))
#let k(body) = text(weight: "bold", fill: c-key, body)
#let t(body) = text(fill: c-sub, body)

#show heading.where(level: 1): it => {
  v(1.2pt)
  block(width: 100%, fill: c-head, inset: (x: 4pt, y: 2pt), radius: 1.5pt,
        text(8.2pt, white, weight: "bold", it.body))
  v(1.6pt)
}
#show heading.where(level: 2): it => {
  v(0.8pt)
  text(7.6pt, weight: "bold", fill: c-head, "▎" + it.body)
  v(0.8pt)
}

// ---- 标题 ----
#align(center)[
  #text(13pt, weight: "bold", fill: c-head)[强化学习期末复习 Cheat Sheet]
  #v(0.5pt)
  #text(7pt, fill: luma(90))[按《强化学习复习》15 条要点组织 · 公式记号全篇统一 · 每个计算考点配「原理 + 数值例题」]
]
#v(2pt)

#columns(2, gutter: 4mm)[

= 0　全局符号约定（先记这张表）

本表是全篇唯一记号来源；讲义之间记号不一致处，本表已选定一种并标注别名。

#table(columns: (0.30fr, 1fr), table.header([*符号*], [*含义*]),
  [$s_t, a_t, r_t$], [第 $t$ 步的*状态*、*动作*、*即时奖励*],
  [$gamma in [0, 1]$], [*折扣因子*（超参数）：越远的奖励权重越小],
  [$G_t$], [*回报*（return）$= r_t + gamma r_(t+1) + gamma^2 r_(t+2) + dots.c$，从 $t$ 起的折扣累积奖励],
  [$tau$], [*轨迹* $= (s_0, a_0, r_0, s_1, a_1, r_1, dots.c, s_T)$],
  [$P(s' | s, a)$], [*状态转移概率*；矩阵形式 $bold(P)$，元素 $P_(i,j) = P(s_j | s_i, a)$],
  [$R(s,a,s')$], [*奖励函数*（三元组形式）；MRP 中简写 $R(s)$，向量 $bold(R)$],
  [$pi(a | s)$], [*策略* $= P(A_t = a | S_t = s)$，随机策略],
  [$pi_(theta)(a|s)$], [*参数化策略*（Actor / 策略网络），$theta$ 为其参数],
  [$V^(pi)(s), Q^(pi)(s,a)$], [*状态价值* / *动作价值* $= E_pi[G_t | S_t = s]$ / $= E_pi[G_t | S_t = s, A_t = a]$],
  [$V^*, Q^*, pi^*$], [*最优*价值函数与最优策略],
  [$A^(pi)(s,a)$], [*优势函数* $= Q^(pi)(s,a) - V^(pi)(s)$],
  [$Y_t, delta_t$], [*TD 目标* / *TD 误差* $delta_t = Y_t -$ 当前估计],
  [$d_t$], [*终止标志*：$s_(t+1)$ 为终止状态时 $d_t = 1$，否则 $0$],
  [$alpha$], [*步长 / 学习率*（讲义四中 DQN 学习率写作 $eta$）],
  [$theta, phi$], [Actor 参数 / Critic（价值网络 $V_(phi)(s)$）参数；A3C 图中 Critic 写作 $w$],
  [$theta^-$], [*目标网络*参数（DQN），按 $theta^- arrow.l theta$ 周期性复制],
  [$theta_"old"$], [*采样时冻结的旧策略*参数（PPO）],
  [$rho_t(theta)$], [*新旧策略概率比* $= pi_(theta)(a_t|s_t) / pi_(theta_"old")(a_t|s_t)$（讲义六写作 $r_t(theta)$）],
  [$epsilon$, $epsilon_"clip"$], [$epsilon$：ε-greedy *探索率*；$epsilon_"clip"$：PPO *裁剪半径*（讲义里两者都写作 ε，本表加下标区分）],
  [$n, H, lambda$], [n-step *步数*；rollout / 想象 *展开深度* $H$；GAE *混合系数* $lambda$],
  [$J(theta), L$], [策略优化的*目标函数* / 实现时最小化的*损失*],
  [$b(s_t), "sg"(·)$], [*基线* / *stop-gradient*（把该项当常数，不对其求导）],
  [$f, hat(s)_(t+1), e_t$], [*动力学模型* / *预测下一状态* / *一步估计误差*],
  [$z_i, c, N_t(a)$], [logits（动作偏好）/ UCB *探索系数* / 动作 $a$ 的*被选次数*],
  [$beta, eta$], [*熵系数*或*内在奖励权重*（按上下文）/ 内在奖励缩放系数],
)

#warn[
  *讲义记号冲突（答题时以本表为准，并注明约定）*
  - *奖励下标*：讲义二的首项是 $r_(t+1)$，即 $G_t = gamma^0 r_(t+1) + gamma^1 r_(t+2) + dots.c$；讲义三/五/六的首项是 $r_t$，即 $G_t = r_t + gamma r_(t+1) + gamma^2 r_(t+2) + dots.c$。两者只差一次下标平移，*同一份答卷里必须自始至终用同一种*。
  - *概率比*：讲义六写作 $r_t(theta)$，练习题与复习要点写作 $rho_t$；本表用 $rho_t(theta)$，不要与奖励 $r_t$ 混用同一字母。
  - *学习率*：表格方法写 $alpha$，DQN 讲义写 $eta$；本表统一 $alpha$。
  - Critic 参数：讲义六正文 $phi$、A3C 结构图 $w$。
]

= 1　五要素与「奖励 vs 回报」「V vs Q」

#chip[必考·用自己的话说清]

*状态 → 动作 → 奖励 → 回报 → 策略 → 价值* 的因果链：智能体在状态 $s_t$ 按策略 $pi$ 选动作 $a_t$，环境给出奖励 $r_t$ 并转移到 $s_(t+1)$；*回报*是这一时刻之后整段未来的折扣奖励和，*价值*是回报的*期望*。

#eq[$
  G_t = r_t + gamma G_(t+1), quad V^(pi)(s) = E_pi[G_t | S_t = s], quad Q^(pi)(s,a) = E_pi[G_t | S_t = s, A_t = a]
$]

*奖励 vs 回报*（复习要点 1）：奖励是*环境给的一步即时反馈*，随交互当场可得；回报是*智能体真正要最大化的量*，是未来一串奖励的折扣和，需要"往后看"。奖励稀疏（如围棋只在终局给 0/1）时，只能靠回报把远期目标传回早期决策。

*V 与 Q 的关系*（复习要点 1）：$V$ 评价*状态*，$Q$ 评价*状态—动作对*；$V$ 是 $Q$ 在动作上按策略取期望，$Q$ 是"先定动作、再对下一状态取期望"。

#eq[$
  V^(pi)(s) &= sum_a pi(a|s) Q^(pi)(s,a) && "（V 是 Q 的 π-加权平均）" \
  Q^(pi)(s,a) &= sum_(s') P(s'|s,a) [R(s,a,s') + gamma V^(pi)(s')] && "（定动作后一步展开）" \
  V^*(s) &= "arg max"_a Q^*(s,a), quad pi^*(s) = "arg max"_a Q^*(s,a)
$]

#ex[折扣回报的手算（讲义二）][
  一维 7 状态链 $s_1 dots.c s_7$，奖励 $R(s_1) = 5$、$R(s_7) = 10$、其余为 $0$；回合长 4 步，$gamma = 0.5$（权重依次 $1, 0.5, 0.25, 0.125$）。
  $
    G(s_4->s_5->s_6->s_7) = 0 + 0.5 dot 0 + 0.25 dot 0 + 0.125 dot 10 = 1.25
  $
  $
    G(s_4->s_3->s_2->s_1) = 0 + 0.5 dot 0 + 0.25 dot 0 + 0.125 dot 5 = 0.625
  $
  $G(s_4->s_5->s_6->s_6) = 0$：没走到奖励点，回报为 0。*结论：回报衡量的是"这条路径最终能带来多少折扣奖励"，与终点位置强相关。*
]

= 2　强化学习 vs 监督学习 vs 无监督学习

#table(columns: (0.22fr, 1fr, 1fr), table.header([*维度*], [*监督学习*], [*强化学习*]),
  [*数据*], [训练集事先给定、独立同分布], [*由策略自己产生*：选什么动作就见到什么数据，非 i.i.d.],
  [*反馈*], [精确标签 $y$], [标量奖励 $r$，*模糊*且常*延迟*],
  [*目标*], [拟合输入→输出映射], [最大化长期折扣回报 $E_pi[sum_t gamma^t r_t]$],
  [*决策*], [无（一次前向即结束）], [*序贯*：当前动作改变后续状态分布],
  [*探索*], [不需要], [必须平衡*探索与利用*],
  [*联系*], [RL 内部大量使用监督式组件：DQN 的 MSE 损失、模型学习的回归、策略网络的 Softmax 交叉熵], [*无监督*成分：状态表征/特征学习、新颖性与计数型内在奖励],
)

一句话：监督学习"有人告诉正确答案"，无监督学习"没有答案也不做决策"，强化学习"没有答案，只有试错后的分数，而且这个分数是延迟的"。

= 3　马尔可夫决策过程 MDP

#chip[复习要点 3]

*五元组* $M = (S, A, P, R, gamma)$：状态空间、动作空间、状态转移概率、奖励函数、折扣因子。

*马尔可夫性*（公式 + 语言，复习要点 3）：
#eq[$
  P(s_(t+1) | s_t) = P(s_(t+1) | h_t), quad h_t = (s_1, dots.c, s_t)
$]
语言表述：*下一时刻的状态只依赖当前状态（和当前动作），与更早的历史无关*——"未来与过去相对现在条件独立"。因此可以把历史信息全部压缩进 $s_t$，价值函数才有递推结构。

*转移矩阵*：$P_(i,j) = P(s_j | s_i, a)$，第 $i$ 行是"从 $s_i$ 出发到所有后继的概率分布"。
#eq[$
  0 <= P_(i,j) <= 1, quad sum_j P_(i,j) = 1 "（每行和为 1）"
$]
#ex[读图写矩阵（讲义二）][
  4 状态图：$s_1$ 自环 $0.1$、$s_1->s_2$ $0.2$、$s_1->s_4$ $0.7$；$s_2->s_1$ $1$；$s_4$ 自环 $0.5$、$s_4->s_2$ $0.3$、$s_4->s_3$ $0.2$；$s_3->s_2$ $1$。
  $
    P = mat(0.1, 0.2, 0, 0.7; 1, 0, 0, 0; 0, 1, 0, 0; 0, 0.3, 0.2, 0.5, delim: "(")
  $
  逐行检查：$0.1+0.2+0.7 = 1$，$0.5+0.3+0.2 = 1$。*给一个描述就能写出矩阵；给矩阵就能读出某条轨迹的概率（连乘）。*
]

*折扣因子 $gamma$ 的作用与极端取值*（复习要点 3）：
- 作用①让"越早的奖励越重要"，使长期回报有界、级数收敛；②把优化目标限定在有限时间尺度内。数值感受：$gamma = 0.99$ 时 $gamma^(1000) approx 4.3 times 10^(-5)$，1000 步后的奖励可忽略。
- $gamma = 0$：*极度短视*，只优化即时奖励 $G_t = r_t$，等价于贪心。
- $gamma -> 1$：*极度远视*，未来与现在等价；无限视野 + 不衰减时 $G_t$ 可能发散、迭代不收敛。

= 4　贝尔曼方程及其矩阵形式

#chip[复习要点 4]

*核心思想*：价值 = 即时奖励 + 折扣后的后继价值期望（*自举* bootstrapping：用别的估计值来更新自己的估计值）。

#eq[$
  V(s) = underbrace(R(s), "即时奖励") + underbrace(gamma sum_(s') P(s'|s) V(s'), "未来奖励的折扣和")
$]

*推导链*（讲义二，逐行）：
#eq[$
  V(s) &= E[G_t | s_t = s] = E[r_t + gamma r_(t+1) + gamma^2 r_(t+2) + dots.c | s] \
    &= E[r_t | s] + gamma E[G_(t+1) | s] = R(s) + gamma E[V(s_(t+1)) | s] \
    &= R(s) + gamma sum_(s') P(s'|s) V(s')
$]

*矩阵形式*（$bold(V), bold(R)$ 为 $N$ 维列向量，$bold(P)$ 为 $N times N$ 转移矩阵）：
#eq[$
  bold(V) = bold(R) + gamma bold(P) bold(V)
    -> (bold(I) - gamma bold(P)) bold(V) = bold(R)
    -> bold(V) = (bold(I) - gamma bold(P))^(-1) bold(R)
$]
求逆代价 $O(N^3)$，*这就是不用直接法、改用迭代法的理由*（讲义红字"计算量？"）。

*迭代算法（值迭代式求解 MRP）*：
+ 初始化 $V'(s) arrow.l 0$, $V(s) arrow.l "inf"$；
+ 当 $|V - V'| > epsilon$ 循环：$V arrow.l V'$，再对所有 $s$：$V'(s) = R(s) + gamma sum_(s') P(s'|s) V(s')$；
+ 返回 $V'$。收敛判据即价值*不再变化*。

#ex[解贝尔曼方程：直接法 vs 迭代法][
  两状态 MRP：$R(s_1) = 5$, $R(s_2) = 10$, $gamma = 0.5$；$P(s_1|s_1) = 0.5$, $P(s_2|s_1) = 0.5$, $P(s_2|s_2) = 1$。
  *① 列方程*：$V_1 = 5 + 0.5(0.5 V_1 + 0.5 V_2)$, $V_2 = 10 + 0.5 V_2$。
  *② 解*：$V_2 = 10 / (1 - 0.5) = 20$；代入得 $V_1 = 5 + 0.25 V_1 + 0.25 times 20$, 即 $0.75 V_1 = 10$, $V_1 = 13.33$。
  *③ 矩阵验证*：$bold(I) - gamma bold(P) = mat(0.75, -0.25; 0, 0.5, delim: "(")$，解 $(bold(I) - gamma bold(P)) bold(V) = bold(R)$ 得同一结果。
  *④ 迭代法（同一题）*：$V^(0) = (0, 0)$ → $V^(1) = (5, 10)$ → $V^(2) = (8.75, 15)$ → $V^(3) = (10.94, 17.5)$ → $dots.c$ 收敛到 $(13.33, 20)$。*每轮只做一次"奖励 + 折扣后继"，不必解方程组。*
]

*MDP 下的贝尔曼期望方程*（含策略与环境两层随机性）：
#eq[$
  V^(pi)(s) = sum_a pi(a|s) sum_(s') P(s'|s,a) [R(s,a,s') + gamma V^(pi)(s')]
$]
先按 $P(s'|s,a)$ 对下一状态加权（*环境*随机性），再按 $pi(a|s)$ 对动作加权（*策略*随机性）。

= 5　轨迹 τ 与轨迹概率

#chip[复习要点 5]

轨迹 = 一长串 $(s, a, r)$ 的序列。其概率是*初始分布 × 每步策略概率 × 每步转移概率*的连乘：
#eq[$
  P(tau | theta) = rho_0(s_0) product_(t=0)^(T-1) pi_(theta)(a_t | s_t) P(s_(t+1) | s_t, a_t)
$]
其中 $rho_0(s_0)$ 为初始状态分布。*只有 $pi$ 依赖参数 $theta$，$rho_0$ 与 $P$ 由环境决定*——这句话是第 10 节策略梯度推导能成立的根。

#ex[轨迹概率连乘][
  三步轨迹 $s_0 ->[a_0] s_1 ->[a_1] s_2$，$rho_0(s_0) = 1$, $pi(a_0|s_0) = 0.6$, $P(s_1|s_0,a_0) = 0.8$, $pi(a_1|s_1) = 0.3$, $P(s_2|s_1,a_1) = 0.5$。
  $P(tau) = 1 times 0.6 times 0.8 times 0.3 times 0.5 = 0.072$。
  *策略把某动作概率翻倍，轨迹概率就按该动作出现次数成倍变化*——这正是对数求导后变成"逐项相加"的原因。
]

= 6　模型已知 vs 未知：DP / 蒙特卡洛 / TD 三种更新

#chip[复习要点 6]

价值更新都能写成"*向目标靠拢*"的形式 $V arrow.l V + alpha [Y - V]$，*算法之间的差别几乎全在目标 $Y$ 怎么取*。

#table(columns: (0.22fr, 1fr, 0.34fr, 0.34fr), table.header([*方法*], [*目标 / 更新式*], [*要模型?*], [*等回合结束?*]),
  [动态规划 DP], [$V'(s) = R(s) + gamma sum_(s') P(s'|s) V(s')$], [需要 $P, R$], [否（非采样）],
  [蒙特卡洛 MC], [$V(s_t) arrow.l V(s_t) + alpha [G_t - V(s_t)]$], [不需要], [*是*（必须拿到完整 $G_t$）],
  [TD(0)], [$V(s_t) arrow.l V(s_t) + alpha [r_t + gamma V(s_(t+1)) - V(s_t)]$], [不需要], [否（走一步即可）],
  [SARSA], [$Q(s_t,a_t) arrow.l Q + alpha [r_t + gamma Q(s_(t+1),a_(t+1)) - Q]$], [不需要], [否],
  [Q-Learning], [$Q(s_t,a_t) arrow.l Q + alpha [r_t + gamma "max" _a' Q(s_(t+1),a') - Q]$], [不需要], [否],
)

*TD 目标的由来*（自举）：$G_t = r_t + gamma G_(t+1)$，真正的 $G_(t+1)$ 要等未来全部发生才知道，但已有估计 $V(s_(t+1))$，于是
#eq[$
  underbrace(y_t = r_t + gamma V(s_(t+1)), "TD 目标"), quad underbrace(delta_t = r_t + gamma V(s_(t+1)) - V(s_t), "TD 误差")
$]
$delta_t > 0$：实际经历比预期好 → 上调 $V(s_t)$；$delta_t < 0$ → 下调。TD 只在*被经历过的状态*上更新，没走过的状态价值不动。

#ex[TD(0) 逐步更新（讲义三，完整表格）][
  设置：$alpha = 0.1$, $gamma = 1.0$；状态 $S_1 dots.c S_4$（两端为吸收态，价值恒 0）；奖励 $R(S_1) = 5$, $R(S_4) = 10$，其余 $0$；更新式 $V(s_t) arrow.l V(s_t) + alpha[r_t + gamma V(s_(t+1)) - V(s_t)]$，其中 $r_t = R(s_t)$。
  #table(columns: (0.26fr, 0.14fr, 0.14fr, 0.14fr, 0.14fr, 0.18fr), table.header([*回合 / 轨迹*], [$V(S_1)$], [$V(S_2)$], [$V(S_3)$], [$V(S_4)$], [*说明*]),
    [奖励 $R$], [5.000], [0], [0], [10.000], [—],
    [E0 初值], [0], [0], [0], [0], [全 0 起步],
    [E1 $S_2->S_3->S_4$], [0], [0], [0], [1.000], [只有 $S_4$ 被更新],
    [E2 $S_3->S_4$], [0], [0], [0.100], [1.900], [$S_1$ 未访问 → 不动],
    [E3 $S_1->S_2->S_3->S_4$], [0.500], [0.010], [0.280], [2.710], [价值开始传播],
    [E4 $S_4->S_3->S_2->S_1$], [0.950], [0.059], [0.253], [3.467], [反向走 → $S_3$ 略降],
    [E5 $S_2->S_2->S_2->S_2$], [0.950], [0.059], [0.253], [3.467], [自环 $delta_t = 0$],
  )
  *逐步验算*（务必会手算其中任意一行）：
  - E1：$V(S_4) = 0 + 0.1[10 + 0 - 0] = 1.000$；$V(S_3) = 0 + 0.1[0 + underbrace(V(S_4), "旧值 0") - 0] = 0$。
  - E2：$V(S_3) = 0 + 0.1[0 + 1.0 - 0] = 0.100$；$V(S_4) = 1.0 + 0.1[10 + 0 - 1.0] = 1.900$。
  - E3：$V(S_1) = 0 + 0.1[5 + 0 - 0] = 0.500$；$V(S_2) = 0 + 0.1[0 + 0.1 - 0] = 0.010$；$V(S_3) = 0.1 + 0.1[0 + 1.9 - 0.1] = 0.280$；$V(S_4) = 1.9 + 0.1[10 + 0 - 1.9] = 2.710$。
  - E4：$V(S_4) = 2.71 + 0.1[10 + 0.28 - 2.71] = 3.467$；$V(S_3) = 0.28 + 0.1[0 + 0.01 - 0.28] = 0.253$；$V(S_2) = 0.01 + 0.1[0 + 0.5 - 0.01] = 0.059$；$V(S_1) = 0.5 + 0.1[5 + 0 - 0.5] = 0.950$。
  - E5：轨迹全是 $S_2$ 自环，$delta_t = 0.1[0 + V(S_2) - V(S_2)] = 0$ → *价值完全不变*。
  *读表结论*：①高奖励状态 $S_4$ 上升最快；②价值沿轨迹*逐步向外传播*；③*没访问过的状态永不更新*；④往低价值方向走会让当前状态价值下降（E4 的 $S_3$）。
]

= 7　SARSA vs Q-Learning、同策略 / 异策略、Q 表手算

#chip[复习要点 6 + 8]  #chip[考试难点：Q 表计算]

#eq[$
  Q(s_t,a_t) arrow.l Q(s_t,a_t) + alpha [Y_t - Q(s_t,a_t)], quad delta_t = Y_t - Q(s_t,a_t)
$]
#table(columns: (0.24fr, 1fr, 1fr), table.header([*算法*], [*TD 目标 $Y_t$*], [*下一动作*]),
  [SARSA], [$r_t + gamma Q(s_(t+1), a_(t+1))$], [$a_(t+1)$ 由*真正执行的行为策略* $mu$ 选出（可能是探索动作）],
  [Q-Learning], [$r_t + gamma "max"_(a') Q(s_(t+1), a')$], [不选实际动作，直接取 $max$（假想贪心）],
)

*同策略 on-policy*：行为策略与目标策略*同一个*（$mu = pi$），SARSA 学的是"我这样带探索地走下去值多少"。
*异策略 off-policy*：*用行为策略 $mu$ 探索、用另一目标策略 $pi$ 评价与改进*（$mu != pi$），Q-Learning 的行为策略是 ε-greedy、目标策略是纯贪心。
+ 代价：Q-Learning 的 $max$ 会把估计噪声系统性放大 → *过估计*（讲义二红字），这也是 DQN 要用目标网络软更新的原因之一。
+ Cliff Walking 上：Q-Learning 学出*贴崖的最优路径*（贪心执行时容易掉崖），SARSA 学出*绕开的保守路径*（把探索代价算进目标）。

#ex[SARSA 与 Q-Learning 一步对比][
  已知 $Q(s,a) = 3.0$；执行 $a$ 得 $r = 2$、到达 $s'$；$Q(s',a_1) = 5.0$, $Q(s',a_2) = 1.0$，行为策略这次*实际*选了探索动作 $a_2$。取 $gamma = 0.9$, $alpha = 0.5$。
  - SARSA：$Y = 2 + 0.9 times 1.0 = 2.9$, $Q(s,a) = 3 + 0.5(2.9 - 3) = 2.95$。
  - Q-Learning：$Y = 2 + 0.9 times 5.0 = 6.5$, $Q(s,a) = 3 + 0.5(6.5 - 3) = 4.75$。
  *同一份经验，Q-Learning 更新得更"乐观"*，因为它假设下一步一定能拿到最好的 $a_1$。
]

#ex[Q 表综合手算（最像考题的形式）][
  状态 $A, B$；动作 {左, 右}；$gamma = 0.9$, $alpha = 0.5$；初值 $Q(A,"左") = 1$, $Q(A,"右") = 2$, $Q(B,"左") = 3$, $Q(B,"右") = 0.5$。
  采集到经验：在 $A$ 执行"右"，得 $r = +5$，到达 $B$（非终止）。
  + ① 目标：$Y = 5 + 0.9 times "max"(3, 0.5) = 5 + 2.7 = 7.7$
  + ② TD 误差：$delta = 7.7 - 2 = 5.7$
  + ③ 更新：$Q(A,"右") = 2 + 0.5 times 5.7 = 4.85$；其余表项*不变*（没被经历就不动）
  + ④ 新贪心策略：$pi(A) = "arg max"_a Q(A,a) = "右"$（因 $4.85 > 1$）
  + ⑤ 若 $epsilon = 0.2$, $|A| = 2$：贪心动作概率 $1 - epsilon + frac(epsilon, |A|) = 0.8 + 0.1 = 0.9$，非贪心 $frac(0.2, 2) = 0.1$
]

= 8　策略评估 → 策略改进 → 广义策略迭代 GPI

#chip[复习要点 4/8]

*策略评估*：固定 $pi$，求 $V^pi$（DP 迭代 / MC / TD 三种口径都行）。
*策略改进*：$pi'(s) = "arg max"_a Q^pi(s,a)$；只要 $pi' != pi$ 就严格变好。
*广义策略迭代*：评估与改进交替进行，$pi -> Q^pi -> pi' -> Q^(pi') -> pi'' -> dots.c$，直到策略不再变化。
*值迭代*（把两步合成一步）：
#eq[$
  V_(k+1)(s) = "max"_a [R(s,a) + gamma sum_(s') P(s'|s,a) V_k(s')], quad "收敛判据": |V_(k+1) - V_k| <= epsilon
$]
收敛后导出 $pi^*(s) = "arg max"_a [R(s,a) + gamma sum_(s') P(s'|s,a) V^*(s')]$。

#ex[策略迭代两轮（2 状态 2 动作）][
  状态 $A, B$；动作 右/左；$gamma = 0.9$；确定性转移：
  $A$"右"$: r=1 -> B$；$A$"左"$: r=0 -> A$（自环）；$B$"右"$: r=0 -> A$；$B$"左"$: r=2 -> B$（自环）。
  *初始策略* $pi_0$：$A$ 取左、$B$ 取左。
  + ① 评估：$V(A) = 0 + 0.9 V(A) => V(A) = 0$；$V(B) = 2 + 0.9 V(B) => V(B) = 2 / (1 - 0.9) = 20$。
  + ② 改进：$Q(A,"左") = 0 + 0.9 times 0 = 0$, $Q(A,"右") = 1 + 0.9 times 20 = 19$ → $A$ *改为右*；$Q(B,"左") = 2 + 0.9 times 20 = 20 > Q(B,"右") = 0 + 0.9 times 0 = 0$ → $B$ 保持左。
  + ③ 再评估（$pi_1$：$A$右、$B$左）：$V(A) = 1 + 0.9 times 20 = 19$, $V(B) = 20$。
  + ④ 再改进：$Q(A,"左") = 0.9 times 19 = 17.1 < 19$；$Q(B,"右") = 0.9 times 19 = 17.1 < 20$ → *策略不变，收敛*。
  *最优策略* $pi^* = {A: "右", B: "左"}$，$V^* = (19, 20)$。
]

#ex[值迭代三轮（同一道题）][
  $V_0 = (0, 0)$
  → $V_1(A) = "max"(1, 0) = 1$, $V_1(B) = "max"(0, 2) = 2$
  → $V_2(A) = "max"(1 + 0.9 times 2, 0.9 times 1) = "max"(2.8, 0.9) = 2.8$, $V_2(B) = "max"(0.9 times 1, 2 + 0.9 times 2) = 3.8$
  → $V_3 = (4.42, 5.42)$ $dots.c$ 收敛到 $(19, 20)$。
  *对比*：值迭代每轮只推进一点点（靠自举传播），策略迭代靠"解一次评估"直接跳到 $V=19/20$——这就是两者收敛速度差异的来源。
]

= 9　DQN：深度 Q 学习

#chip[复习要点 7]

*为什么不能用 Q 表*：① 内存（Cliff Walking $4 times 12 = 48$ 状态 × 4 动作 = 192 个数尚可，CartPole 每维离散 100 档 → $10^8$ 状态、2 动作 → 约两亿个数）；② *没有泛化能力*——一个状态上的学习无法迁移到相似状态。DQN 把"填格子"变成"学函数" $Q(s,a;theta)$，*参数共享*正是泛化的来源。

#eq[$
  Q(s,a;theta): quad h^(l) = sigma(W^(l) h^(l-1) + b^(l)), quad Q(s, dot;theta) = W^(L) h^(L-1) + b^(L)
$]
*网络输入输出*：输入*一个*状态，输出*该状态下所有动作*的 Q 值向量 $[Q(s,a_1;theta), dots.c, Q(s,a_m;theta)]$；*输出层不接 Softmax*——Q 值不是概率，不要求非负、不要求和为 1。

#eq[$
  y_i &= r_i + gamma (1 - d_i) underbrace("max"_(a') Q(s_i', a'; theta^-), "目标网络给出"), quad L(theta) = frac(1, N) sum_(i=1)^N [y_i - Q(s_i, a_i; theta)]^2 \
  theta &← theta - alpha nabla_theta L(theta), quad theta^- arrow.l theta quad "每 M 步复制一次"
$]

*三个不稳定来源 → 三个对策*：
#table(columns: (0.42fr, 1fr), table.header([*问题*], [*对策与理由*]),
  [连续样本高度相关（$x_t$ 与 $x_(t+1)$ 强相关，破坏 i.i.d. 假设）], [*经验回放* $D = {(s_i, a_i, r_i, s_i', d_i)}$：随机抽 mini-batch，打破相关性 + 复用昂贵经验],
  [目标值跟着网络动（$y$ 里含同一个网络 → "追赶移动的靶"）], [*目标网络* $theta^-$：隔 $M$ 步才复制，让一段时间内目标近似固定],
  [参数共享导致一处更新扰动全局], [小步长 + Huber 损失 + 周期复制，抑制单步冲击],
)

#eq[$
  "Huber"(delta) = mat(frac(1, 2) delta^2, "|delta| <= kappa"; kappa (|delta| - frac(1, 2) kappa), "|delta| > kappa", delim: "{")
$]
小误差用二次项（梯度平滑），大误差用线性项（*抗离群值、防止梯度爆炸*）。

*Adam*（讲义四逐行）：$m_t = beta_1 m_(t-1) + (1 - beta_1) g_t$, $v_t = beta_2 v_(t-1) + (1 - beta_2) g_t^2$, $hat(m)_t = frac(m_t, 1 - beta_1^t)$, $hat(v)_t = frac(v_t, 1 - beta_2^t)$, $theta_(t+1) = theta_t - alpha frac(hat(m)_t, sqrt(hat(v)_t) + epsilon)$；默认 $beta_1 = 0.9$, $beta_2 = 0.999$, $epsilon = 10^(-8)$。含义：*一阶矩（动量）+ 二阶矩（自适应步长）+ 偏差校正*。

#ex[DQN 一次参数更新][
  目标网络对 $s'$ 输出 $[Q(s',"左";theta^-), Q(s',"右";theta^-)] = [0.4, 1.2]$；$r = 1$, $d = 0$, $gamma = 0.99$。
  + ① $y = 1 + 0.99 times (1 - 0) times 1.2 = 2.188$
  + ② 在线网络 $Q(s,a;theta) = 1.5$ → $delta = y - Q = 0.688$，$L = frac(1, 2) delta^2 = 0.2367$
  + ③ $frac(partial L, partial Q) = -(y - Q) = -0.688$；设 $frac(partial Q, partial theta) = 0.2$ → $frac(partial L, partial theta) = -0.1376$
  + ④ $theta ← theta - alpha frac(partial L, partial theta) = theta + 0.01 times 0.1376 = theta + 0.001376$（$alpha = 0.01$）
  *结论：$y > Q$ 时更新使 $Q$ 上升*，方向与表格型 Q-Learning 完全一致，只是"改表项"变成"改参数"。
]

#warn[*判断/选择高频点*] ① DQN *不是*普通监督学习：目标 $y$ 由网络自己算出，随参数移动。② mini-batch 里的样本*不必*属于同一条轨迹、*不必*时间连续（回放池随机抽样正是为了打破连续性）。③ 目标网络*不是每步更新*，否则目标与预测同源、失去稳定作用。④ DQN 仍是 off-policy：回放池里的旧策略经验可被复用。⑤ DQN 仍需 ε-greedy：网络只给出当前最优估计，探索要靠外部随机性。⑥ DQN 不直接用于连续动作，因为 $max_a Q(s,a)$ 在连续 $a$ 上不可解。

= 10　策略学习：目标函数与对数概率梯度推导

#chip[复习要点 9] #chip[证明题：对数概率技巧]

*价值学习 vs 策略学习*（练习题二 1）：价值学习先学 $Q(s,a)$ 再*导出*策略 $a_t = "arg max"_a Q(s_t,a)$；策略学习把策略直接写成参数化分布 $pi_(theta)(a|s)$，用梯度直接优化长期回报，天然支持随机策略与连续动作。

*目标函数*：
#eq[$
  J(theta) = E_(tau tilde pi_(theta)) [R(tau)] = sum_tau P(tau) R(tau), quad R(tau) = sum_(t=0)^(T-1) gamma^t r_t
$]

*引理（对数导数技巧）*：对任意可微正值函数 $f(theta)$，
#eq[$
  nabla_theta log f(theta) = frac(nabla_theta f(theta), f(theta))
  quad arrow.r.double quad nabla_theta f(theta) = f(theta) nabla_theta log f(theta)
$]
（证明就是一步链式法则 $log f$ 对 $theta$ 求导；*它把"分布的梯度"改写成"对数概率的梯度"，从而能采样求期望*。）

*推导（逐行，考试要能默写）*：
#eq[$
  nabla_theta J(theta) &= nabla_theta sum_tau P(tau) R(tau) = sum_tau R(tau) nabla_theta P(tau) && "① 梯度与求和交换" \
    &= sum_tau R(tau) P(tau) nabla_theta log P(tau) && "② 用引理" \
    &= E_(tau tilde pi_(theta)) [R(tau) nabla_theta log P(tau)] && "③ 写成期望，可蒙特卡洛采样" \
    &= E [R(tau) nabla_theta log P(tau)]
$]
其中轨迹对数概率为
#eq[$
  log P(tau) = underbrace(log rho_0(s_0), "与 θ 无关 → 梯度 0") + sum_t log pi_(theta)(a_t|s_t) + underbrace(sum_t log P(s_(t+1)|s_t), "环境项 → 梯度 0")
$]
所以 $nabla_theta log P(tau) = sum_t nabla_theta log pi_(theta)(a_t|s_t)$：*梯度只与策略选动作的概率有关，不需要知道环境动力学*。再把整条回报 $R(tau)$ 换成"从 $t$ 起的未来回报 $G_t$"（$R(tau)$ 含过去奖励，与当前动作的梯度无关，换掉后期望不变而方差更小）：
#eq[$
  nabla_theta J(theta) = E_(tau tilde pi_(theta)) [sum_(t=0)^(T-1) G_t nabla_theta log pi_(theta)(a_t | s_t)], quad G_t = sum_(k=0)^(T-t) gamma^k r_(t+k)
$]
因为要*最大化* $J$，用*梯度上升*：$theta arrow.l theta + alpha nabla_theta J(theta)$。

*REINFORCE 单步更新式*（讲义五红框）：
#eq[$
  theta arrow.l theta + alpha G_t nabla_theta log pi_(theta)(a_t | s_t)
$]
含义：$G_t$ 为正（结果好）就*提高*该动作概率，为负就*降低*。

*方差为什么大*（复习要点 9 / 练习题二 3）：$G_t$ 本身是随机变量，$g_t = G_t nabla log pi$ 的方差随 $G_t$ 方差放大。来源四条：① 策略随机性；② 状态转移随机性；③ 奖励随机性；④ 长期累积效应（*轨迹越长方差越大*）。缓解：*基线 / 优势函数*、Actor-Critic 用 TD 自举代替完整回报、n-step / GAE 折中、多个并行环境平均梯度、PPO 裁剪步长。

#ex[REINFORCE 一步参数更新][
  状态 $s$ 下 logits $z = [1.0, 2.0, 0.5]$ → $pi = [0.231, 0.629, 0.140]$；本次采样执行 $a_2$，测得 $G_t = 4$，$alpha = 0.1$。
  + ① Softmax 策略的对数梯度：$nabla_theta log pi_(theta)(a|s) = "1"(a = a_t) - pi_(theta)(a|s)$（对 logits 而言）
    → $[-0.231, 1 - 0.629, -0.140] = [-0.231, 0.371, -0.140]$
  + ② $Delta z = alpha G_t nabla log pi = 0.1 times 4 times [-0.231, 0.371, -0.140] = [-0.0924, 0.1484, -0.0560]$
  + ③ $z' = z + Delta z = [0.908, 2.148, 0.444]$ → $pi' = [0.183, 0.694, 0.123]$
  *被选中且回报为正的动作 $a_2$ 概率从 0.629 升到 0.694*，其余下降——这就是"成功则强化"。
]

= 11　策略的参数化：Softmax 与高斯

*离散动作（Softmax）*：网络输出 $m$ 个 logits $z_i = z_(theta)(s, a_i)$，
#eq[$
  pi_(theta)(a_i | s) = frac(exp(z_i), sum_j exp(z_j)), quad 0 < pi_(theta)(a_i|s) < 1, quad sum_i pi_(theta)(a_i|s) = 1
$]
*采样方式*：在 $[0,1)$ 取均匀随机数，落在哪个累积概率区间就选哪个动作（不是取 $arg max$）。
#ex[Softmax 概率与对数梯度（讲义五板书）][
  $z = [1.0, 2.0, 0.5]$：$e^1 = 2.718, e^2 = 7.389, e^(0.5) = 1.649$，和 $= 11.756$
  → $pi = [0.231, 0.629, 0.140]$。若实际选 $a_2$，则 $nabla log pi = [\ -0.231,\ 1 - 0.629,\ -0.140\,]$；
  讲义另一组数：$pi = [0.2, 0.5, 0.3]$ 选 $a_2$ → $[-0.2, 0.5, -0.3]$。*被选动作分量 $1 - pi_k > 0$（升概率），未选动作为 $-pi_k < 0$（降概率）*。
]

*连续动作（高斯策略）*：$pi_(theta)(a|s) = cal(N)(mu_(theta)(s), sigma_(theta)^2(s))$，网络输出两个节点 $mu$（最合适动作）与 $sigma$（探索程度）。
#eq[$
  log pi_(theta)(a|s) = - frac(1, 2) log(2 pi) - log sigma_(theta)(s) - frac((a - mu_(theta)(s))^2, 2 sigma_(theta)^2(s))
$]
#eq[$
  frac(partial log pi, partial mu) = frac(a - mu_(theta)(s), sigma^2), quad
  frac(partial log pi, partial eta) = frac((a - mu)^2, sigma^2) - 1 quad ("其中" eta = log sigma, sigma = e^eta)
$]
（网络输出 $eta = log sigma$ 而非 $sigma$，保证 $sigma = e^eta > 0$ 恒成立。）

*基线（Baseline）*：
#eq[$
  nabla_theta J = E [sum_t (G_t - b(s_t)) nabla_theta log pi_(theta)(a_t|s_t)]
$]
只要 $b(s_t)$ *与动作无关*，$E[b(s_t) nabla log pi] = 0$，所以*减它不改变梯度期望，却显著降方差*。最常用 $b(s_t) = V(s_t)$，此时 $G_t - V(s_t)$ 就是优势 $A(s,a) = Q(s,a) - V(s,a)$ 的估计——自然过渡到 Actor-Critic。

= 12　Actor-Critic：优势函数与六个核心公式

#chip[复习要点 10]

*分工*：Actor（策略网络 $pi_(theta)(a|s)$）*负责选动作*；Critic（价值网络 $V_(phi)(s)$）*负责评价状态*；两者之间靠 TD 误差 $delta_t$ 传递信号。一句话：*Actor 依 Critic 的评价改策略，Critic 依奖励与下一状态修正价值*。

#eq[$
  a_t &tilde pi_(theta)(a|s_t) && "① 采样动作" \
  y_t &= r_t + gamma (1 - d_t) V_(phi)(s_(t+1)) && "② TD 目标（含终止标志）" \
  delta_t &= r_t + gamma (1 - d_t) V_(phi)(s_(t+1)) - V_(phi)(s_t) && "③ TD 误差 = 优势的一个样本" \
  L_"critic" &= frac(1, 2) [V_(phi)(s_t) - "sg"(y_t)]^2 && "④ Critic 回归损失" \
  L_"actor" &= -"sg"(delta_t) log pi_(theta)(a_t|s_t) && "⑤ Actor 损失（加负号以统一用梯度下降）" \
  theta &arrow.l theta + alpha_theta delta_t nabla_theta log pi_(theta)(a_t|s_t) && "⑥ 等价的梯度上升写法"
$]
*严谨表述（讲义反复强调）*：*不能说 TD 误差等于优势*；正确说法是"在价值函数准确的前提下，TD 误差在给定 $(s_t, a_t)$ 下的*条件期望*等于优势函数"，即 $E[delta_t^pi | s_t, a_t] = A^pi(s_t,a_t)$，所以可用 $A_t approx delta_t$。

*REINFORCE vs Actor-Critic*：
#eq[$
  theta arrow.l theta + alpha underbrace(G_t, "MC 完整回报") nabla log pi \
  quad "对照" quad \
  theta arrow.l theta + alpha underbrace(delta_t, "TD 自举估计") nabla log pi
$]
REINFORCE = MC 策略梯度（*低偏差、高方差*，必须等整条轨迹）；AC = TD 策略梯度（*引入偏差、显著降方差*，一步即可更新）。

*n-step 与 GAE*（偏差—方差谱系：1-step TD — n-step TD — Monte Carlo）：
#eq[$
  G_t^(n) = sum_(k=0)^(n-1) gamma^k r_(t+k) + gamma^n V_(phi)(s_(t+n)), quad A_t = G_t^(n) - V_(phi)(s_t)
$]
#eq[$
  A_t^("GAE"(gamma, lambda)) = sum_(l=0)^(T-t-1) (gamma lambda)^l delta_(t+l)^V, quad delta_t^V = r_t + gamma(1-d_t) V(s_(t+1)) - V(s_t)
$]
递推形式 $A_t = delta_t + gamma lambda A_(t+1)$（从后向前算）。$lambda = 0$ → 只用一步 TD（方差小、偏差大）；$lambda = 1$ → 退化为 MC 优势（偏差小、方差大）；*λ 控制偏差与方差的折中*。

#ex[一步 Actor-Critic 数值演算][
  $V_(phi)(s) = 2.0$, $V_(phi)(s') = 3.0$, $r = 1$, $gamma = 0.95$, $d = 0$；$alpha_"critic" = alpha_"actor" = 0.5$。
  + ① $y = 1 + 0.95 times 3.0 = 3.85$；② $delta = 3.85 - 2.0 = 1.85 > 0$ → *实际比预期好，提高 $a$ 的概率*
  + ③ Critic：$V_(phi)(s) ← 2.0 + 0.5 times (3.85 - 2.0) = 2.925$
  + ④ Actor：若 $pi = [0.2, 0.5, 0.3]$ 且选了 $a_2$，$nabla log pi = [-0.2, 0.5, -0.3]$，取 $alpha_"actor" = 0.1$：
    $Delta z = 0.1 times 1.85 times [-0.2, 0.5, -0.3] = [-0.037, 0.0925, -0.0555]$ → $pi' = [0.188, 0.535, 0.277]$，$pi(a_2)$ 由 $0.5$ 升到 $0.535$。
  *注意 Actor 用的是更新前的 $delta$（$"sg"$ 把目标当常数），Critic 与 Actor 各走各的梯度。*
]

= 13　A2C 与 A3C：并行采样的两种做法

#table(columns: (0.2fr, 1fr, 1fr), table.header([*项*], [*A2C（同步）*], [*A3C（异步）*]),
  [全称], [Advantage Actor-Critic], [Asynchronous Advantage Actor-Critic],
  [并行单位], [$N$ 个环境 $E_1 dots.c E_N$，*共享同一套* $theta, phi$], [$K$ 个 Worker $W_k = (pi_(theta^(k)), V_(phi^(k)))$，各有局部参数],
  [更新时机], [*等所有环境采完 n 步*，汇总 $N times n$ 个样本，一次批量更新（同步）], [Worker 采完就*立刻*把梯度推给全局网络，不等别人],
  [参数流动], [一份参数被所有环境共用], [rollout 开始前 *pull*：$phi^(k) arrow.l phi$；算完 *push*：$theta arrow.l theta - alpha g_(theta)^(k)$],
  [经验回放], [通常不用], [通常不依赖大回放池（梯度多样性天然去相关）],
  [优势], [实现简单、更新方向稳定、易做批归一化], [无需等待、CPU 利用率高、梯度更多样],
  [代价], [被最慢的环境拖住], [参数陈旧、多线程实现复杂],
)

*共同点*：都用 n-step 回报构造优势 $A_t = G_t^(n) - V_(phi)(s_t)$，总损失都带熵正则：
#eq[$
  L = L_"actor" + c_1 L_"critic" - beta H(pi_(theta)), quad
  L_"actor" = - "sg"(hat(A)_t) log pi_(theta)(a_t|s_t), quad H = -sum_a pi log pi
$]
*熵*：策略越均匀熵越大；若只按优势优化，策略会过早确定（如 $pi = [0.999, 0.001]$），探索能力消失，故用 $-\beta H$ 鼓励保持随机性。

= 14　PPO：概率比、裁剪与策略稳定性

#chip[复习要点 10] #chip[练习题高频]

*要解决的问题*：普通策略梯度*知道方向，却规定不了一次能变多大*——步长太小学得慢，太大可能把好策略一次冲垮。PPO 的思想：*在改进策略的同时，限制新策略偏离旧策略的幅度*（Proximal = "保持接近"）。

*概率比*（复习要点里写作 $rho_1$，练习题写作 $rho_i$，讲义写作 $r_t(theta)$，同一个东西）：
#eq[$
  rho_t(theta) = frac(pi_(theta)(a_t | s_t), pi_(theta_"old")(a_t | s_t))
$]
含义：*新策略选该动作的概率是旧策略的多少倍*。$rho = 1$ 表示还没变化；$rho > 1$ 表示新策略更倾向该动作。*刚采完样、尚未更新时，用同一网络重算概率必有 $rho_t = 1$*（练习题一 9：正确）。

*代理目标与裁剪*：
#eq[$
  L^("PG")(theta) = E_t [rho_t(theta) A_t], quad
  L^("CLIP")(theta) = E_t [min(rho_t A_t, "clip"(rho_t, 1 - epsilon_"clip", 1 + epsilon_"clip") A_t)]
$]
#eq[$
  "clip"(rho, 1 - epsilon_"clip", 1 + epsilon_"clip") =
  mat(1 - epsilon_"clip", "若" rho < 1 - epsilon_"clip"; rho, "若" 1 - epsilon_"clip" <= rho <= 1 + epsilon_"clip"; 1 + epsilon_"clip", "若" rho > 1 + epsilon_"clip", delim: "{")
$]
取 $min$ = *悲观 / 保守*：只有"改进且尚未越界"才被奖励；一旦越界，梯度为 0，*不再给继续变化的动机*。

#ex[裁剪的四种情形（$epsilon_"clip" = 0.2$，区间 $[0.8, 1.2]$）][
  #table(columns: (0.16fr, 0.16fr, 0.22fr, 0.22fr, 0.24fr), table.header([$A_t$], [$rho_t$], [$rho_t A_t$], [$"clip" A_t$], [*结果与解释*]),
    [$+2$], [$1.5$], [$3.0$], [$1.2 times 2 = 2.4$], [*取 2.4：被裁剪*。已把概率抬得过高，停止继续奖励],
    [$+2$], [$0.5$], [$1.0$], [$0.8 times 2 = 1.6$], [*取 1.0：未裁剪*。方向正确且未越界，允许继续抬],
    [$-2$], [$0.5$], [$-1.0$], [$0.8 times (-2) = -1.6$], [*取 −1.6：被裁剪*。已压得过低，停止继续惩罚],
    [$-2$], [$1.5$], [$-3.0$], [$1.2 times (-2) = -2.4$], [*取 −3.0：未裁剪*。压坏动作是好事，允许继续],
  )
  *规律*：裁剪只在"更新方向对自己有利、且已经跨过 $1 ± epsilon_"clip"$"时生效。
]

*总损失（讲义六）*：$L = -L^("CLIP") + c_V L_V + c_k L_"entropy"$，其中 $L_V = frac(1, 2)(V_(phi)(s_t) - R_t)^2$, $R_t = A_t + V_(phi)(s_t)$，优势用 GAE：$delta_t = r_t + gamma V(s_(t+1)) - V(s_t)$, $A_t = delta_t + gamma lambda A_(t+1)$。

*保持策略稳定的措施*（复习要点 10 直接问）：
- ① *概率比 + 裁剪*：把单步更新限制在 $1 ± epsilon_"clip"$ 内；
- ② *取 $min$ 的保守目标*：越界即零梯度；
- ③ *冻结旧策略* $theta_"old"$：分母在整个 rollout 内是常数，*不随每次小批量更新而变*；
- ④ *一批数据多 Epoch + Mini-batch*：复用同批样本，但只在每轮 rollout 开始时重新采样形成新的 $pi_"old"$；
- ⑤ *熵正则* $- beta H$：防止策略过早确定；
- ⑥ *Critic 目标用 $"sg"$ / 当常数*，避免自举目标随参数漂移。

#warn[*与 DQN 目标网络的类比*（复习要点 10 的问法）] DQN 的 $theta^-$ 与 PPO 的 $theta_"old"$ 起的是同一类作用：*给被优化量提供一个"暂时不动"的参照*。DQN 每隔 $M$ 步硬复制一次；PPO 则在每轮 rollout 开始时冻结，之后只做若干 epoch 的小批量更新。若每次都即时更新参照量，目标与预测同源移动，裁剪/稳定性约束即失效。

= 15　模型学习（基于模型的强化学习）

#chip[复习要点 11]

*一句话*：*无模型*只从真实经验里直接学 $V / Q / pi$；*基于模型*额外学一个环境模型 $M_(theta)$，用它*生成虚拟经验*或*做规划*，本质是"用更多内部计算换取更少真实环境交互"，目的是*提高真实环境的样本效率*。

#table(columns: (0.24fr, 1fr, 1fr), table.header([*对比项*], [*无模型 Model-Free*], [*基于模型 Model-Based*]),
  [*学什么*], [$V / Q / pi$ 本身], [*环境模型* $M_(theta)$（转移与奖励），再在其上规划或造经验],
  [*样本效率*], [低（要靠大量真实试错）], [*高*（虚拟经验可反复用）],
  [*误差来源*], [估计误差（方差）], [*模型偏差* + 误差累积],
  [*理论保证*], [收敛性较完整], [受模型质量限制：模型错 → 策略可能更差],
  [*代表*], [Q-learning、SARSA、DQN、PPO], [Dyna、残差动力学、MB-PPO、讲义七闭环],
)

*模型的形式*（讲义七）：模型学的是"下一时刻的完整后果"，不只是状态。
#eq[$
  M_(theta): (s_t, a_t) -> (s_(t+1), r_t, d_t), quad hat(s)_(t+1) = f_(theta)(s_t, a_t) approx f_"true"(s_t, a_t)
$]

*一步估计误差*（要点 11 点名要的记号）：
#eq[$
  e_t = hat(s)_t - s_t, quad
  e_(t+1) = f_(theta)(hat(s)_t, a_t) - f_(theta)(s_t, a_t) approx underbrace(J_t e_t, "旧误差继续传播") + underbrace(epsilon_t, "本步新引入的模型误差")
$]
其中 $J_t = frac(partial f_(theta)(s, a_t), partial s)$ 在 $s = s_t$ 处取值（*雅可比*，决定旧误差被放大还是收缩），$epsilon_t = f_(theta)(s_t,a_t) - f_"true"(s_t,a_t)$ 是这一步*新产生*的模型误差。

*误差累积：长期误差 ≠ 各步误差简单相加*（讲义七原话）。Lipschitz 上界：
#eq[$
  norm(e_(t+H)) <= epsilon times frac(L^H - 1, L - 1), quad L = " Lipschitz 常数"
$]
#ex[$epsilon = 0.1$、$H = 5$ 时三种系统的累积误差][
  #table(columns: (0.34fr, 0.66fr, 0.9fr), table.header([*情形*], [*上界*], [*含义*]),
    [$L = 0.8 < 1$], [$0.1 times frac(0.8^5 - 1, 0.8 - 1) = 0.336$], [*有界*：误差自衰减，长期预测可靠],
    [$L = 1$], [$H times 0.1 = 0.5$], [*线性*增长（最乐观的"简单相加"）],
    [$L = 1.2 > 1$], [$0.1 times frac(1.2^5 - 1, 1.2 - 1) = 0.744$], [*指数*放大：一步很准也可能规划出大错],
  )
  *结论（判断句）*：一步预测精度高，*不代表*多步规划结果可靠。
]

*残差动力学模型*（讲义七重点，也是实验四做的）：先用标称/物理模型 $f_0$ 描述主要动力学，网络只学"没解释掉的那部分"。
#eq[$
  delta_t^"dyn" = s_(t+1) - f_0(s_t, a_t), quad hat(delta)_t^"dyn" = g_(theta)(s_t, a_t), quad
  hat(s)_(t+1) = underbrace(f_0(s_t, a_t), "标称模型") + underbrace(g_(theta)(s_t, a_t), "网络残差")
$]
增量形式（对状态变化量做残差学习，实验四用的就是它）：
#eq[$
  Delta s_t = s_(t+1) - s_t, quad hat(s)_(t+1) = s_t + Delta s_t^0 + g_(theta)(s_t, a_t), quad
  L_"res" = frac(1, N) sum_i norm(e_i^"res")^2, quad theta arrow.l theta - alpha nabla_theta L_"res"
$]
*为什么用残差*：残差通常比完整动力学小得多也好学得多——讲义七："因此没有必要让神经网络重新学习整个动力学"。

*概率模型与不确定性*（讲义七）：不预测确定值而预测分布 $delta_t tilde "Normal"(mu_(theta)(s_t,a_t), Sigma_(theta)(s_t,a_t))$；或用 Ensemble $g_(theta_1) dots.c g_(theta_K)$ 取均值 $bar(delta)_t = frac(1,K) sum_k hat(delta)_t^(k)$，*模型之间的分歧（ensemble disagreement）就是认知不确定性*，可直接当内在奖励（§17）。

*闭环六步*（讲义七结尾，简答可默写）：① 真实交互采集 $(s_t,a_t,r_t,s_(t+1))$ → ② 学习环境模型 → ③ 模型生成虚拟轨迹 → ④ 学价值函数 $V(s)/Q(s,a)$ → ⑤ 优化策略 $pi_(omega)(a|s)$ → ⑥ 新策略回到真实环境采集新数据。（即 Dyna 思想：真实经验 + 虚拟经验混合训练）

*模型被"钻空子"（Model Exploitation）*：
#ex[讲义七 p33：规划器主动放大模型误差][
  真实回报 $J(a_1) = 10$, $J(a_2) = 9$, $J(a_3) = 8$（应选 $a_1$）；模型估计 $hat(J)(a_1) = 9.8$, $hat(J)(a_2) = 9.1$, $hat(J)(a_3) = 12$。
  规划器按模型选 *$a_3$*——真实表现最差的那个。机理：$hat(J) = J + eta$，某个动作的 $eta$ 偏大就会被当成"优点"利用。
  *判据*（讲义七）：若 $max_a abs(hat(Q)(s,a) - Q(s,a)) >= frac(Delta_Q(s), 2)$，其中 $Delta_Q(s) = Q(s,a^("opt")) - max_(a != a^("opt")) Q(s,a)$ 为最优与次优的间隔，则*选出的动作可能突然翻转*。
]

#warn[*优点 / 作用 / 局限性（要点 11 的三问）*]
- *优点*：样本效率高；可预演与规划；能给罕见状态造数据；提供不确定性来源（可用于内在奖励与安全约束）。
- *作用*：把"经验"从不可再生的真实交互变成可再生资源。
- *局限*：① 误差累积（上面的上界）；② *模型被利用*：策略专门钻模型错误；③ 高维观测/复杂动力学本身难建模；④ *平均预测误差小 ≠ 控制效果好*（讲义七红字提问）。

= 16　探索与利用

#chip[复习要点 12]

*权衡本质*：价值估计是样本平均，访问少则方差大；只贪心会把"没试过的"永远当成"不好的"。衡量指标是*后悔值* $"Regret"_T = T times J^"opt" - sum_t E[r_t]$。

== ε-greedy（必须会算概率）

#eq[$
  a_t = mat("随机选择一个动作", "概率为" epsilon; "arg max"_a Q(s_t, a), "概率为" 1 - epsilon, delim: "{")
$]
$epsilon$ 的含义是"*进入随机模式的概率*"，*不是*"选某个非贪心动作的概率"——判断/选择题最常挖的坑。$|A|$ 个动作时：
#eq[$
  P("贪心动作") = 1 - epsilon + frac(epsilon, |A|), quad P("某个特定非贪心动作") = frac(epsilon, |A|), quad P("非贪心合计") = epsilon times (1 - frac(1, |A|))
$]
#ex[讲义九 p10：$|A| = 4$、$epsilon = 0.2$][
  四个动作价值 $Q = 8.0, 3.0, 5.0, 2.0$，贪心动作是第 1 个（$8.0$）。
  $P(a_1) = (1 - 0.2) + frac(0.2, 4) = 0.8 + 0.05 = 0.85$；$P(a_2) = P(a_3) = P(a_4) = frac(0.2, 4) = 0.05$。
  检查：$0.85 + 3 times 0.05 = 1$ ✓；非贪心合计 $= 0.15 = 0.2 times (1 - frac(1,4))$ ✓。
  *退火*：$epsilon_t = "max"(epsilon_"min", epsilon_0 lambda^t)$（$0 < lambda < 1$）或 $epsilon_t = epsilon_"min" + (epsilon_0 - epsilon_"min") e^(-k t)$。
  *局限*：一视同仁——$a_2$ 试过 1000 次、$a_3$ 只试过 1 次，ε-greedy 给它俩同样的探索机会。
]

== UCB / LCB（把"没把握"写进打分）

#eq[$
  a_t = "arg max"_a underbrace(Q_t(a), "利用项") + underbrace(c sqrt(frac("ln" t, N_t(a))), "探索项 B_t(a)"), quad t = "已选总次数", N_t(a) = "a 被选次数"
$]
$c >= 0$ 是*探索系数*，$c = 0$ 退化为纯贪心。*LCB* 就是把根号项*前面换成减号* $Q_t(a) - c sqrt(frac("ln" t, N_t(a)))$，取"下界里最好的"，是*悲观/保守*准则（基于模型与鲁棒规划常用），与 UCB 的乐观正好相反。
#ex[讲义九 p15：同一组数据，UCB 选乐观的、LCB 选保险的][
  $t = 100$（$"ln" 100 = 4.605$），$c = 1$；$(Q, N) = (0.9, 50), (0.8, 10), (0.6, 2)$。
  #table(columns: (0.4fr, 0.75fr, 0.65fr, 0.65fr), table.header([*动作*], [*探索项* $c sqrt(frac("ln" t, N))$], [*UCB*], [*LCB*]),
    [$a_1$], [$sqrt(4.605 / 50) = 0.304$], [$0.9 + 0.304 = 1.203$], [$0.9 - 0.304 = 0.597$],
    [$a_2$], [$sqrt(4.605 / 10) = 0.679$], [$0.8 + 0.679 = 1.479$], [$0.8 - 0.679 = 0.121$],
    [$a_3$], [$sqrt(4.605 / 2) = 1.517$], [$0.6 + 1.517 = 2.117$], [$0.6 - 1.517 = -0.917$],
  )
  *UCB 选 $a_3$*（访问最少 → 不确定性最大 → 分数最高）；*LCB 选 $a_1$*（下界最高 → 最稳）；纯贪心选 $a_1$（靠 $Q$）。三者对比就是考点。
]

== Thompson Sampling（后验采样）

伯努利奖励 $R tilde "Bernoulli"(theta_a)$，用 Beta 分布做共轭先验：
#eq[$
  p(theta | a, b) = frac(1, B(a,b)) theta^(a-1) (1 - theta)^(b-1), quad E[theta] = frac(alpha, alpha + beta), quad "Var"(theta) = frac(alpha beta, (alpha + beta)^2 (alpha + beta + 1))
$]
后验：$theta_a | D tilde "Beta"(alpha_0 + S, beta_0 + F)$，即*成功 $alpha arrow.l alpha + 1$、失败 $beta arrow.l beta + 1$*。算法：初始化 $alpha_a = beta_a = 1$（均匀先验 $"Beta"(1,1)$）→ 每步对每个动作*各采一个样本* $tilde(theta)_a tilde "Beta"(alpha_a, beta_a)$ → 选 $a = "arg max"_a tilde(theta)_a$。
#ex[讲义九 p21–23：比的是采样值，不是均值][
  A：试 10 次、成 7 败 3 → $"Beta"(8,4)$，$E = frac(8,12) = 0.667$，$"Var" = frac(8 times 4, 12^2 times 13) = 0.0171$（$sigma = 0.131$）。
  B：试 5 次、成 4 败 1 → $"Beta"(5,2)$，$E = frac(5,7) = 0.714$，$"Var" = frac(5 times 2, 7^2 times 8) = 0.0255$（$sigma = 0.160$）。
  *按均值该选 B*；但这次采样得 $tilde(theta)_A = 0.72 > tilde(theta)_B = 0.61$ → *选 A*。B 方差大，所以它*偶尔*会被选中——这就是自动探索。
  若这次选 B 且成功：$alpha_B arrow.l 6$ → $"Beta"(6,2)$，$E = 0.75$；若失败：$"Beta"(5,3)$，$E = 0.625$。
  先验收窄的直觉：$"Beta"(2,2)$ 的 $"Var" = 0.05$，而 $"Beta"(20,20)$ 的 $"Var" approx 0.0061$——数据越多分布越尖，*探索自动减少*。
]

== 乐观初始化（把探索藏进初值）

$Q_0(a) = 5$（而真实奖励只在 $0$ 到 $1$ 之间）：未知动作被高估 → 贪心必然先试它 → 真实数据把它修正下来 → 试过的动作不再吸引探索。*链条：未知 → 乐观估计 → 主动尝试 → 数据修正*。

#table(columns: (0.28fr, 1fr, 1fr), table.header([*方法*], [*核心思想*], [*特点 / 适用*]),
  [ε-greedy], [以固定概率随机试], [简单、与算法无关；*不区分*不确定性程度；需退火],
  [乐观初始化], [初值高估，靠贪心去试], [对老虎机/确定性环境有效；依赖初值尺度],
  [UCB], [打分 = 价值 + 置信上界], [*乐观*："不确定性奖励"；需访问计数；$c$ 要调],
  [LCB], [打分 = 价值 − 置信下界], [*悲观*保守；鲁棒/基于模型的下界规划],
  [Thompson], [从后验*采样*再贪心], [随机化在参数上，*信息利用最充分*；需可采样的共轭分布],
)

= 17　内在奖励与外在奖励

#chip[复习要点 13]

*组合式*：外在奖励由任务定义，内在奖励度量"*信息本身的价值*"（新颖、不确定、可学习）。
#eq[$
  r_t = r_t^"ext" + beta times r_t^"int", quad beta = "内在奖励权重系数"
$]
*算法的更新结构没有改变，改变的是奖励信号*（讲义九强调）：
#eq[$
  Q(s_t,a_t) arrow.l Q + alpha [ r_t^"ext" + beta r_t^"int" + gamma "max"_(a') Q(s_(t+1),a') - Q ] \
  delta_t = r_t^"ext" + beta r_t^"int" + gamma V(s_(t+1)) - V(s_t) quad "（Actor-Critic / PPO 同理）"
$]
#ex[讲义九 p44：一次合成][
  $r^"ext" = -0.01$（每步小惩罚）、$r^"int" = 0.8$（走到很陌生的格子）、$beta = 0.2$：
  $r_t = -0.01 + 0.2 times 0.8 = 0.15$ → *这一步净奖励为正*，探索被奖励压过了"尽快结束"。
]

*内在奖励的典型方法*（要点 13 要能列举）：
#eq[$
  "① 计数型：" r_t^"int" = frac(eta, sqrt(N_t(s_(t+1)) + 1)) quad "越陌生越大，eta 为系数" \
  "② 预测误差型：" hat(s)_(t+1) = f_(theta)(s_t,a_t), e_t = norm(s_(t+1) - hat(s)_(t+1))^2, r_t^"int" = eta e_t \
  "③ ICM（特征空间）：" r_t^"int" = eta norm(phi(s_(t+1)) - f(phi(s_t), a_t))^2 \
  "④ RND（随机蒸馏）：" r_t^"int" = eta norm(f_"pred"(s_t) - f_"target"(s_t))^2 \
  "⑤ Ensemble 分歧：" U_t = frac(1,K) sum_k norm(hat(s)_(t+1)^(k) - bar(s)_(t+1))^2, r_t^"int" = eta U_t \
  "⑥ 信息增益：" "IG" = D_"KL"( p(theta | D, o) parallel p(theta | D) ) \
  "⑦ 策略熵：" H(pi(·|s)) = - sum_a pi(a|s) log pi(a|s), J_"total" = J_"reward" + alpha E_s[H(pi)]
$]
数值感受（计数型，$eta = 1$）：$N = 1 -> 0.707$，$N = 10 -> 0.302$，$N = 100 -> 0.0995$——*衰减快，天然带退火*。

#warn[*Noisy-TV 问题（要点 13 点名）*] 状态 = 电视屏幕，动作 = 换台/关机，画面随机闪烁。若内在奖励用*原始像素的预测误差*，随机噪声永远预测不准 → $r^"int"$ 恒高 → 智能体*盯着电视看*也不完成任务。*教训*：预测误差要算在*抽象特征 / 潜在空间*上（这正是 ICM、RND 的动机）。
#warn[*内在奖励过强 = 奖励错位*] $beta$ 太大 → 探索过度、"尽量不要结束任务"。*对策*：减小 $beta$；衰减 $beta_t = beta_0 e^(-k t)$；归一化 $hat(r)_t^"int" = frac(r_t^"int" - mu, sigma + epsilon)$；把 $V^"ext"$ 与 $V^"int"$ *分开估计*，只用外在价值决定终止。*原则：内在奖励不能反客为主。*
*熵奖励 ≠ 内在奖励*：熵只让*动作分布*保持随机，内在奖励是让*状态*被真正访问——讲义九原话"*策略随机性 ≠ 有效状态空间探索*"，判断题高频点。

#ex[课堂完整实验：10 × 10 GridWorld（讲义九 p56–62）][
  起点 S、终点 G、有障碍；一条明显长路径 + 一条*隐藏短路径*；$A = { "上", "下", "左", "右" }$。
  $r^"ext"$：每步 $-0.01$、撞墙 $-0.1$、到达终点 $+10$；$r^"int" = frac(eta, sqrt(N_t(s_(t+1)) + 1))$。
  三组对比：ε-greedy、UCB、内在奖励 + ε-greedy。*指标*：状态覆盖率、首次到达终点的轮次、最终回报。
  报告写法（$N = 5$ 个随机种子）：$bar(R)_t = frac(1,N) sum_i R_t^(i)$, $sigma_t = sqrt(frac(1, N-1) sum_i (R_t^(i) - bar(R)_t)^2)$，画均值 ± 标准差带。
  *预期结论*：隐藏短路径只有带内在奖励 / UCB 的组能找到 → *探索不足*表现为"卡在次优长路径"；$beta$ 过大则*探索过度*表现为"来回逛、不进门"。
]

= 18　大模型 × 强化学习（论述题模板）

#chip[复习要点 14]

*一句话定位*：大模型（VLA）提供*语义理解与开放世界先验*——"看到这个场景大概该往哪走"；强化学习提供*长期回报下的决策优化*——"哪个选择真的让最终覆盖率高"。先验解决*冷启动与常识*，RL 解决*长期与试错*，两者用*一致性约束 + 退火系数*绑在一起：先验权重随训练逐渐让位于学出来的价值。

*讲义八的闭环*（背下这条链就能答框架题）：
#eq[$
  o_t -> M_t -> G_t -> "VLA" -> "Graph RL" -> g_t -> "Planner" -> a_t -> o_(t+1)
$]
五个层次：*① 环境感知与增量建图 ② 动态图构建 ③ VLA 语义推理 ④ 图强化学习长期决策 ⑤ 路径规划与运动控制*。分工一句话：*"Graph RL 输出'去哪'，传统规划器与控制器解决'怎么去'"*。

#table(columns: (0.24fr, 1.1fr), table.header([*设计要素*], [*讲义八的具体做法*]),
  [*问题建模*], [部分可观测 $P = (S, A, O, P, R, Omega, gamma)$；信念 $b_t = P(s_t | o_0, a_0)$；*动作是高层目标/路点* $g_t$，不是速度],
  [*图结构*], [动态图 $G_t = (V_t, E_t, X_t, E_t^f)$；异构节点 $V_t = V_t^r union V_t^f union V_t^p union V_t^s$（机器人 / frontier / 拓扑 / 语义）；可通行则连边，边特征 $[d_(i,j)^"geo", c_(i,j), r_(i,j), w_(i,j), chi_(i,j)]$，且 $d_(i,j)^"geo" != norm(p_i - p_j)_2$（*测地距离 ≠ 欧氏距离*）],
  [*节点特征*], [frontier：$x_i = [p_i, d_i, I_i, U_i, C_i, R_i, H_i, S_i, P_i^"VLA"]$（位置、距离、信息量 $I_i approx Delta A_i^"unknown"$、不确定性、拥挤度、风险、历史、语义、VLA 先验）],
  [*VLA 输入输出*], [输入 $(I_t^"RGB", M_t^"local", q, F_t)$；输出三件：场景语义表示、frontier embedding $z_i^"VLA"$、动作先验 $P_"VLA"(g_t = v_i | o_t, G_t, q)$。*不直接输出连续控制量*],
  [*策略网络*], [Graph Actor 打分 $f_(theta)(h_i, h_G)$，与先验融合 $z_i^"RL" + lambda_t times log(p_i^"VLA" + epsilon)$，再 softmax：$pi_(theta)(g_t = v_i | dot.c) = frac(e^(z_i), sum_(j in F_t) e^(z_j))$],
  [*价值网络*], [Graph Critic $f_(phi)(h_G)$，用 transition $(G_t, g_t, r_t, G_(t+1))$ 学长期探索价值；优势用 GAE $sum_l (gamma lambda)^l delta_(t+l)$],
  [*优化*], [PPO：$rho_t = frac(pi_(theta)(g_t | G_t), pi_(theta_"old")(g_t | G_t))$，$E_t[min(rho_t A_t, "clip"(rho_t, 1 - epsilon, 1 + epsilon) A_t)]$；加熵正则 $beta_H H(pi_(theta))$、Critic 损失 $E_t[(V_(phi)(G_t) - R_t)^2]$、*一致性/蒸馏* $L_"VLA" = D_"KL"(p^"VLA" parallel pi_(theta))$；总损失 $L_"actor" + c_v L_"critic" + lambda_D L_"VLA"$，且 $lambda_k = lambda_0 e^(-kappa k)$ *逐步退火*],
  [*奖励设计*], [$r_t = w_D r_t^"dist" + w_R r_t^"repeat" + w_K r_t^"risk"$：新增覆盖距离、重复访问惩罚 $A_t^"revisited" / A_t^"observed"$、风险/碰撞 $P_t^"collision" + eta_r R_t^"terrain"$],
  [*底层执行*], [取 $g_t = v_i^"opt"$ 后解 $"arg min"_P sum_(e in P) c(e)$，$c(e) = d(e) + lambda_r r(e) + lambda_c c_"clearance"(e)$，输出 $[v_t, omega_t]$],
  [*动态图难点*], [节点数随时间变（$|V_t| != |V_(t+1)|$）→ *动作空间随状态变化*；训练分布与执行分布不一致（*分布偏移*）],
)

*通用答题模板*（"一个任务如何同时用到大模型与强化学习"，按 6 步写就不会空）：
+ ① *任务与状态*：环境是什么、能观测到什么（$o_t$）、为什么部分可观测 / 未知。
+ ② *动作空间*：把大模型能影响的定为*高层、离散*动作（目标、路点、指令），底层连续控制交给规划器。
+ ③ *奖励函数*：写成可加形式（进度项 + 重复惩罚 + 风险/代价项），并说明每项*为什么*这样设。
+ ④ *大模型的角色*（三选一或组合）：a. *表征*（把图像/语言编码成状态特征）；b. *先验/教师*（给出动作先验，用 logits 融合或 KL 蒸馏）；c. *奖励设计者*（把偏好/指令转成奖励，即 RLHF 思路）。
+ ⑤ *强化学习的角色*：用 PPO/SAC 等优化*长期回报*；说明为什么不能只靠大模型（它不知道自己决策的长期后果，缺长期试错）。
+ ⑥ *耦合与评价*：先验权重 $lambda_t$ 退火 + 一致性约束防崩溃；给出基线、消融、指标、多随机种子均值 ± 标准差。
#warn[*注意*] 讲义八*没有*讲 RLHF / 奖励模型 / 偏好优化。若题目问"大模型与强化学习的通用关系"，可一句话提 RLHF 三阶段（SFT → 学奖励模型 → PPO 优化）作对照，但主体答案请按上面讲义八的设计框架给——录音里老师的原话是"一个任务是怎么设计的……那可能是考试的题目"。

= 19　考试要点与题型（复习单第 15 条 + 录音）

#chip[复习要点 15]

*题型与分值*：*填空 / 选择 / 判断 50 分*，*计算 / 简答 50 分*；范围是"上课强调的内容"。
*复习单点名的难点*：① *Q 表的计算*；② *算价值函数 / Q 函数*（离散状态手算）；③ *对数概率公式的证明*（把 $theta arrow.l theta + alpha nabla_theta J(theta)$ 推到底，见 §10）。
*计算题书写格式*（拿满分的关键）：先写*原理公式* → 再*代入数字* → 得*结果* → 补一句*结论/比较*。本表每个"例｜"框就是这个格式。
*其他安排*（录音）：*14 号考试*；*实验成绩占 40%*，含*报告 + 验收*；报告在通知当天*统一发一次*（可以发大文件），老师只下载一次。

*高频判断 / 选择清单*（前面各节的坑汇总）：
+ ① 奖励是*即时*信号、回报是*累积*量；$V$ 对状态、$Q$ 对状态-动作对。
+ ② 价值函数是*期望*，所以"某一次探索的结果"不改变期望本身。
+ ③ 转移矩阵*每行和为 1*，$0 <= P_(i,j) <= 1$。
+ ④ $gamma = 0$ 短视（贪心），$gamma -> 1$ 远视且可能发散。
+ ⑤ MC *需要完整回合*、TD *一步即可*；TD 目标 $Y_t = r_t + gamma V(s_(t+1))$ 是*自举*估计。
+ ⑥ SARSA *同策略*（用实际选出的 $a_(t+1)$）、Q-learning *异策略*（用 $max$）；DQN 是*异策略*。
+ ⑦ DQN 网络*输出层不接 softmax*：输出的是 Q 值不是概率，*不要求非负、不要求和为 1*。
+ ⑧ 经验回放的作用是*破坏时间相关性*（不是让目标更准）；目标网络的作用是*稳定 TD 目标*。
+ ⑨ TD 误差*不等于*优势，只在价值函数准确时*条件期望相等*。
+ ⑩ PPO 的 $rho = 1$ 表示新旧策略*此刻相同*（不是"没学到东西"）；$rho > 1$ 表示新策略更倾向该动作。
+ ⑪ 裁剪只在*更新方向对自己有利、且已越过 $1 ± epsilon_"clip"$* 时才生效。
+ ⑫ $epsilon$ 是"进入随机模式的概率"，非贪心总概率 $epsilon times (1 - frac(1, |A|))$。
+ ⑬ 一步预测准 ≠ 长期规划准（误差累积）；模型平均误差小 ≠ 控制效果好。
+ ⑭ 内在奖励过强 → 奖励错位（Noisy-TV）；熵奖励 ≠ 状态空间探索。

= 附录　全篇更新式速查卡

#table(columns: (0.3fr, 1.15fr, 0.35fr), table.header([*算法*], [*更新式（本表统一记号）*], [*见*]),
  [回报], [$G_t = r_t + gamma G_(t+1)$], [§1],
  [价值], [$V^pi(s) = E_pi[G_t | s_t = s]$, $Q^pi(s,a) = E_pi[G_t | s_t = s, A_t = a]$], [§1],
  [贝尔曼], [$V = (I - gamma P)^(-1) R$], [§4],
  [MC], [$V(s_t) arrow.l V(s_t) + alpha [G_t - V(s_t)]$], [§6],
  [TD(0)], [$V(s_t) arrow.l V(s_t) + alpha [r_t + gamma V(s_(t+1)) - V(s_t)]$], [§6],
  [SARSA], [$Q(s_t,a_t) arrow.l Q + alpha [r_t + gamma Q(s_(t+1),a_(t+1)) - Q]$], [§7],
  [Q-learning], [$Q(s_t,a_t) arrow.l Q + alpha [r_t + gamma "max"_(a') Q(s_(t+1),a') - Q]$], [§7],
  [策略迭代], [$pi'(s) = "arg max"_a Q^pi(s,a)$], [§8],
  [值迭代], [$V_(k+1)(s) = max_a [R(s,a) + gamma sum_(s') P(s'|s,a) V_k(s')]$], [§8],
  [DQN 目标], [$y_i = r_i + gamma (1 - d_i) "max"_(a') Q(s_i', a'; theta^-)$], [§9],
  [DQN 损失], [$L(theta) = frac(1, N) sum_i [y_i - Q(s_i,a_i;theta)]^2$（Huber 替代 MSE）], [§9],
  [策略梯度], [$theta arrow.l theta + alpha E_pi[G_t nabla_theta log pi_(theta)(tau)]$], [§10],
  [REINFORCE], [$theta arrow.l theta + alpha G_t nabla_theta log pi_(theta)(a_t | s_t)$], [§10],
  [Actor-Critic], [$theta arrow.l theta + alpha delta_t nabla_theta log pi$；$phi arrow.l phi + alpha delta_t nabla_phi V_(phi)$], [§12],
  [GAE], [$A_t^("GAE"(gamma, lambda)) = sum_l (gamma lambda)^l delta_(t+l)$], [§12],
  [PPO], [$E_t[min(rho_t A_t, "clip"(rho_t, 1 - epsilon_"clip", 1 + epsilon_"clip") A_t)]$], [§14],
  [模型学习], [$hat(s)_(t+1) = f_(theta)(s_t,a_t)$；残差 $hat(s)_(t+1) = f_0(s_t,a_t) + g_(theta)(s_t,a_t)$], [§15],
  [UCB / LCB], [$Q_t(a) ± c sqrt(frac("ln" t, N_t(a)))$], [§16],
  [Thompson], [$alpha arrow.l alpha + 1$（成功）, $beta arrow.l beta + 1$（失败）], [§16],
  [内在奖励], [$r_t = r_t^"ext" + beta r_t^"int"$；$r^"int" = frac(eta, sqrt(N + 1))$], [§17],
)

*最后提醒*：离散状态的手算（转移矩阵、$V$、$Q$ 表、贝尔曼迭代、SARSA / Q-learning 一步、ε-greedy 概率、UCB 打分、Beta 后验、内在奖励合成）几乎就是*计算题的全部来源*——每一条都请合上本表重算一遍。

]
