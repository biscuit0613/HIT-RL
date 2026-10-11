// 强化学习实验报告（二）：用 DQN 实现 CartPole 倒立摆控制
// 字体对应原 Word 模板：中文正文为宋体，一级标题为黑体。
// 模板中的蓝色文字按要求原样保留（说明和要求 第 7 条）。
#set document(author: "", title: "强化学习实验报告（二）")
#set page(
  paper: "a4",
  margin: (top: 2.54cm, bottom: 2.54cm, left: 1.905cm, right: 1.905cm),
  numbering: none,
  footer: context { align(center)[#counter(page).display("1")] },
)
#set text(font: ("Noto Serif CJK SC", "Noto Serif", "Liberation Serif"), size: 12pt, lang: "zh")
#set par(justify: true, leading: 1.1em, spacing: 1.5em, first-line-indent: 0.78cm)
#set enum(indent: 1.8em, body-indent: 0.5em, spacing: 0.35em)
#set list(indent: 1.8em, body-indent: 0.5em, spacing: 0.45em)

#show heading.where(level: 1): it => {
  text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 14pt, weight: "bold")[#it.body]
  v(0.35em)
}
#show heading.where(level: 2): it => {
  text(size: 12pt, weight: "regular")[#it.body]
  v(0.2em)
}

#let BLUE = rgb("0000FF")
#let blue(body) = text(fill: BLUE)[#body]
#let blue-par(body) = block(width: 100%)[
  #set text(fill: BLUE)
  #h(0.78cm)
  #body
]
// 模板中二～六节的提示文字为蓝色斜体
#let blue-it-par(body) = block(width: 100%)[
  #set text(fill: BLUE, style: "italic")
  #h(0.78cm)
  #body
]
#let blue-it(body) = text(fill: BLUE, style: "italic")[#body]
#let blue-h1(body) = block(above: 0pt, below: 0.8em)[
  #set text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 14pt, weight: "bold", fill: BLUE)
  #body
]
#let blue-h2(body) = block(above: 0pt, below: 0.55em)[
  #set text(size: 12pt, weight: "regular", fill: BLUE)
  #h(0.78cm)
  #body
]
#let blank-line() = {
  v(0.8em)
  line(length: 100%, stroke: 0.5pt)
  v(0.6em)
}

// ============================ 首页 ============================
#let score-cell(body) = box(width: 100%, height: 1.2cm, align(center + horizon)[#body])
#table(
  columns: (1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
  inset: 0pt,
  stroke: 0.5pt,
  align: center + horizon,
  score-cell[#text(fill: rgb("A6A6A6"))[*一*]], score-cell[*二*], score-cell[*三*], score-cell[*四*], score-cell[*五*], score-cell[*六*], score-cell[*总成绩*],
  score-cell[], score-cell[], score-cell[], score-cell[], score-cell[], score-cell[], score-cell[],
)
#v(3.0cm)
#align(center)[
  #text(size: 20pt)[强化学习实验报告]\
  #v(0.45cm)
  #text(size: 18pt)[（二）]
]
#v(2.0cm)
#align(center)[
  #text[共 \_\_\_\_\_ 页]
]
#v(1.2cm)
// 标签在字段宽度内分散对齐；填写项为带下划线的空位（内容居中压在线上）
#let fld(body) = box(width: 100%)[#body]
#let uline(body) = box(
  width: 100%,
  stroke: (bottom: 0.5pt),
  inset: (bottom: 4pt),
)[#align(center)[#body]]
#align(center)[
  #block(width: 13.4cm)[
    #table(
      columns: (2.6cm, 0.5cm, 10.3cm),
      inset: (x: 0pt, y: 0.36cm),
      stroke: none,
      align: horizon,
      fld[实#h(1fr)验#h(1fr)题#h(1fr)目], [], uline[用 DQN 实现 CartPole 倒立摆控制],
      fld[学#h(1fr)院], [], uline[],
      fld[专#h(1fr)业], [], uline[],
      fld[学#h(1fr)号], [], uline[],
      fld[姓#h(1fr)名], [], uline[],
      [], [], [],
      fld[实验时间], [], uline[年　月　日],
      fld[实验报告], [], [],
      fld[完成时间], [], uline[年　月　日],
    )
  ]
]
#pagebreak()

// ======================== 说明和要求 ========================
#align(center)[#text(size: 16pt, weight: "bold")[说明和要求]]

#v(1em)

#block[
  #set enum(spacing: 2.5em)
  #enum(
    [实验报告内容，及对实验相关问题的回答是考核环节“作业”部分成绩的依据。],
    [每次实验报告满分为 100 分，根据教学大纲要求，按 40% 折算计入总成绩。],
    [按规定时间提交实验报告，逾期不提交实验报告，该次“作业”成绩记 0 分。],
    [实验报告中涉及到计算公式，应使用公式编辑书写。],
    [实验报告中一级标题为四号黑体字（直体），二级及以下标题和正文内容为小四号宋体字（直体）。实验报告中文字行间距为 1.3 倍行间距，段前，段后间距 0 行。],
    [提交 pdf 文件，实验报告文件命名规则：学号-姓名-实验报告（一）-实验题目.pdf。发送邮箱：#link("mailto:egami@126.com")[#text("egami@126.com")]　邮件标题与实验报告文件名相同。],
    [保留模板中的蓝色文字。],
    [未按第 5 条和第 7 条要求撰写实验报告，总成绩减 10 分，未按第 6 要求命名实验报告文件或邮件标题，总成绩减 10 分。],
  )
]
#pagebreak()

// ==================== 一、实验目的和内容 ====================
#blue-h1[一、实验目的和内容（不计分）]

#v(0.8em)

#blue-h2[1.1 实验目的]

#v(0.4em)

#blue-par[
  本实验以 CartPole 倒立摆系统为对象，采用深度 Q 网络 DQN 学习小车的左右控制策略，使摆杆在有限轨道范围内尽可能长时间保持竖直平衡。通过本实验，达到以下学习目标：
]

#block[
  #blue-par[(1) 理解连续状态空间下 Q-Learning 的局限性；]
  #blue-par[(2) 掌握 DQN 的网络输入与输出；]
  #blue-par[(3) 掌握 DQN 的基本组成；]
  #blue-par[(4) 掌握 DQN 训练数据分析方法；]
  #blue-par[(5) 理解 DQN 稳定训练机制。]
]

#v(0.8em)

#blue-h2[1.2 实验内容]

#v(0.4em)

#blue-par[
  CartPole 系统具有连续状态空间和离散动作空间。智能体能够观测小车位置、小车速度、摆杆角度和摆杆角速度，并通过选择向左或向右施加作用力控制系统运动。实验利用深度神经网络近似动作价值函数。，引入经验回放、目标网络和 ε-greedy 探索机制，实现完整的 DQN 训练过程。
]

// ====================== 二、原理和方法 ======================
= 二、原理和方法（20 分）

#blue-it-par[此部分写实验设计的原理和方法，以及方法的基本思想，其中原理 5 分，方法和方法的思想 10 分。]

#blue-it-par[定义状态空间，动作空间，瞬时奖励，终止条件。]

#blue-it-par[DQN 基本原理]

#blue-it-par[DQN 的结构]

#blue-it-par[动作选择方法]

#blue-it-par[经验回放]

#blue-it-par[目标网路]

#blue-it-par[DQN 损失和网络训练]

#blank-line()

// =================== 三、实验环境和条件 ===================
= 三、实验环境和条件（10 分）

#blue-it-par[此部分写实验使用的软硬件环境和使用的工具，给出软硬件环境的主要技术参数，使用的工具的简介，特点以及在实验中的作用。]

#blank-line()

// ==================== 四、实验流程设计 ====================
= 四、实验流程设计（25 分）

#blue-it-par[按步骤给出实验的流程。（可使用文字、流程图、算法伪代码，不要粘贴代码）]

#blank-line()

// =================== 五、实验结果和分析 ===================
= 五、实验结果和分析（35 分）

#blue-it-par[给出实验结果和评价指标，并对实验结果数据进行分析，其中实验结果 10 分，评价指标 5 分，实验结果数据分析 15 分。]

#v(0.8em)

#let param-cell(body) = text(weight: "bold", style: "italic")[#body]
#table(
  columns: (1fr, 1fr),
  stroke: 0.5pt,
  inset: (x: 0.3cm, y: 0.22cm),
  align: left + horizon,
  param-cell[参数], param-cell[值],
  param-cell[Episode 数], [],
  param-cell[每个 Episode 最大步数], [],
  param-cell[折扣因子 γ], [],
  param-cell[学习率], [],
  param-cell[Replay Buffer 容量], [],
  param-cell[Warm-up 数量], [],
  param-cell[Mini-batch 大小], [],
  param-cell[Target Network 更新周期], [],
  param-cell[初始 ε], [],
  param-cell[最小 ε], [],
  param-cell[ε 衰减系数], [],
  param-cell[第一隐藏层], [],
  param-cell[第二隐藏层], [],
  param-cell[输出层], [],
)

#v(0.8em)

#blue-it-par[数据和分析（不限于）]

#blue-it-par[Episode Return 曲线]

#blue-it-par[Episode Length 曲线]

#blue-it-par[Loss 曲线]

#blue-it-par[Exploration 曲线]

#blue-it-par[... ...]

#blank-line()

// ================= 六、问题、措施和结论 =================
= 六、问题、措施和结论（10 分）

#blue-it-par[在实验中遇到哪些问题，采取哪些措施解决问题。给出实验结论。]

#blank-line()
