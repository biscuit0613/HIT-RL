// 强化学习实验报告（一）模板
// 字体对应原 Word 模板：中文正文为宋体，一级标题为黑体。
#set document(author: "", title: "强化学习实验报告（一）")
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

#let blue(body) = text(fill: rgb("0000FF"))[#body]
#let blue-par(body) = block(width: 100%)[
  #set text(fill: rgb("0000FF"))
  #h(0.78cm)
  #body
]
#let blue-h1(body) = block(above: 0pt, below: 0.8em)[
  #set text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 14pt, weight: "bold", fill: rgb("0000FF"))
  #h(0.78cm)
  #body
]
#let blue-h2(body) = block(above: 0pt, below: 0.55em)[
  #set text(size: 12pt, weight: "regular", fill: rgb("0000FF"))
  #h(0.78cm)
  #body
]
#let answer-line(width: 9.5cm) = box(width: width, baseline: 0pt)[#line(length: width, stroke: 0.5pt)]
#let blank-line() = {
  v(0.8em)
  line(length: 100%, stroke: 0.5pt)
  v(0.6em)
}

// 首页
#set page(margin: (top: 2.54cm, bottom: 2.54cm, left: 1.905cm, right: 1.905cm))
#let score-cell(body) = box(width: 100%, height: 1.2cm, align(center + horizon)[#body])
#table(
  columns: (1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
  inset: 0pt,
  stroke: 0.5pt,
  align: center + horizon,
  score-cell[*一*], score-cell[*二*], score-cell[*三*], score-cell[*四*], score-cell[*五*], score-cell[*六*], score-cell[*总成绩*],
  score-cell[], score-cell[], score-cell[], score-cell[], score-cell[], score-cell[], score-cell[],
)
#v(3.0cm)
#align(center)[
  #text(size: 20pt)[强化学习实验报告]\
  #v(0.45cm)
  #text(size: 18pt)[（一）]
]
#v(3.0cm)
#align(center)[
  #text[共 \_\_\_\_\_ 页]
  ]
#v(1.7cm)
#align(center)[
#table(
  columns: (2.8cm, 0.2cm, 1fr),
  inset: (x: 0pt, y: 0.13cm),
  stroke: none,
  align: center + horizon,
  [实验题目], [], [马尔可夫决策过程计算与分析 #h(0.2cm) #line(length: 8.2cm, stroke: 0.5pt)],
  [学院], [], [#line(length: 8.2cm, stroke: 0.5pt)],
  [专业], [], [#line(length: 8.2cm, stroke: 0.5pt)],
  [学号], [], [#line(length: 8.2cm, stroke: 0.5pt)],
  [姓名], [], [#line(length: 8.2cm, stroke: 0.5pt)],
  [], [], [],
  [实验时间], [], [#align(center)[年　月　日] #h(0.3cm) #line(length: 6.8cm, stroke: 0.5pt)],
  [实验报告\完成时间], [], [#align(center)[年　月　日] #h(0.3cm) #line(length: 6.8cm, stroke: 0.5pt)],
)
]
#pagebreak()

#align(center)[#text(size: 16pt, weight: "bold")[说明和要求]]

#v(1em)

#block[
  #set enum(spacing: 2.5em)
  #enum(
  [实验报告内容，及对实验相关问题的回答是考核环节“作业”部分成绩的依据。],
  [每次实验报告满分为 100 分，根据教学大纲要求，按 40% 折算计入总成绩。],
  [按规定时间提交实验报告，逾期不提交实验报告，该次“作业”成绩记 0 分。],
  [实验报告中涉及到计算公式，应使用公式编辑书写。],
  [实验报告中一级标题为四号黑体字（直体），二级及以下标题和正文内容为小四号宋体字（直体）。实验报告中文字行间距为 1.3 倍行间距，段前、段后间距 0 行。],
  [提交 pdf 文件，实验报告文件命名规则：学号-姓名-实验报告（一）-实验题目.pdf。发送邮箱：#link("mailto:egami@126.com")[#text("egami@126.com")]，邮件标题与实验报告文件名相同。],
  [保留模板中的蓝色文字。],
  [未按第 5 条和第 7 条要求撰写实验报告，总成绩减 10 分，未按第 6 要求命名实验报告文件或邮件标题，总成绩减 10 分。],
  )
]
#pagebreak()

#blue-h1[一、实验目的和内容（不计分）]

#v(0.8em)

#blue-h2[1.1 实验目的]

#v(0.8em)

#blue-par[
  用给定的转移矩阵和奖励，求贝尔曼方程的解（状态值函数）；以二维栅格为对象，构建一个完整的马尔可夫决策过程，解强化学习中状态、动作、状态转移、奖励、策略和价值之间的基本关系。包括理解马尔可夫决策过程的基本组成：理解马尔可夫性质；掌握如何将一个简单的决策问题抽象为马尔可夫决策过程；理解智能体与环境之间的交互过程；理解随机策略、确定性策略以及不同策略对累计回报的影响；掌握时序差分策略学习方法。
  ]
#v(1.5em)

#blue-h2[1.2 实验内容]

#v(0.8em)

#block[
  #set par(first-line-indent: 0.78cm)
  #blue-par[（1）状态转移如图 1 所示，各状态的奖励列于表 1 中。分别用解线性方程组方法和自举法计算状态值函数，并对精度和计算量进行分析。（折扣因子自定）]
]
#align(center)[#image("media/media/image1.png", width: 4in)]
#align(center)[#blue[图 1 状态转移图]]

#v(0.8em)

#align(center)[#blue[表 1 各状态的奖励]]
#table(
  columns: (1fr, 1fr, 1fr, 1fr, 1fr),
  stroke: 0.5pt,
  align: center + horizon,
  blue[状态], blue[S1], blue[S2], blue[S3], blue[S4],
  blue[奖励], blue[1], blue[5], blue[3], blue[2],
)
#v(0.45em)

#block[
  #blue-par[（2）二维栅格如图 2 所示。其中 B 为起点，T 为目标位置，O 为障碍物，D 为危险位置。
  ]
  #blue[\ 起点和空白区域为可通行区域。]
  #blue-par[动作：智能体每次智能向上、下、左、右移动一个格。]
  #blue-par[奖励，自行设置奖励，到达目标的奖励 > 正常移动的奖励 > 进入障碍物区域的奖励或到达边界的奖励 > 进入危险区域的奖励。]
  #blue-par[折扣因子，自定。]
]

#block(width: 100%, breakable: false)[
  #align(center)[
    #table(
      columns: (3.4cm, 3.4cm, 3.4cm, 3.4cm, 3.4cm),
      stroke: 0.5pt, align: center + horizon,
      box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[B]]), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm),
      box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[O]]), box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[O]]), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm),
      box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm),
      box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[O]]), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[D]]),
      box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[O]]), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm), box(width: 100%, height: 1.6cm, align(center + horizon)[#blue[T]]),
    )
    #v(-0.5em)
    #blue[图 2  5×5 栅格和标识]
  ]
]
#v(0.45em)

#block[
  #blue-par[随机策略实验，智能体在任意一个可通行区域，采用上、下、左、右运动的概率相同，均为 0.25。从 B 开始，执行 100 次。每次最大执行时间步不大于 1000 步。记录：\
  ]
  #blue-par[到达 T 的次数（成功率）；\
  ]
  #blue-par[每次运动的步数；\
  ]
  #blue-par[每次累计奖励；\
  ]
  #blue-par[每次发生与边界碰撞的次数，与 O 碰撞的次数，进入 D 的次数；]
  #blue-par[画出 n 条到达 T 的轨迹（n 自定）。]
]
#pagebreak()

#block[
  #blue-par[a  使用时序差分法计算动作值函数，从 B 开始，执行 100 次，每次最大执行时间步自定。记录：]
  #blue-par[到达 T 的次数（成功率）；]
  #blue-par[每次运动的步数；]
  #blue-par[每次累计奖励；]
  #blue-par[每次发生与边界碰撞的次数，与 O 碰撞的次数，进入 D 的次数；]
  #blue-par[画出 n 条到达 T 的轨迹（n 自定）。]
]

#blue-par[*分析：*]

  #blue-par[改变折扣因子对成功率的影响；]
  #blue-par[各个位置（状态）的价值；]
  #blue-par[改变奖励对成功率的影响；]


#blue-par[b *综合分析*]

  #blue-par[对比分析随机策略实验和基于动作值函数的实验结果；]
  #blue-par[分别改变一次起点位置，改变一个障碍物的位置，增加或减少一个障碍物，使用已经获得的策略，分别进行 100 次试验，记录成功率，并分析。]

= 二、原理和方法（20 分）

#blue[*此部分写实验设计的原理和方法，以及方法的基本思想，其中原理 5 分，方法和方法的思想 10 分。*]
#blank-line()

= 三、实验环境和条件（10 分）

#blue[*此部分写实验使用的软硬件环境和使用的工具，给出软硬件环境的主要技术参数，使用的工具的简介、特点以及在实验中的作用。*]
#blank-line()

= 四、实验流程设计（25 分）

#blue[*按步骤给出实验的流程。（可使用文字、流程图、算法伪代码，不要粘贴代码）*]
#blank-line()


= 五、实验结果和分析（35 分）

#blue[*给出实验结果和评价指标，并对实验结果数据进行分析，其中实验结果 10 分，评价指标 5 分，实验结果数据分析 15 分。*]
#blank-line()

= 六、问题、措施和结论（10 分）

#blue[*在实验中遇到哪些问题，采取哪些措施解决问题。给出实验结论。*]
#blank-line()
