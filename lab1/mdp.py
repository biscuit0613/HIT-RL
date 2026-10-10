"""四状态马尔可夫奖励过程（MRP）——强化学习实验（一）任务 1。

本模块实现 README 中「四状态 MDP 的值函数计算」任务：给定状态转移矩阵 P 和
状态奖励向量 r，用两种方法求解状态值函数 V 所满足的 Bellman 期望方程

    V = r + γ P V

其中 γ 为折扣因子。两种方法分别是：

- solve_linear    —— 解线性方程组，得到精确（数值意义上）解；
- solve_iterative —— 迭代做贝尔曼备份（自举法），观察收敛过程。

学习要点（对应报告「原理和方法」章节）：

- 马尔可夫性质：下一状态只由当前状态决定，与历史路径无关，因此一个转移矩阵
  P 和奖励向量 r 就完整刻画了系统。
- 状态值函数 V(s)：从状态 s 出发，长期累计折扣奖励的期望值。
- 折扣因子 γ：γ∈[0,1)。γ 越接近 1，越看重远期回报；越接近 0，越只看眼前。
"""

# 允许类型标注使用现代写法并推迟求值，不产生运行时开销
from __future__ import annotations

import numpy as np  # 数值计算库：矩阵、线性方程组、范数


STATES = ("S1", "S2", "S3", "S4")  # 状态名，顺序与矩阵行列、奖励向量的下标一一对应


def transition_matrix() -> np.ndarray:
    """返回按 S1, S2, S3, S4 顺序排列的状态转移矩阵 P。

    P[i, j] = P(S_{t+1}=S_j | S_t=S_i)，即从行状态 i 一步转到列状态 j的概率。
    每一行都是一个条件概率分布，因此每行之和恒等于 1（称随机矩阵 / stochastic
    matrix）。数据取自 README 中图 1 的非零转移概率。
            S1    S2    S3    S4   ← 下一状态（列）
    S1   [ 0.1   0.2   0.0   0.7 ]
    S2   [ 1.0   0.0   0.0   0.0 ]
    S3   [ 0.0   1.0   0.0   0.0 ]
    S4   [ 0.0   0.3   0.2   0.5 ]
    ↑
    当前状态（行）
    """
    return np.array(
        [
            # 每行是"当前状态 → 下一状态"的概率分布，行和为 1
            [0.1, 0.2, 0.0, 0.7],  # S1：10% 留在 S1，20% 去 S2，70% 去 S4
            [1.0, 0.0, 0.0, 0.0],  # S2：确定性地转到 S1
            [0.0, 1.0, 0.0, 0.0],  # S3：确定性地转到 S2
            [0.0, 0.3, 0.2, 0.5],  # S4：30% 去 S2，20% 去 S3，50% 留在 S4
        ],
        dtype=float,  # 显式声明浮点，避免出现整数数组
    )


def rewards() -> np.ndarray:
    """返回按 S1, S2, S3, S4 顺序排列的状态奖励向量 r。

    r[i] = R(S_i)，即每进入一次状态 S_i 立即获得的奖励。数据与 README 中
    的奖励表一致：S1=1, S2=5, S3=3, S4=2。
    """
    return np.array([1.0, 5.0, 3.0, 2.0])  # 下标 i 对应 STATES[i] 的即时奖励


def solve_linear(gamma: float) -> np.ndarray:
    """方法一：解线性方程组，精确求解 V = r + γ P V。

    推导：把 Bellman 方程移项即可化为标准线性方程组
    V - γ P V = r  ⟹  (I - γ P) V = r  ⟹  V = (I - γ P)^{-1} r
    因为 0 ≤ γ < 1 且 P 是随机矩阵，(I - γ P) 一定可逆，故解存在且唯一。
    numpy.linalg.solve 内部用数值线性代数（LU 分解等）直接求解，不涉及迭代，
    结果只受浮点舍入误差影响，可作为对照迭代法的「真值」。
    """
    _validate_gamma(gamma)  # 先校验 γ ∈ [0,1)，不满足立即抛异常
    matrix = transition_matrix()  # 取出 4×4 状态转移矩阵 P
    # 单位阵 I 减去 γP，再解 (I − γP) V = r；np.eye(n) 生成 n×n 单位矩阵
    return np.linalg.solve(np.eye(len(STATES)) - gamma * matrix, rewards())


def solve_iterative(
    gamma: float,
    *,
    tolerance: float = 1e-10,  # 收敛阈值：相邻两次最大变化量小于它即停止
    max_iterations: int = 100_000,  # 迭代上限（防死循环；正常几百次就收敛）
) -> tuple[np.ndarray, int]:
    """方法二：同步贝尔曼备份（自举法）迭代求解 V。

    从初始猜测 V_0 = 0 出发，反复执行同一条更新规则

        V_{k+1} = r + γ P V_k

    直到相邻两次结果的最大绝对变化量小于 tolerance。返回 (值向量, 迭代次数)。

    收敛原因：贝尔曼算子 T(V) = r + γ P V 是收缩映射（contraction），收缩系数为
    γ < 1，由 Banach 不动点定理可知迭代以几何速度收敛到唯一不动点 V*。迭代次数
    反映了「自举」逼近真值所需的步数，可用于和线性方法对比计算量。
    """
    _validate_gamma(gamma)  # 与线性法相同的前提校验
    if tolerance <= 0:  # 容差必须为正，否则收敛判据没有意义
        raise ValueError("tolerance must be positive")
    if max_iterations <= 0:  # 迭代上限必须为正
        raise ValueError("max_iterations must be positive")

    matrix = transition_matrix()  # 转移矩阵 P
    reward = rewards()  # 奖励向量 r
    values = np.zeros(len(STATES), dtype=float)  # 初始值  初始 V = [0, 0, 0, 0]

    # 对每个状态展开写出的贝尔曼方程（与矩阵形式 V = r + γPV 等价）：
    """
    V(S1) = 1 + γ·[0.1·V1 + 0.2·V2 + 0.0·V3 + 0.7·V4]
    V(S2) = 5 + γ·[1.0·V1 + 0.0·V2 + 0.0·V3 + 0.0·V4]
    V(S3) = 3 + γ·[0.0·V1 + 1.0·V2 + 0.0·V3 + 0.0·V4]
    V(S4) = 2 + γ·[0.0·V1 + 0.3·V2 + 0.2·V3 + 0.5·V4]

    等效于矩阵乘法
    """

    for iteration in range(1, max_iterations + 1):  # 迭代编号从 1 开始计数
        updated = reward + gamma * matrix @ values  # 一次贝尔曼备份
        # 用无穷范数（各分量最大绝对误差）判断是否收敛
        if np.max(np.abs(updated - values)) < tolerance:
            return updated, iteration  # 已收敛：返回最新值向量+迭代次数
        values = updated  # 未收敛：新值作为下一轮起点（同步/雅可比式备份）
    raise RuntimeError("iterative Bellman evaluation did not converge")  # 超上限仍未收敛


def _validate_gamma(gamma: float) -> None:
    """校验折扣因子 γ 必须落在 [0, 1) 区间。

    这是两种方法共同的数学前提：γ ≥ 1 时贝尔曼算子不再收缩，迭代法可能发散；
    同时 (I - γ P) 也可能奇异，线性方程组法失效。
    """
    if not 0 <= gamma < 1:  # 只接受 [0,1) 范围内的 γ
        raise ValueError("gamma must satisfy 0 <= gamma < 1")


if __name__ == "__main__":  # 直接运行本文件（uv run python mdp.py）时执行演示
    gamma = 0.9  # 折扣因子（自选；报告中的默认取值）
    exact = solve_linear(gamma)  # 线性方程组法：数值精确解
    iterative, iterations = solve_iterative(gamma)  # 自举迭代法：解+迭代次数
    print(f"gamma={gamma}")  # 打印设置
    for state, value in zip(STATES, exact):  # 逐状态打印精确解 V(S_i)
        print(f"{state}: {value:.10f}")
    # 对照两种方法：打印迭代次数与最大误差（应为 1e-10 量级，由容差决定）
    print(f"iterations={iterations}, max_error={np.max(np.abs(exact - iterative)):.3e}")
