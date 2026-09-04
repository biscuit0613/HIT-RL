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

from __future__ import annotations

import numpy as np


STATES = ("S1", "S2", "S3", "S4")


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
            [0.1, 0.2, 0.0, 0.7],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.3, 0.2, 0.5],
        ],
        dtype=float,
    )


def rewards() -> np.ndarray:
    """返回按 S1, S2, S3, S4 顺序排列的状态奖励向量 r。

    r[i] = R(S_i)，即每进入一次状态 S_i 立即获得的奖励。数据与 README 中
    的奖励表一致：S1=1, S2=5, S3=3, S4=2。
    """
    return np.array([1.0, 5.0, 3.0, 2.0])




def solve_linear(gamma: float) -> np.ndarray:
    """方法一：解线性方程组，精确求解 V = r + γ P V。

    推导：把 Bellman 方程移项即可化为标准线性方程组
    V - γ P V = r  ⟹  (I - γ P) V = r  ⟹  V = (I - γ P)^{-1} r
    因为 0 ≤ γ < 1 且 P 是随机矩阵，(I - γ P) 一定可逆，故解存在且唯一。
    numpy.linalg.solve 内部用数值线性代数（LU 分解等）直接求解，不涉及迭代，
    结果只受浮点舍入误差影响，可作为对照迭代法的「真值」。
    """
    _validate_gamma(gamma)
    matrix = transition_matrix()
    # 单位阵 I 减去 γP，再解 (I - γP) V = r
    return np.linalg.solve(np.eye(len(STATES)) - gamma * matrix, rewards())


def solve_iterative(
    gamma: float,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 100_000,
) -> tuple[np.ndarray, int]:
    """方法二：同步贝尔曼备份（自举法）迭代求解 V。

    从初始猜测 V_0 = 0 出发，反复执行同一条更新规则

        V_{k+1} = r + γ P V_k

    直到相邻两次结果的最大绝对变化量小于 tolerance。返回 (值向量, 迭代次数)。

    收敛原因：贝尔曼算子 T(V) = r + γ P V 是收缩映射（contraction），收缩系数为
    γ < 1，由 Banach 不动点定理可知迭代以几何速度收敛到唯一不动点 V*。迭代次数
    反映了「自举」逼近真值所需的步数，可用于和线性方法对比计算量。
    """
    _validate_gamma(gamma)
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    matrix = transition_matrix()
    reward = rewards()
    values = np.zeros(len(STATES), dtype=float)  # 初始值  初始 V = [0, 0, 0, 0]  
    """
    V(S1) = 1 + γ·[0.1·V1 + 0.2·V2 + 0.0·V3 + 0.7·V4]                                           
    V(S2) = 5 + γ·[1.0·V1 + 0.0·V2 + 0.0·V3 + 0.0·V4]                                           
    V(S3) = 3 + γ·[0.0·V1 + 1.0·V2 + 0.0·V3 + 0.0·V4]                                           
    V(S4) = 2 + γ·[0.0·V1 + 0.3·V2 + 0.2·V3 + 0.5·V4]

    等效于矩阵乘法
    """

    for iteration in range(1, max_iterations + 1):
        updated = reward + gamma * matrix @ values  # 一次贝尔曼备份
        # 用无穷范数（各分量最大绝对误差）判断是否收敛
        if np.max(np.abs(updated - values)) < tolerance:
            return updated, iteration
        values = updated
    raise RuntimeError("iterative Bellman evaluation did not converge")


def _validate_gamma(gamma: float) -> None:
    """校验折扣因子 γ 必须落在 [0, 1) 区间。

    这是两种方法共同的数学前提：γ ≥ 1 时贝尔曼算子不再收缩，迭代法可能发散；
    同时 (I - γ P) 也可能奇异，线性方程组法失效。
    """
    if not 0 <= gamma < 1:
        raise ValueError("gamma must satisfy 0 <= gamma < 1")


if __name__ == "__main__":
    gamma = 0.9
    exact = solve_linear(gamma)
    iterative, iterations = solve_iterative(gamma)
    print(f"gamma={gamma}")
    for state, value in zip(STATES, exact):
        print(f"{state}: {value:.10f}")
    print(f"iterations={iterations}, max_error={np.max(np.abs(exact - iterative)):.3e}")
