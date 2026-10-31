"""一维小车真实动力学环境与实验数据生成（lab4）。

物理模型（连续时间）
--------------------
小车只能沿直线运动，状态 s = (x, v) 分别为位置与速度，控制输入 u 为施加
在小车上的加速度（模板中 a_t = u_t，质量按 m = 1 归一）。为使模型稍微具有
非线性，真实动力学带两项阻力：

    dx = v
    dv = u - c·v - q·v·|v|

其中 c 为线性阻尼系数、q 为非线性阻力系数。注意 v·|v| 是保持符号的平方阻力
（顺风减速、逆风也减速），它在 v = 0 处不可导，正是"稍微具有非线性"的来源。

离散化（简单欧拉，采样周期 dt = 0.1 s）
---------------------------------------
    v_{t+1} = v_t + dt·(u_t - c·v_t - q·v_t·|v_t|)
    x_{t+1} = x_t + v_t·dt + 0.5·dt²·(u_t - c·v_t - q·v_t·|v_t|)

数据分布（模板规定）
--------------------
    初始状态  x_t ~ U(-5, 5)，v_t ~ U(-2, 2)
    控制输入  u_t ~ U(-1, 1)
    样本      (s_t, u_t, s_{t+1})，整体划分为 70% 训练 / 15% 验证 / 15% 测试
"""

from __future__ import annotations

import numpy as np

# ---------------- 真实系统参数（模板给定，全部实验统一使用） ----------------
MASS = 1.0          # 小车质量 m（模板公式以 a = u/m 归一，这里显式保留以便扩展）
C_LINEAR = 0.1      # 线性阻尼系数 c
Q_NONLINEAR = 0.02  # 非线性阻力系数 q
DT = 0.1            # 采样周期（秒）

# 数据生成用的均匀分布区间
X_RANGE = (-5.0, 5.0)   # 初始位置范围
V_RANGE = (-2.0, 2.0)   # 初始速度范围
U_RANGE = (-1.0, 1.0)   # 控制输入范围

# 数据集划分比例（模板：70% 训练集，15% 验证，15% 测试）
SPLIT_RATIOS = (0.70, 0.15, 0.15)


def step(x, v, u):
    """按真实动力学走一步（简单欧拉离散化）。

    参数均为 numpy 广播兼容的数组：x/v/u 形状相同，返回下一步的 (x', v')。
    这个函数同时充当：
    - 数据生成器；
    - 多步滚动预测时"真实环境"的仿真器；
    - 解析模型基线（它知道式子本身，误差只来自离散化截断，可作为误差下界）。
    """
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)

    # 加速度：控制项减去线性阻尼与保持符号的平方阻力
    a = (u - C_LINEAR * v - Q_NONLINEAR * v * np.abs(v)) / MASS
    v_next = v + DT * a
    x_next = x + v * DT + 0.5 * DT * DT * a
    return x_next, v_next


def generate_dataset(n_samples: int, seed: int):
    """生成 n_samples 条 (s_t, u_t, s_{t+1}) 转移数据。

    返回形状为 (n, 3) 的输入 Z = [x, v, u] 与 (n, 2) 的目标 S' = [x', v']。
    使用 default_rng(seed)
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(*X_RANGE, size=n_samples)
    v = rng.uniform(*V_RANGE, size=n_samples)
    u = rng.uniform(*U_RANGE, size=n_samples)
    x_next, v_next = step(x, v, u)

    z = np.stack([x, v, u], axis=1)            # 模型输入 (n, 3)
    s_next = np.stack([x_next, v_next], axis=1)  # 下一状态 (n, 2)
    return z, s_next


def split_dataset(z, s_next, ratios=SPLIT_RATIOS, seed=0):
    """把数据集随机打乱后按比例切成 训练 / 验证 / 测试 三块。
    """
    n = z.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    z, s_next = z[perm], s_next[perm]

    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return (
        (z[:n_train], s_next[:n_train]),
        (z[n_train:n_train + n_val], s_next[n_train:n_train + n_val]),
        (z[n_train + n_val:], s_next[n_train + n_val:]),
    )


def rollout_true(x0, v0, us):
    """真实环境从 (x0, v0) 出发，依次执行动作序列 us，返回 (H+1, 2) 状态轨迹。

    第 0 行是初始状态本身，因此返回值比动作数多一行，便于与模型滚动预测
    ŝ_1..ŝ_H 逐对齐比较。
    """
    traj = np.empty((len(us) + 1, 2), dtype=np.float64)
    x, v = float(x0), float(v0)
    traj[0] = (x, v)
    for t, u in enumerate(us, start=1):
        x, v = step(x, v, u)
        traj[t] = (x, v)
    return traj
