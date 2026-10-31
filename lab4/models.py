"""两种状态转移模型的神经网络结构（lab4）。

实验一：直接模型 f_θ(s_t, u_t) → ŝ_{t+1}
    最直觉的做法：网络直接输出下一时刻的绝对状态 (x̂', v̂')。

实验二：增量模型 g_θ(s_t, u_t) → ŝ_{t+1} − s_t
    网络只预测"状态的变化量" Δs = (x' − x, v' − v)，预测下一状态时
    再把它加回当前状态：ŝ_{t+1} = s_t + g_θ(s_t, u_t)。
    对应损失函数即 ‖g_θ(s_t, u_t)‖²₂（对真实增量回归的 MSE）。

两者参数量完全相同，唯一区别是回归目标（绝对量 vs 增量），因此对比
结果干净地归因于"模型结构"而非"网络容量"。这正是本实验要演示的核心：
真实一步变化量很小（Δx ≈ v·dt 量级 0.1~0.5，Δv 量级 0.01~0.4），而状态
绝对值可达 ±5。直接模型要用大部分输出精度去"复述输入"（x' ≈ x），
增量模型把这部分白送给了恒等映射，网络只需学习微小的变化量——这就是
实际机器人和基于模型的强化学习普遍采用增量（残差）状态模型的原因。

归一化张量 x_std / y_std 由训练器注入为普通属性，一步预测的统一实现
（含 delta 的残差合成）在 train.predict_with 中，模型类本身保持干净。
"""

from __future__ import annotations

import torch.nn as nn


def build_mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    """两层全连接主干：in → hidden → hidden → out，隐藏层 ReLU。

    选用 ReLU 而非 tanh：本实验要对比的是"预测目标的结构"（绝对量 vs
    增量），激活函数是次要因素，ReLU 梯度不饱和、训练更快，减少干扰。
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class DirectModel(nn.Module):
    """实验一：f_θ(s_t, u_t) 直接预测下一状态（标准化空间内回归绝对量）。"""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = build_mlp(3, 2, hidden)

    def forward(self, z_scaled):
        return self.net(z_scaled)


class DeltaModel(nn.Module):
    """实验二：g_θ(s_t, u_t) 预测状态增量（标准化空间内回归 Δs）。

    下一状态由 ŝ_{t+1} = s_t + g_θ(s_t, u_t) 残差合成，合成逻辑统一
    放在 train.predict_with，保证训练监控/测试/滚动三条评估路径一致。
    """

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = build_mlp(3, 2, hidden)

    def forward(self, z_scaled):
        return self.net(z_scaled)


def count_parameters(model: nn.Module) -> int:
    """可训练参数量，用于确认两种模型容量严格一致。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
