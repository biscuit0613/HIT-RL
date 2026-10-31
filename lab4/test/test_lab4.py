"""lab4 核心正确性测试：uv run pytest test/ -q

覆盖三类最容易出错、且一旦出错整个报告结论都失效的点：
  1. 真实动力学离散式与模板一致（手算对照）；
  2. 增量模型的残差合成与损失定义（ŝ' = s + g，损失 ‖g‖²）；
  3. 数据划分比例与可复现性。
"""

import numpy as np
import torch

import car_env
from train import DEFAULTS, make_data, predict_with, train_one
from models import DeltaModel, DirectModel, count_parameters


def test_step_matches_template_hand_computation():
    """模板离散式：v' = v + Δt(u − cv − qv|v|)，x' = x + vΔt + ½Δt²(u − cv − qv|v|)。"""
    x, v, u = 1.0, 2.0, 0.5
    a = u - car_env.C_LINEAR * v - car_env.Q_NONLINEAR * v * abs(v)
    x_next, v_next = car_env.step(x, v, u)
    assert np.isclose(v_next, v + car_env.DT * a)
    assert np.isclose(x_next, x + v * car_env.DT + 0.5 * car_env.DT ** 2 * a)


def test_step_drag_always_decelerates():
    """阻力项 v|v| 保持符号：无控制时速度应向 0 收敛，且不振荡。"""
    for v0 in (2.0, -2.0):
        v = v0
        for _ in range(200):
            _, v = car_env.step(0.0, v, 0.0)
        assert abs(v) < abs(v0)
        assert v * v0 >= 0 or abs(v) < 1e-3  # 不越过 0 变成反向振荡


def test_rollout_true_length_and_anchor():
    traj = car_env.rollout_true(0.0, 1.0, np.zeros(10))
    assert traj.shape == (11, 2)
    assert np.allclose(traj[0], (0.0, 1.0))          # 第 0 行是初始状态
    assert np.isclose(traj[1, 1], 1.0 + car_env.DT * (0 - 0.1 - 0.02))  # 一步对照


def test_split_ratios():
    z, s = car_env.generate_dataset(1000, seed=0)
    (ztr, _), (zva, _), (zte, _) = car_env.split_dataset(z, s)
    assert (ztr.shape[0], zva.shape[0], zte.shape[0]) == (700, 150, 150)
    # 洗牌后三块互不重叠：合并回去恰好是原集合
    assert np.isclose(np.sort(np.concatenate([ztr[:, 0], zva[:, 0], zte[:, 0]])),
                      np.sort(z[:, 0])).all()


def test_models_same_capacity():
    assert count_parameters(DirectModel(64)) == count_parameters(DeltaModel(64))


def test_delta_identity_training_is_exact():
    """构造 g≡Δs_true 的检验：用解析增量做"模型"，残差合成必须逐位还原 s'。

    predict_with 是训练/评估/绘图共用的一步预测入口，此测试锁定
    delta 分支的合成公式 ŝ' = s + g(z/σx)·σΔ 在 σ=1 时与定义一致。
    """
    m = DeltaModel(8)
    m.x_std, m.y_std = torch.ones(3), torch.ones(2)
    z = torch.tensor([[1.0, 2.0, 0.5], [-3.0, -1.0, 0.2]])
    # 用真实动力学当"网络"：g(z) = s' − s
    xn, vn = car_env.step(z[:, 0].numpy(), z[:, 1].numpy(), z[:, 2].numpy())
    true_next = torch.tensor(np.stack([xn, vn], axis=1), dtype=torch.float32)
    # monkeypatch forward 直接返回真增量
    m.forward = lambda zz, tn=true_next, z0=z: tn - z0[:, :2]
    pred = predict_with(m, z, "delta")
    assert torch.allclose(pred, true_next, atol=1e-6)


def test_train_one_smoke_and_delta_beats_direct():
    """小规模冒烟：同数据同容量下，增量结构的一步 RMSE 应显著更低。

    这是报告核心结论的最小可复现版本（3000 样本、60 epoch、hidden=64），
    结论方向与基线一致；断言放宽为"低 3 倍以上"，避免随机性导致的脆弱。
    """
    kw = dict(n_data=3_000, hidden=64, epochs=60, horizon=20, n_rollout=100)
    d = train_one("direct", seed=0, **kw)
    g = train_one("delta", seed=0, **kw)
    assert d["one_step"]["rmse_x"] > 3 * g["one_step"]["rmse_x"]
    assert g["one_step"]["r2_vs_identity_x"] > 0.99
    assert len(g["rollout"]["rmse_x_per_step"]) == 21  # H+1 个点


def test_rollout_starts_at_zero_error():
    kw = dict(n_data=2_000, hidden=32, epochs=5, horizon=10, n_rollout=50)
    r = train_one("delta", seed=1, **kw)
    assert r["rollout"]["rmse_x_per_step"][0] < 1e-5   # ŝ_0 = s_0 给定（float32 舍入级）
