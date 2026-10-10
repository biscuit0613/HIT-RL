import numpy as np
import pytest

from mdp import solve_iterative, solve_linear, transition_matrix


def test_transition_matrix_matches_material():
    """转移矩阵必须与实验材料一致，且是合法的随机矩阵（每行和为 1）。"""
    matrix = transition_matrix()
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
    np.testing.assert_allclose(matrix[0], [0.1, 0.2, 0.0, 0.7])
    np.testing.assert_allclose(matrix[3], [0.0, 0.3, 0.2, 0.5])


def test_iterative_solution_matches_linear_solution():
    """自举法收敛后应与线性方程组的精确解一致（互为验证）。"""
    exact = solve_linear(0.9)
    iterative, iterations = solve_iterative(0.9)
    np.testing.assert_allclose(iterative, exact, rtol=0, atol=1e-8)
    assert iterations > 0


@pytest.mark.parametrize("gamma", [-0.1, 1.0, 2.0])
def test_gamma_must_be_in_contraction_range(gamma):
    """γ 超出 [0, 1) 时应拒绝：负数无意义，γ≥1 会破坏收敛性前提。"""
    with pytest.raises(ValueError):
        solve_linear(gamma)
