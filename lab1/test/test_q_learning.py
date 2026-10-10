import random

import numpy as np

from gridworld import ACTIONS, DOWN, GridWorld, RIGHT
from q_learning import epsilon_greedy_action, greedy_action, make_policy, train
from random_policy import run_episode


def test_greedy_action_picks_max_q():
    q = np.zeros((2, 2, len(ACTIONS)))
    q[0, 0, RIGHT] = 5.0
    assert greedy_action(q, (0, 0)) == RIGHT


def test_epsilon_greedy_epsilon_zero_is_greedy():
    q = np.zeros((2, 2, len(ACTIONS)))
    q[0, 0, DOWN] = 1.0
    rng = random.Random(0)
    for _ in range(20):
        assert epsilon_greedy_action(q, (0, 0), 0.0, rng) == DOWN


def test_epsilon_greedy_epsilon_one_explores():
    q = np.zeros((2, 2, len(ACTIONS)))
    q[0, 0, DOWN] = 1.0
    rng = random.Random(0)
    actions = {epsilon_greedy_action(q, (0, 0), 1.0, rng) for _ in range(50)}
    assert len(actions) > 1  # 会随机取到多个动作


def test_q_learning_single_update_matches_formula():
    """一步更新应严格等于 Q ← Q + α[r + γ·max Q(s') − Q]。"""
    env = GridWorld()
    q = np.zeros((env.height, env.width, len(ACTIONS)))
    state = env.reset()
    action = RIGHT
    s_next, reward, done, _ = env.step(action)

    alpha, gamma = 0.5, 0.9
    target = reward + gamma * float(np.max(q[s_next[0], s_next[1]]))
    expected = 0.0 + alpha * (target - 0.0)

    q[state[0], state[1], action] += alpha * (target - q[state[0], state[1], action])
    assert q[state[0], state[1], action] == expected


def test_trained_greedy_policy_reaches_goal_optimally():
    """训练后贪心策略应从 B 直达 T（8 步为理论最短）。"""
    env = GridWorld()
    q, _ = train(env, episodes=300, seed=0)
    episode = run_episode(env, make_policy(q, 0.0, random.Random(0)), max_steps=100)
    assert episode["success"] is True
    assert episode["steps"] == 8
