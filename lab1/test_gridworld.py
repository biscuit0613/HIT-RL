import pytest

from gridworld import DOWN, LEFT, RIGHT, UP, GridWorld


def make_env():
    return GridWorld()


def test_layout_matches_material():
    """关键格子的坐标必须与 README 任务二的图一致。"""
    env = make_env()
    assert env.start == (0, 0)          # B 起点在左上角
    assert env.target == (4, 4)         # T 目标在右下角
    assert env.dangers == {(3, 4)}      # D 危险区
    assert env.obstacles == {(1, 1), (1, 2), (3, 2), (4, 0)}  # 四个 O


def test_reset_returns_start():
    env = make_env()
    assert env.reset() == (0, 0)
    # 也支持自定义起点（README 分析要求「改变起点位置」）。
    assert env.reset((2, 2)) == (2, 2)


def test_boundary_collision_stays_put():
    env = make_env()
    env.reset()
    # 从 (0,0) 向上/向左都会出界，应原地不动并记 boundary。
    state, reward, done, info = env.step(UP)
    assert state == (0, 0)
    assert reward == env.collision_reward
    assert done is False
    assert info["event"] == "boundary"


def test_obstacle_collision_stays_put():
    env = make_env()
    env.reset((0, 1))
    # 从 (0,1) 向下是 (1,1)=O，应原地不动并记 obstacle。
    state, reward, done, info = env.step(DOWN)
    assert state == (0, 1)
    assert info["event"] == "obstacle"
    assert done is False


def test_normal_move():
    env = make_env()
    env.reset()
    # 从 (0,0) 向右到 (0,1) 是空地。
    state, reward, done, info = env.step(RIGHT)
    assert state == (0, 1)
    assert reward == env.step_reward
    assert done is False
    assert info["event"] == "move"


def test_danger_is_non_terminal():
    env = make_env()
    env.reset((2, 4))
    # 从 (2,4) 向下进入 (3,4)=D，给最低奖励但不结束回合。
    state, reward, done, info = env.step(DOWN)
    assert state == (3, 4)
    assert reward == env.danger_reward
    assert done is False
    assert info["event"] == "danger"


def test_goal_terminates():
    env = make_env()
    env.reset((4, 3))
    # 从 (4,3) 向右进入 (4,4)=T，最高奖励并结束。
    state, reward, done, info = env.step(RIGHT)
    assert state == (4, 4)
    assert reward == env.goal_reward
    assert done is True
    assert info["event"] == "goal"


def test_default_rewards_ordering():
    """默认奖励必须满足 README 的排序：目标 > 正常 > 碰撞 > 危险。"""
    env = make_env()
    assert env.goal_reward > env.step_reward > env.collision_reward > env.danger_reward
