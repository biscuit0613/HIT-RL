"""5×5 二维栅格环境。

本模块只负责**环境**（状态转移 + 奖励），不包含任何策略或学习算法：

- 状态：智能体所在格子的坐标 (row, col)，左上角为 (0, 0)。
- 动作：上、下、左、右四个方向（模块顶部的 UP/DOWN/LEFT/RIGHT 常量）。
- 转移规则：撞到边界或障碍物 → 原地不动，记为一次「碰撞」；进入目标 T →
  回合结束（done=True）；进入危险区 D → 不结束，只记一次进入并给惩罚。
  （README 要求统计「进入 D 的次数」，说明 D 非终止、可多次进入。）

奖励需满足 README 的排序约束（默认值见 GridWorld.__init__）：

    到达目标 > 正常移动 > 撞到边界/障碍物 > 进入危险区域

step() 返回四元组 (next_state, reward, done, info)，其中 info["event"] 用于
让任务 3/4 统计成功率、各类碰撞次数、进入危险次数等指标。
"""

from __future__ import annotations

# 动作常量：用一个整数表示一个方向，方便后续 Q(s, a) 用动作序号做索引。
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = (UP, DOWN, LEFT, RIGHT)
ACTION_NAMES = ("up", "down", "left", "right")
# 每个动作对 (row, col) 的增量；注意图像坐标系里下是 row + 1。
ACTION_DELTAS = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}

# 初始布局，逐字符对应 README 任务二的图（B=起点 T=目标 O=障碍 D=危险 .=空地）。
LAYOUT = (
    "B....",
    ".OO..",
    ".....",
    "..O.D",
    "O...T",
)


class GridWorld:
    """可配置奖励的 5×5 栅格环境。

    reset(start=None) 回到起点（默认布局中的 B，也可传入自定义起点，
    用于 README 分析要求里的「改变起点位置」实验）。
    """

    def __init__(
        self,
        *,
        goal_reward: float = 10.0,
        step_reward: float = -1.0,
        collision_reward: float = -5.0,
        danger_reward: float = -10.0,
    ) -> None:
        # 把布局字符串转成二维字符表，便于按坐标查格子。
        self.grid = [list(row) for row in LAYOUT]
        self.height = len(self.grid)
        self.width = len(self.grid[0])

        self.start = self._find("B")
        self.target = self._find("T")
        self.obstacles = self._find_all("O")
        self.dangers = self._find_all("D")

        # 奖励值做成构造参数：README 分析要求「改变奖励设置」，直接改这几项即可。
        self.goal_reward = goal_reward
        self.step_reward = step_reward
        self.collision_reward = collision_reward
        self.danger_reward = danger_reward

        self.state = self.start

    def _find(self, marker: str) -> tuple[int, int]:
        """返回唯一标记格子的坐标（B、T 各只有一个）。"""
        found = self._find_all(marker)
        if len(found) != 1:
            raise ValueError(f"expected exactly one {marker!r} cell, got {len(found)}")
        return next(iter(found))

    def _find_all(self, marker: str) -> set[tuple[int, int]]:
        """返回所有等于 marker 的格子坐标集合（障碍物、危险区可能有多个）。"""
        return {
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if self.grid[r][c] == marker
        }

    def reset(self, start: tuple[int, int] | None = None) -> tuple[int, int]:
        """把智能体放回起点并返回初始状态。start 为空时用布局里的 B。"""
        self.state = start if start is not None else self.start
        return self.state

    def step(self, action: int) -> tuple[tuple[int, int], float, bool, dict]:
        """执行一步：根据动作移动并返回 (next_state, reward, done, info)。

        info["event"] 取值：move / boundary / obstacle / danger / goal，
        调用方据此统计碰撞次数、危险进入次数等。
        """
        r, c = self.state
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc

        # 1) 撞边界：出界 → 原地不动，记 boundary 碰撞。
        if not (0 <= nr < self.height and 0 <= nc < self.width):
            return self.state, self.collision_reward, False, {"event": "boundary"}

        # 2) 撞障碍物：目标格是 O → 原地不动，记 obstacle 碰撞。
        if self.grid[nr][nc] == "O":
            return self.state, self.collision_reward, False, {"event": "obstacle"}

        # 其余情况都真的移动过去。
        self.state = (nr, nc)
        cell = self.grid[nr][nc]

        # 3) 到达目标：给最高奖励，回合结束。
        if cell == "T":
            return self.state, self.goal_reward, True, {"event": "goal"}
        # 4) 进入危险区：给最低奖励，但不终止。
        if cell == "D":
            return self.state, self.danger_reward, False, {"event": "danger"}
        # 5) 普通空地（含起点 B）：正常移动奖励。
        return self.state, self.step_reward, False, {"event": "move"}

    def render(self) -> str:
        """返回当前局面的 ASCII 图，智能体用 A 标出（便于调试/学习）。"""
        lines = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                row.append("A" if (r, c) == self.state else self.grid[r][c])
            lines.append(" ".join(row))
        return "\n".join(lines)
