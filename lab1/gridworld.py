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

# 允许类型标注直接使用现代写法（如 dict | None、list[int]），并推迟求值
from __future__ import annotations

# 动作常量：用一个整数表示一个方向，方便后续 Q(s, a) 用动作序号做索引。
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3  # 四个动作编号：0=上 1=下 2=左 3=右
ACTIONS = (UP, DOWN, LEFT, RIGHT)  # 全部动作元组；随机策略从中等概率（0.25）抽取
ACTION_NAMES = ("up", "down", "left", "right")  # 编号→英文名，打印/调试时可读
# 每个动作对 (row, col) 的增量；注意图像坐标系里下是 row + 1。
ACTION_DELTAS = {
    UP: (-1, 0),  # 上：行号减 1，列不变
    DOWN: (1, 0),  # 下：行号加 1，列不变
    LEFT: (0, -1),  # 左：列号减 1，行不变
    RIGHT: (0, 1),  # 右：列号加 1，行不变
}

# 初始布局，逐字符对应 README 任务二的图（B=起点 T=目标 O=障碍 D=危险 .=空地）。
LAYOUT = (
    "B....",  # 第 0 行：起点 B 在 (0,0)
    ".OO..",  # 第 1 行：障碍物在 (1,1)、(1,2)
    ".....",  # 第 2 行：全是空地
    "..O.D",  # 第 3 行：障碍物 (3,2)，危险区 D 在 (3,4)
    "O...T",  # 第 4 行：障碍物 (4,0)，目标 T 在 (4,4)
)


class GridWorld:
    """可配置布局与奖励的 5×5 栅格环境。

    reset(start=None) 回到起点（默认布局中的 B，也可传入自定义起点，
    用于 README 分析要求里的「改变起点位置」实验）。
    """

    def __init__(
        self,
        *,
        layout: tuple[str, ...] = LAYOUT,  # 布局（可替换，用于扰动实验）
        goal_reward: float = 10.0,  # 到达目标 T 的奖励（全场景最高）
        step_reward: float = -1.0,  # 正常移动一步的奖励
        collision_reward: float = -5.0,  # 撞边界 / 撞障碍物的奖励
        danger_reward: float = -10.0,  # 进入危险区 D 的奖励（全场景最低）
    ) -> None:
        # 把布局字符串转成二维字符表，便于按坐标查格子。
        # layout 可替换，用于 README 分析要求里的「改变起点/障碍物」实验。
        self.grid = [list(row) for row in layout]  # grid[r][c] = 格子 (r,c) 的标记字符
        self.height = len(self.grid)  # 行数：布局中字符串的个数（5）
        self.width = len(self.grid[0])  # 列数：每行的字符数（5）

        # 扫描布局，记录各类关键格子的坐标（B/T 必须恰好一个，否则抛错）。
        self.start = self._find("B")  # 起点 B 的坐标
        self.target = self._find("T")  # 目标 T 的坐标
        self.obstacles = self._find_all("O")  # 所有障碍物 O 的坐标集合
        self.dangers = self._find_all("D")  # 所有危险区 D 的坐标集合

        # 奖励值做成构造参数：README 分析要求「改变奖励设置」，直接改这几项即可。
        self.goal_reward = goal_reward  # 存为实例属性，step() 中按事件取用
        self.step_reward = step_reward
        self.collision_reward = collision_reward
        self.danger_reward = danger_reward

        self.state = self.start  # 智能体当前所在格子，初始为起点 B

    def _find(self, marker: str) -> tuple[int, int]:
        """返回唯一标记格子的坐标（B、T 各只有一个）。"""
        found = self._find_all(marker)  # 复用 _find_all 扫描全图
        if len(found) != 1:  # B/T 必须恰好出现一次，否则布局不合法
            raise ValueError(f"expected exactly one {marker!r} cell, got {len(found)}")
        return next(iter(found))  # 集合无序不能下标取，用迭代器取唯一元素

    def _find_all(self, marker: str) -> set[tuple[int, int]]:
        """返回所有等于 marker 的格子坐标集合（障碍物、危险区可能有多个）。"""
        return {
            (r, c)  # 收集满足条件的坐标
            for r in range(self.height)  # 遍历每一行
            for c in range(self.width)  # 遍历每一列
            if self.grid[r][c] == marker  # 只保留标记匹配的格子
        }

    def reset(self, start: tuple[int, int] | None = None) -> tuple[int, int]:
        """把智能体放回起点并返回初始状态。start 为空时用布局里的 B。"""
        # 传了 start 就用自定义起点（扰动实验），否则用布局里的 B。
        self.state = start if start is not None else self.start
        return self.state  # 返回初始状态，方便写成 s = env.reset() 开始新回合

    def step(self, action: int) -> tuple[tuple[int, int], float, bool, dict]:
        """执行一步：根据动作移动并返回 (next_state, reward, done, info)。

        info["event"] 取值：move / boundary / obstacle / danger / goal，
        调用方据此统计碰撞次数、危险进入次数等。
        """
        r, c = self.state  # 拆出当前坐标
        dr, dc = ACTION_DELTAS[action]  # 查表得到该动作的行列增量
        nr, nc = r + dr, c + dc  # 候选新坐标（还没判断是否可走）

        # 1) 撞边界：出界 → 原地不动，记 boundary 碰撞。
        if not (0 <= nr < self.height and 0 <= nc < self.width):
            # 新坐标越界：位置不变、给碰撞惩罚、回合继续，事件标记 boundary
            return self.state, self.collision_reward, False, {"event": "boundary"}

        # 2) 撞障碍物：目标格是 O → 原地不动，记 obstacle 碰撞。
        if self.grid[nr][nc] == "O":
            # 目标格被障碍物占据：同样原地不动 + 碰撞惩罚，事件标记 obstacle
            return self.state, self.collision_reward, False, {"event": "obstacle"}

        # 其余情况都真的移动过去。
        self.state = (nr, nc)  # 更新智能体位置
        cell = self.grid[nr][nc]  # 新格子的标记，决定奖励与是否终止

        # 3) 到达目标：给最高奖励，回合结束。
        # done=True 表示终止状态：学习算法此时不再 bootstrap（见 q_learning.py）
        if cell == "T":
            return self.state, self.goal_reward, True, {"event": "goal"}
        # 4) 进入危险区：给最低奖励，但不终止。
        if cell == "D":
            return self.state, self.danger_reward, False, {"event": "danger"}
        # 5) 普通空地（含起点 B）：正常移动奖励。
        # 普通一步：小额负奖励（激励尽快到达）+ 事件 move，回合继续。
        return self.state, self.step_reward, False, {"event": "move"}

    def render(self) -> str:
        """返回当前局面的 ASCII 图，智能体用 A 标出（便于调试/学习）。"""
        lines = []  # 收集每一行的字符串
        for r in range(self.height):
            row = []  # 当前行的各格字符
            for c in range(self.width):
                # 智能体所在格子显示 A，其余显示布局里的原始标记
                row.append("A" if (r, c) == self.state else self.grid[r][c])
            lines.append(" ".join(row))  # 用空格把一行各格连起来
        return "\n".join(lines)  # 行与行之间用换行拼成完整画面
