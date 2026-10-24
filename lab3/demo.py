"""用训练好的 PPO 和 Pygame 实时演示 CartPole 倒立摆控制。

用法：
    uv run python demo.py                  # 默认从 seed 2026 开始，循环播放
    uv run python demo.py --seed 7         # 换一个初始状态
    uv run python demo.py --fps 30         # 放慢物理步进
    uv run python demo.py --run recent     # 换用其他实验组的模型
    uv run python demo.py --sample         # 按策略概率采样动作（看探索的样子）

与 DQN 演示的区别：面板上显示的不是两个动作的 Q 值，而是 Actor 输出的
选择概率 π(左|s)、π(右|s) 与 Critic 的 V(s) 预测。默认取概率更大的动作
（贪婪）；加 --sample 则按分布随机采样，直观展示"探索长什么样"。
按 ESC 或关闭窗口退出，空格暂停/继续。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
import torch

from ppo import ActorCritic, Config

OUTPUTS = Path(__file__).parent / "outputs"

# ---------------- 画面参数 ----------------
WIDTH, HEIGHT = 960, 560
FPS_DEFAULT = 50           # 每帧推进一个仿真步，50 fps 时 500 步约 10 秒
SCALE = 150.0              # 1 米对应的像素数
TRACK_HALF = 2.7           # 画出的轨道半长（米）
TRACK_Y = 445              # 轨道在屏幕上的纵坐标
CART_W, CART_H = 75, 42    # 小车尺寸（像素）
POLE_LEN = 150             # 摆杆长度（像素，对应 1 米）
X_CENTER = WIDTH // 2

BG = (247, 249, 252)
TRACK = (95, 100, 110)
BOUNDARY = (214, 39, 40)
CART = (31, 119, 180)
CART_EDGE = (20, 60, 100)
POLE = (214, 39, 40)
TEXT = (35, 38, 45)
MUTED = (108, 113, 124)
GREEN = (44, 160, 44)


def load_best_model(name: str = "baseline") -> tuple[ActorCritic, dict]:
    """读取某组配置中贪婪评估均值最高的 Actor-Critic，返回网络和原始记录。"""
    paths = sorted((OUTPUTS / "runs").glob(f"{name}_seed*.json"))
    if not paths:
        raise SystemExit(
            f"找不到 {name} 的训练结果，请先运行：uv run python experiments.py"
        )
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    run = max(runs, key=lambda r: r["greedy_eval"]["mean"])

    ac = ActorCritic(4, 2, Config())
    ac.actor.load_state_dict(
        {k: torch.tensor(v) for k, v in run["state_dict"]["actor"].items()})
    ac.critic.load_state_dict(
        {k: torch.tensor(v) for k, v in run["state_dict"]["critic"].items()})
    ac.actor.eval()
    ac.critic.eval()
    return ac, run


def infer(ac: ActorCritic, obs: np.ndarray) -> tuple[np.ndarray, float]:
    """单条观测前向计算，返回 (动作概率, V(s))。"""
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        probs = torch.softmax(ac.actor(x), dim=1).numpy()[0]
        value = float(ac.critic(x).item())
    return probs, value


def make_fonts() -> dict[str, pygame.font.Font]:
    """加载中文字体；找不到 Noto 时退回 pygame 默认字体。"""
    path = pygame.font.match_font("Noto Sans CJK SC")
    if path is None:
        path = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
    try:
        return {
            "title": pygame.font.Font(path, 26),
            "body": pygame.font.Font(path, 19),
            "small": pygame.font.Font(path, 16),
            "big": pygame.font.Font(path, 38),
        }
    except (OSError, pygame.error):
        return {
            "title": pygame.font.Font(None, 30),
            "body": pygame.font.Font(None, 24),
            "small": pygame.font.Font(None, 20),
            "big": pygame.font.Font(None, 44),
        }


def blit_text(screen, font, text: str, pos, color=TEXT) -> None:
    """在 pos 处绘制一行文字；pos 的 x 为 -1 时按右对齐。"""
    surface = font.render(text, True, color)
    rect = surface.get_rect()
    if pos[0] == -1:
        rect.topright = (WIDTH - 24, pos[1])
    else:
        rect.topleft = pos
    screen.blit(surface, rect)


def draw_dashed_line(screen, color, x: int, y0: int, y1: int, dash: int = 10) -> None:
    for y in range(y0, y1, dash * 2):
        pygame.draw.line(screen, color, (x, y), (x, min(y + dash, y1)), 2)


def draw_scene(
    screen,
    fonts,
    obs: np.ndarray,
    probs: np.ndarray,
    value: float,
    action: int | None,
    step: int,
    total: float,
    seed: int,
    model_info: str,
    paused: bool = False,
) -> None:
    """画一帧完整画面：轨道、小车、摆杆、动作箭头与状态面板。"""
    screen.fill(BG)
    blit_text(screen, fonts["title"], "PPO 控制 CartPole 倒立摆", (24, 18))
    blit_text(screen, fonts["small"], model_info, (-1, 24), MUTED)

    # ---------- 轨道与边界 ----------
    pygame.draw.line(screen, TRACK, (24, TRACK_Y), (WIDTH - 24, TRACK_Y), 3)
    for i in range(-6, 7):
        sx = X_CENTER + i * 0.5 * SCALE
        pygame.draw.line(screen, (198, 202, 210), (sx, TRACK_Y), (sx, TRACK_Y + 8), 1)
    for edge in (-2.4, 2.4):
        sx = int(X_CENTER + edge * SCALE)
        draw_dashed_line(screen, BOUNDARY, sx, 250, TRACK_Y)
        blit_text(
            screen, fonts["small"], f"{edge:+.1f} m",
            (sx - 28 if edge < 0 else sx + 4, TRACK_Y + 12), BOUNDARY,
        )

    # ---------- 小车与摆杆 ----------
    x, theta = float(obs[0]), float(obs[2])
    cx = X_CENTER + x * SCALE
    cart = pygame.Rect(0, 0, CART_W, CART_H)
    cart.midbottom = (int(cx), TRACK_Y)
    pygame.draw.rect(screen, CART, cart, border_radius=6)
    pygame.draw.rect(screen, CART_EDGE, cart, width=2, border_radius=6)
    for wx in (cart.left + 14, cart.right - 14):
        pygame.draw.circle(screen, (45, 48, 55), (wx, cart.bottom - 2), 6)

    pivot = (int(cx), cart.top)
    tip = (
        int(pivot[0] + POLE_LEN * math.sin(theta)),
        int(pivot[1] - POLE_LEN * math.cos(theta)),
    )
    pygame.draw.line(screen, POLE, pivot, tip, 10)
    pygame.draw.circle(screen, (250, 200, 60), tip, 6)
    pygame.draw.circle(screen, (30, 30, 30), pivot, 6)

    # ---------- 动作箭头 ----------
    if action is not None:
        direction = 1 if action == 1 else -1
        start = (int(cx + direction * CART_W / 2), cart.centery)
        end = (start[0] + direction * 58, start[1])
        pygame.draw.line(screen, GREEN, start, end, 4)
        head = [(end[0], end[1]), (end[0] - direction * 10, end[1] - 7),
                (end[0] - direction * 10, end[1] + 7)]
        pygame.draw.polygon(screen, GREEN, head)
        blit_text(
            screen, fonts["small"], "推右" if action == 1 else "推左",
            (min(start[0], end[0]), start[1] - 28), GREEN,
        )

    # ---------- 状态面板 ----------
    panel = pygame.Rect(24, 64, 380, 156)
    pygame.draw.rect(screen, (255, 255, 255), panel, border_radius=10)
    pygame.draw.rect(screen, (220, 224, 231), panel, width=1, border_radius=10)
    lines = [
        f"回合种子：{seed}",
        f"步数：{step} / 500      累计回报：{total:.0f}",
        f"摆杆角度：{theta:+.3f} rad（{math.degrees(theta):+.1f}°）",
        f"π(左) = {probs[0]:.3f}    π(右) = {probs[1]:.3f}",
        f"Critic 预测 V(s) = {value:.1f}",
    ]
    if action is not None:
        chosen = "向右推" if action == 1 else "向左推"
        lines.append(f"动作：{chosen}（概率更大的动作）")
    for i, line in enumerate(lines):
        blit_text(screen, fonts["body"], line, (42, 76 + i * 24))

    blit_text(
        screen, fonts["small"], "ESC 退出    空格 暂停/继续",
        (24, HEIGHT - 32), MUTED,
    )

    if paused:
        overlay(screen, fonts, "已暂停", "按空格继续", GREEN)


def overlay(screen, fonts, title: str, subtitle: str, color=TEXT) -> None:
    """在画面中央盖一层半透明遮罩，用于暂停和回合结束提示。"""
    shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    shade.fill((255, 255, 255, 190))
    screen.blit(shade, (0, 0))
    box = pygame.Rect(0, 0, 430, 140)
    box.center = (X_CENTER, HEIGHT // 2 - 20)
    pygame.draw.rect(screen, (255, 255, 255), box, border_radius=14)
    pygame.draw.rect(screen, color, box, width=2, border_radius=14)
    title_surf = fonts["big"].render(title, True, color)
    title_rect = title_surf.get_rect(center=(box.centerx, box.centery - 18))
    screen.blit(title_surf, title_rect)
    sub_surf = fonts["body"].render(subtitle, True, MUTED)
    sub_rect = sub_surf.get_rect(center=(box.centerx, box.centery + 34))
    screen.blit(sub_surf, sub_rect)


def handle_events(paused: bool) -> tuple[bool, bool]:
    """处理窗口事件，返回 (窗口是否仍在运行, 是否暂停)。"""
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False, paused
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False, paused
            if event.key == pygame.K_SPACE:
                paused = not paused
    return True, paused


def wait_with_events(ms: int, paused: bool) -> tuple[bool, bool]:
    """回合结束后短暂停留，期间仍然响应关闭窗口和暂停键。"""
    clock = pygame.time.Clock()
    elapsed = 0
    while elapsed < ms:
        running, paused = handle_events(paused)
        if not running:
            return False, paused
        elapsed += clock.tick(60)
    return True, paused


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO CartPole Pygame 演示")
    parser.add_argument("--seed", type=int, default=2026, help="第一个回合的随机种子")
    parser.add_argument("--fps", type=int, default=FPS_DEFAULT, help="每秒推进的仿真步数")
    parser.add_argument("--run", type=str, default="baseline", help="使用哪组实验的模型")
    parser.add_argument("--sample", action="store_true",
                        help="按策略概率随机采样动作（默认取概率更大的动作）")
    args = parser.parse_args()

    ac, run = load_best_model(args.run)
    model_info = (
        f"模型：{run['config']['name']} seed {run['config']['seed']}"
        f"    贪婪评估 {run['greedy_eval']['mean']:.1f}"
    )
    rng = np.random.default_rng(0)

    env = gym.make("CartPole-v1")
    # 只初始化显示和字体，避免无关的音频设备产生告警。
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("PPO CartPole 演示")
    fonts = make_fonts()
    clock = pygame.time.Clock()

    print("按 ESC 或关闭窗口退出，空格暂停/继续。")
    print(model_info)
    if args.sample:
        print("采样模式：动作按 π(·|s) 随机抽取，可能出现'明知故犯'的探索动作。")

    running, paused = True, False
    seed = args.seed

    try:
        while running:
            obs, _ = env.reset(seed=seed)
            probs, value = infer(ac, obs)
            step = 0
            total = 0.0
            terminated = truncated = False

            while running and not (terminated or truncated):
                running, paused = handle_events(paused)
                if not running:
                    break

                if paused:
                    draw_scene(
                        screen, fonts, obs, probs, value, None, step, total,
                        seed, model_info, paused=True,
                    )
                    pygame.display.flip()
                    clock.tick(60)
                    continue

                if args.sample:
                    action = int(rng.choice(2, p=probs))
                else:
                    action = int(np.argmax(probs))
                draw_scene(
                    screen, fonts, obs, probs, value, action, step, total,
                    seed, model_info,
                )
                pygame.display.flip()

                obs, reward, terminated, truncated, _ = env.step(action)
                probs, value = infer(ac, obs)
                step += 1
                total += float(reward)
                clock.tick(args.fps)

            if not running:
                break

            # 回合结束：再画一帧终止状态，然后显示结果。
            draw_scene(
                screen, fonts, obs, probs, value, None, step, total,
                seed, model_info,
            )
            if truncated:
                title, color = "成功！", GREEN
                subtitle = "跑满 500 步，摆杆始终没有倒下"
            else:
                reason = "小车冲出轨道" if abs(float(obs[0])) > 2.4 else "摆杆角度超限"
                title, color = "本回合结束", BOUNDARY
                subtitle = f"坚持 {step} 步（{reason}）"
            overlay(screen, fonts, title, subtitle, color)
            pygame.display.flip()
            print(f"seed={seed}: {step} 步，{subtitle}")

            running, paused = wait_with_events(1200, paused)
            seed += 1

    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
