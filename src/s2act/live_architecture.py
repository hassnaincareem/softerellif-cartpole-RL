from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pygame
import torch

from .evaluate import load_agent
from .networks import ActorCritic
from .spiking_inference import sampled_spike_rate


WIDTH = 1180
HEIGHT = 720
BG = (17, 20, 26)
PANEL = (27, 32, 41)
GRID = (51, 59, 73)
TEXT = (230, 235, 245)
MUTED = (145, 155, 170)
GREEN = (94, 234, 162)
BLUE = (96, 165, 250)
RED = (248, 113, 113)
YELLOW = (250, 204, 21)
PURPLE = (196, 181, 253)
WHITE = (248, 250, 252)


@dataclass
class StepState:
    obs: np.ndarray
    h1: np.ndarray
    h2: np.ndarray
    spike_h1: np.ndarray
    spike_h2: np.ndarray
    logits: np.ndarray
    value: float
    action: int
    reward: float
    episode_return: float
    episode: int
    step: int


def draw_text(surface, font, text, x, y, color=TEXT) -> None:
    surface.blit(font.render(text, True, color), (x, y))


def draw_panel(surface, rect, title, font, small_font) -> None:
    pygame.draw.rect(surface, PANEL, rect, border_radius=8)
    pygame.draw.rect(surface, GRID, rect, width=1, border_radius=8)
    draw_text(surface, font, title, rect.x + 14, rect.y + 10)
    pygame.draw.line(surface, GRID, (rect.x + 12, rect.y + 42), (rect.right - 12, rect.y + 42), 1)


def value_color(value: float, max_value: float) -> tuple[int, int, int]:
    if max_value <= 1e-8:
        return (70, 78, 92)
    t = min(1.0, max(0.0, value / max_value))
    return (
        int(60 + 34 * t),
        int(70 + 164 * t),
        int(90 + 72 * t),
    )


def draw_bar_chart(surface, rect, values, labels, max_abs, font, positive_color=GREEN) -> None:
    baseline = rect.y + rect.h // 2
    pygame.draw.line(surface, GRID, (rect.x, baseline), (rect.right, baseline), 1)
    bar_w = rect.w / max(len(values), 1)
    for idx, value in enumerate(values):
        x = rect.x + idx * bar_w + 5
        magnitude = min(abs(float(value)) / max(max_abs, 1e-8), 1.0)
        h = magnitude * (rect.h / 2 - 12)
        color = positive_color if value >= 0 else RED
        if value >= 0:
            bar_rect = pygame.Rect(x, baseline - h, max(8, bar_w - 10), h)
        else:
            bar_rect = pygame.Rect(x, baseline, max(8, bar_w - 10), h)
        pygame.draw.rect(surface, color, bar_rect, border_radius=3)
        draw_text(surface, font, labels[idx], int(x), rect.bottom - 18, MUTED)
        draw_text(surface, font, f"{value:+.2f}", int(x), rect.y + 4, TEXT)


def draw_neuron_grid(surface, rect, values, max_value, columns=16) -> None:
    rows = math.ceil(len(values) / columns)
    gap = 4
    cell = min((rect.w - gap * (columns - 1)) / columns, (rect.h - gap * (rows - 1)) / rows)
    start_x = rect.x + (rect.w - (cell * columns + gap * (columns - 1))) / 2
    start_y = rect.y + (rect.h - (cell * rows + gap * (rows - 1))) / 2
    for idx, value in enumerate(values):
        row = idx // columns
        col = idx % columns
        x = int(start_x + col * (cell + gap))
        y = int(start_y + row * (cell + gap))
        pygame.draw.rect(
            surface,
            value_color(float(value), max_value),
            pygame.Rect(x, y, int(cell), int(cell)),
            border_radius=3,
        )


def draw_spike_raster(surface, rect, values, font, title) -> None:
    max_value = max(float(np.max(values)), 1e-8)
    draw_text(surface, font, title, rect.x, rect.y - 22, MUTED)
    columns = 32
    rows = math.ceil(len(values) / columns)
    gap = 2
    cell = min((rect.w - gap * (columns - 1)) / columns, (rect.h - gap * (rows - 1)) / rows)
    for idx, value in enumerate(values):
        row = idx // columns
        col = idx % columns
        x = int(rect.x + col * (cell + gap))
        y = int(rect.y + row * (cell + gap))
        active = float(value) / max_value > 0.45
        color = YELLOW if active else (55, 62, 75)
        pygame.draw.rect(surface, color, pygame.Rect(x, y, max(2, int(cell)), max(2, int(cell))))


def draw_cartpole(surface, rect, obs, font) -> None:
    x, _, theta, _ = obs
    pygame.draw.rect(surface, (20, 24, 31), rect, border_radius=6)
    pygame.draw.line(surface, GRID, (rect.x + 20, rect.centery + 95), (rect.right - 20, rect.centery + 95), 2)

    cart_x = rect.centerx + int(np.clip(x / 2.4, -1.0, 1.0) * (rect.w * 0.36))
    cart_y = rect.centery + 75
    cart = pygame.Rect(cart_x - 34, cart_y - 18, 68, 36)
    pygame.draw.rect(surface, BLUE, cart, border_radius=5)
    pygame.draw.circle(surface, MUTED, (cart.left + 14, cart.bottom + 8), 8)
    pygame.draw.circle(surface, MUTED, (cart.right - 14, cart.bottom + 8), 8)

    pole_len = 150
    pole_x = cart.centerx + int(math.sin(theta) * pole_len)
    pole_y = cart.centery - int(math.cos(theta) * pole_len)
    pygame.draw.line(surface, YELLOW, cart.center, (pole_x, pole_y), 8)
    pygame.draw.circle(surface, WHITE, cart.center, 6)
    pygame.draw.circle(surface, YELLOW, (pole_x, pole_y), 8)
    draw_text(surface, font, f"cart x {x:+.2f}  pole angle {theta:+.2f} rad", rect.x + 14, rect.bottom - 28, MUTED)


@torch.no_grad()
def forward_state(
    agent: ActorCritic,
    obs: np.ndarray,
    device: torch.device,
    generator: torch.Generator,
    spike_steps: int,
    rate_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    h1 = agent.activation(agent.fc1(obs_tensor))
    spike_h1 = sampled_spike_rate(h1, spike_steps, rate_scale, generator)
    h2 = agent.activation(agent.fc2(h1))
    spike_h2 = sampled_spike_rate(h2, spike_steps, rate_scale, generator)
    logits = agent.actor_head(h2)
    value = agent.value(obs_tensor)
    action = int(torch.argmax(logits, dim=-1).item())
    return (
        h1.squeeze(0).cpu().numpy(),
        h2.squeeze(0).cpu().numpy(),
        spike_h1.squeeze(0).cpu().numpy(),
        spike_h2.squeeze(0).cpu().numpy(),
        logits.squeeze(0).cpu().numpy(),
        float(value.item()),
        action,
    )


def run_viewer(args: argparse.Namespace) -> None:
    if args.headless:
        import os

        os.environ["SDL_VIDEODRIVER"] = "dummy"

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("S2Act Live Architecture Viewer")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 16)
    small_font = pygame.font.SysFont("Menlo", 13)
    title_font = pygame.font.SysFont("Menlo", 18, bold=True)

    device = torch.device(args.device)
    agent, _ = load_agent(args.checkpoint, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    env = gym.make(args.env_id)

    obs, _ = env.reset(seed=args.seed)
    episode_return = 0.0
    episode = 1
    step = 0
    paused = False
    running = True
    max_frames = args.max_frames
    frames = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    obs, _ = env.reset(seed=args.seed + episode)
                    episode_return = 0.0
                    step = 0

        h1, h2, spike_h1, spike_h2, logits, value, action = forward_state(
            agent, obs, device, generator, args.spike_steps, args.rate_scale
        )

        if not paused:
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            step += 1
            if terminated or truncated:
                episode += 1
                obs, _ = env.reset(seed=args.seed + episode)
                episode_return = 0.0
                step = 0
        else:
            reward = 0.0

        state = StepState(
            obs=np.asarray(obs),
            h1=h1,
            h2=h2,
            spike_h1=spike_h1,
            spike_h2=spike_h2,
            logits=logits,
            value=value,
            action=action,
            reward=float(reward),
            episode_return=episode_return,
            episode=episode,
            step=step,
        )

        screen.fill(BG)
        draw_text(screen, title_font, "S2Act live architecture: CartPole -> SoftReLLIF actor-critic -> action", 24, 18)
        draw_text(screen, small_font, "space pause/resume   r reset   q/esc quit", 24, 45, MUTED)

        cart_panel = pygame.Rect(24, 76, 430, 278)
        draw_panel(screen, cart_panel, "OpenAI Gymnasium simulation", title_font, small_font)
        draw_cartpole(screen, pygame.Rect(cart_panel.x + 18, cart_panel.y + 58, cart_panel.w - 36, cart_panel.h - 76), state.obs, small_font)

        obs_panel = pygame.Rect(24, 374, 430, 150)
        draw_panel(screen, obs_panel, "Observation vector", title_font, small_font)
        draw_bar_chart(
            screen,
            pygame.Rect(obs_panel.x + 20, obs_panel.y + 58, obs_panel.w - 40, obs_panel.h - 76),
            state.obs,
            ["x", "v", "ang", "ang_v"],
            max_abs=3.0,
            font=small_font,
            positive_color=PURPLE,
        )

        stat_panel = pygame.Rect(24, 544, 430, 142)
        draw_panel(screen, stat_panel, "Policy outputs", title_font, small_font)
        draw_bar_chart(
            screen,
            pygame.Rect(stat_panel.x + 20, stat_panel.y + 58, 170, 64),
            state.logits,
            ["left", "right"],
            max_abs=max(1.0, float(np.max(np.abs(state.logits)))),
            font=small_font,
            positive_color=GREEN,
        )
        draw_text(screen, font, f"chosen action: {'left' if state.action == 0 else 'right'}", stat_panel.x + 220, stat_panel.y + 62)
        draw_text(screen, font, f"critic value: {state.value:+.2f}", stat_panel.x + 220, stat_panel.y + 88)
        draw_text(screen, font, f"episode {state.episode}  step {state.step}  return {state.episode_return:.0f}", stat_panel.x + 220, stat_panel.y + 114, MUTED)

        h1_panel = pygame.Rect(480, 76, 320, 278)
        draw_panel(screen, h1_panel, "Hidden layer 1: 64 SoftReLLIF rates", title_font, small_font)
        draw_neuron_grid(
            screen,
            pygame.Rect(h1_panel.x + 18, h1_panel.y + 62, h1_panel.w - 36, h1_panel.h - 86),
            state.h1,
            max_value=max(1.0, float(np.max(state.h1))),
        )
        draw_text(screen, small_font, f"max rate {float(np.max(state.h1)):.3f}", h1_panel.x + 18, h1_panel.bottom - 26, MUTED)

        h2_panel = pygame.Rect(826, 76, 320, 278)
        draw_panel(screen, h2_panel, "Hidden layer 2: 64 SoftReLLIF rates", title_font, small_font)
        draw_neuron_grid(
            screen,
            pygame.Rect(h2_panel.x + 18, h2_panel.y + 62, h2_panel.w - 36, h2_panel.h - 86),
            state.h2,
            max_value=max(1.0, float(np.max(state.h2))),
        )
        draw_text(screen, small_font, f"max rate {float(np.max(state.h2)):.3f}", h2_panel.x + 18, h2_panel.bottom - 26, MUTED)

        spike_panel = pygame.Rect(480, 374, 666, 312)
        draw_panel(screen, spike_panel, "Approximate sampled spike-rate view", title_font, small_font)
        draw_spike_raster(
            screen,
            pygame.Rect(spike_panel.x + 22, spike_panel.y + 82, spike_panel.w - 44, 78),
            state.spike_h1,
            small_font,
            "Layer 1 sampled spikes/rates",
        )
        draw_spike_raster(
            screen,
            pygame.Rect(spike_panel.x + 22, spike_panel.y + 202, spike_panel.w - 44, 78),
            state.spike_h2,
            small_font,
            "Layer 2 sampled spikes/rates",
        )
        draw_text(screen, small_font, f"spike_steps={args.spike_steps}  rate_scale={args.rate_scale}", spike_panel.x + 22, spike_panel.bottom - 24, MUTED)

        pygame.display.flip()
        clock.tick(args.fps)
        frames += 1
        if max_frames is not None and frames >= max_frames:
            running = False

    env.close()
    pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch a live S2Act architecture animation.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/s2act_cartpole.pt")
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--spike-steps", type=int, default=50)
    parser.add_argument("--rate-scale", type=float, default=5.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    run_viewer(parse_args())


if __name__ == "__main__":
    main()
