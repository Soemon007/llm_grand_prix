"""The recorded laps of the bots, and the race window. You don't need to edit this file.

A ghost is a recording of the bot's lap. It drives next to you, but the two cars can't touch.
"""
import os

import numpy as np

import track as T
import watch
from dqn import best_action
from env import RaceEnv, to_vector

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ghosts.npz")
COLOURS = {"bronze": (214, 130, 70), "silver": (196, 208, 228)}


def load_ghost(bot):
    """The bot's recorded laps: {"left": path, "centre": path, "right": path}."""
    if bot not in COLOURS:
        raise SystemExit(f"There's no bot called {bot}. Pick from: {', '.join(COLOURS)}")
    with np.load(FILE) as f:
        return {slot: f[f"{bot}_{slot}"] for slot in ("left", "centre", "right")}


def ghost_times(bot):
    """The bot's lap time from each grid slot, in seconds."""
    return {slot: (len(path) - 1) * T.DT for slot, path in load_ghost(bot).items()}


class RaceRenderer(watch.Renderer):
    def draw_race(self, env, path, tick, bot, message=None):
        pygame = watch.pygame
        self.screen.blit(self.track, (0, 0))
        x, y, heading = path[min(tick, len(path) - 1)]
        c, s = np.cos(heading), np.sin(heading)
        fwd, side = np.array([c, s]), np.array([-s, c])
        body = [np.array([x, y]) + fwd * 8 * a + side * 4.5 * b for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pygame.draw.polygon(self.screen, COLOURS[bot], self.pts(body))
        self.draw_car(env.car)
        w = self.screen.get_width()
        self.text(f"TIME {tick * T.DT:4.1f} s", (16, 22))
        self.text("YOU", (int(w * 0.20), 22), colour=watch.CAR)
        self.text(f"{bot.upper()} (ghost)", (int(w * 0.30), 22), colour=COLOURS[bot])
        self.text(f"WALL HITS {env.car.wall_hits}", (int(w * 0.62), 22))
        if message:
            mid = (w // 2, watch.HUD_H + (self.screen.get_height() - watch.HUD_H) // 2)
            box = pygame.Surface((min(w - 20, 760), 100), pygame.SRCALPHA)
            box.fill(watch.HUD_BG + (235,))
            self.screen.blit(box, box.get_rect(center=mid))
            self.text(message, (mid[0], mid[1] - 18), center=True)
            self.text("R = race again     ESC = quit", (mid[0], mid[1] + 20), colour=watch.MUTED, center=True)
        pygame.display.flip()


def show_race(net, bot, lateral=0.0, slot="centre"):
    """Open a window and race the ghost from one grid slot."""
    import pygame
    watch.pygame = pygame

    path = load_ghost(bot)[slot]
    pygame.init()
    display = pygame.display.Info()
    scale = min(1.3, (display.current_w - 60) / (T.W - watch.VIEW_X0), (display.current_h - watch.HUD_H - 120) / T.H)
    screen = pygame.display.set_mode((int((T.W - watch.VIEW_X0) * scale), int(T.H * scale) + watch.HUD_H))
    pygame.display.set_caption(f"LLM Grand Prix: you vs {bot}")
    renderer = RaceRenderer(screen, scale)
    clock = pygame.time.Clock()

    def restart_pressed():
        pressed = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                raise watch._Quit
            pressed |= event.type == pygame.KEYDOWN and event.key == pygame.K_r
        return pressed

    try:
        while True:
            env, tick, done = RaceEnv(), 0, False
            state = to_vector(env.reset(lateral))

            def frame():
                nonlocal tick
                tick += 1
                restart_pressed()
                renderer.draw_race(env, path, tick, bot)
                clock.tick(60)

            while not done:
                obs, _, done, info = env.step(best_action(net, state), frame)
                state = to_vector(obs)
            while tick < len(path) - 1:                 # let the ghost finish its lap
                frame()

            bot_time = (len(path) - 1) * T.DT
            if not info["finished"]:
                message = f"You didn't finish. {bot.capitalize()}: {bot_time:.2f} s"
            else:
                word = "WIN" if info["lap_time"] < bot_time else "LOSE"
                message = f"You {word}! You: {info['lap_time']:.2f} s, {bot.capitalize()}: {bot_time:.2f} s"
            while not restart_pressed():
                renderer.draw_race(env, path, tick, bot, message)
                clock.tick(30)
    except watch._Quit:
        pygame.quit()
