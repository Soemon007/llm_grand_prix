"""Runs an agent on the track, with or without a window. You don't need to edit this file.

An agent is a function that looks at the situation and returns an action (0 to 8):

    def my_agent(env, obs):
        return 1                  # accelerate + straight

    show(my_agent, "My agent")    # opens a window (or not, if you add --fast)

In the window: R = run again, ESC = quit.
"""
import sys

import numpy as np

import track as T
from env import ACTION_NAMES, RaceEnv

VIEW_X0 = 440                # the track lives in x = 440..1400 of the world
HUD_H = 64                   # height of the info bar at the top

GRASS = (62, 118, 56)
GRASS_STRIPE = (70, 128, 62)
ASPHALT = (58, 60, 66)
WALL = (204, 204, 198)
WALL_DARK = (44, 44, 50)
RED = (232, 54, 66)
WHITE = (245, 245, 245)
CAR = (232, 54, 66)
HUD_BG = (11, 14, 24)
TEXT = (240, 242, 248)
MUTED = (122, 132, 156)
GOLD = (255, 196, 46)




def run_episode(agent, on_frame=None, env=None):
    """Drive one episode. Returns (list of rewards, info)."""
    env = env or RaceEnv()
    obs = env.reset()
    rewards, done, info = [], False, {}
    while not done:
        action = agent(env, obs)
        if action is None:
            sys.exit("Your agent returned None instead of an action. Is the TODO finished?")
        callback = (lambda: on_frame(env, action, sum(rewards))) if on_frame else None
        obs, reward, done, info = env.step(action, callback)
        rewards.append(reward)
    return rewards, info


def describe(rewards, info):
    if info["finished"]:
        ending = f"finished the lap in {info['lap_time']:.2f} s"
    elif info["stuck"]:
        ending = "got stuck"
    else:
        ending = "ran out of time"
    return (f"{ending} | {100 * min(info['progress'], 1):.0f}% of the lap | "
            f"{info['wall_hits']} wall hits | total reward {sum(rewards):.1f}")


def show(agent, title="Agent"):
    """Run one episode in a window and print the result. Add --fast to skip the window."""
    if "--fast" in sys.argv:
        rewards, info = run_episode(agent)
        print(f"{title}: {describe(rewards, info)}")
        return rewards, info
    return _show_window(agent, title)


# ---------------------------------------------------------------- drawing
class _Quit(Exception):
    pass


class Renderer:
    def __init__(self, screen, scale):
        self.screen = screen
        self.scale = scale
        self.font = pygame.font.SysFont(None, int(28 * min(scale, 1.2)))
        self.track = self.draw_track()

    def px(self, p):
        """World coordinates -> screen pixels."""
        return (int((p[0] - VIEW_X0) * self.scale), int(p[1] * self.scale) + HUD_H)

    def pts(self, arr):
        return [self.px(p) for p in arr]

    def draw_track(self):
        s = self.scale
        w = int((T.W - VIEW_X0) * s)
        surf = pygame.Surface((w, int(T.H * s) + HUD_H))
        surf.fill(GRASS)
        for x0 in range(-surf.get_height(), w, int(70 * s)):
            h = surf.get_height()
            pygame.draw.polygon(surf, GRASS_STRIPE, [(x0, HUD_H), (x0 + 35 * s, HUD_H),
                                                      (x0 + 35 * s + h, h + HUD_H), (x0 + h, h + HUD_H)])
        hw = T.TRACK_WIDTH / 2
        loop = np.vstack([T.CENTER, T.CENTER[:1]])
        for side in (1, -1):
            outer = loop + np.vstack([T.NORMAL, T.NORMAL[:1]]) * side * (hw + 2.5)
            pygame.draw.lines(surf, WALL_DARK, True, self.pts(outer), max(2, int(5 * s)))
        pygame.draw.polygon(surf, ASPHALT, self.pts(np.vstack([T.LEFT_EDGE, T.RIGHT_EDGE[::-1]])))
        pygame.draw.lines(surf, ASPHALT, True, self.pts(T.CENTER), int(T.TRACK_WIDTH * s))
        for p in self.pts(T.CENTER[::4]):           # round off the fat line's corners
            pygame.draw.circle(surf, ASPHALT, p, int(hw * s))
        for side in (1, -1):
            edge = T.CENTER + T.NORMAL * side * (hw + 0.8)
            pygame.draw.lines(surf, WALL, True, self.pts(edge), max(1, int(2 * s)))
        for i in range(0, T.N, 6):                  # kerbs on tight corners
            k = T.CURVATURE[i]
            if abs(k) < 0.018:
                continue
            side = -np.sign(k)
            a = T.CENTER[i] + T.NORMAL[i] * side * (hw - 2)
            b = T.CENTER[(i + 6) % T.N] + T.NORMAL[(i + 6) % T.N] * side * (hw - 2)
            pygame.draw.line(surf, RED if (i // 6) % 2 else WHITE, self.px(a), self.px(b), max(2, int(3 * s)))
        rows = 6                                     # chequered start/finish line
        for r in range(rows):
            for c in range(2):
                lat = -hw + T.TRACK_WIDTH * (r + 0.5) / rows
                p = T.CENTER[0] + T.NORMAL[0] * lat + T.TANGENT[0] * (c * 3 - 1.5)
                half = T.TRACK_WIDTH / rows / 2
                corners = [p + T.NORMAL[0] * half * sx + T.TANGENT[0] * 1.5 * sy
                           for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                pygame.draw.polygon(surf, WHITE if (r + c) % 2 else (16, 16, 16), self.pts(corners))
        pygame.draw.rect(surf, HUD_BG, (0, 0, w, HUD_H))
        return surf

    def draw_car(self, car):
        c, s = np.cos(car.heading), np.sin(car.heading)
        fwd, side = np.array([c, s]), np.array([-s, c])
        body = [car.pos + fwd * 8 * a + side * 4.5 * b for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pygame.draw.polygon(self.screen, CAR, self.pts(body))
        cockpit = [car.pos + fwd * (2 + 3 * a) + side * 2.5 * b for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pygame.draw.polygon(self.screen, (20, 24, 34), self.pts(cockpit))

    def text(self, msg, pos, font=None, colour=TEXT, center=False):
        img = (font or self.font).render(msg, True, colour)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)

    def draw(self, env, action, total, message=None):
        self.screen.blit(self.track, (0, 0))
        self.draw_car(env.car)
        w = self.screen.get_width()
        self.text(f"TIME {env.time:4.1f} s", (16, 22))
        self.text(f"REWARD {total:.1f}", (int(w * 0.18), 22), colour=GOLD)
        self.text(f"WALL HITS {env.car.wall_hits}", (int(w * 0.40), 22))
        self.text(ACTION_NAMES[action], (int(w * 0.62), 22), colour=MUTED)
        self.text(f"{env.car.speed:3.0f} px/s", (int(w * 0.87), 22), colour=MUTED)
        if message:
            mid = (w // 2, HUD_H + (self.screen.get_height() - HUD_H) // 2)
            box = pygame.Surface((min(w - 20, 760), 100), pygame.SRCALPHA)
            box.fill(HUD_BG + (235,))
            self.screen.blit(box, box.get_rect(center=mid))
            self.text(message, (mid[0], mid[1] - 18), center=True)
            self.text("R = run again     ESC = quit", (mid[0], mid[1] + 20), colour=MUTED, center=True)
        pygame.display.flip()


def _show_window(agent, title):
    global pygame
    import pygame

    pygame.init()
    display = pygame.display.Info()
    scale = min(1.3, (display.current_w - 60) / (T.W - VIEW_X0), (display.current_h - HUD_H - 120) / T.H)
    screen = pygame.display.set_mode((int((T.W - VIEW_X0) * scale), int(T.H * scale) + HUD_H))
    pygame.display.set_caption(f"LLM Grand Prix: {title}")
    renderer = Renderer(screen, scale)
    clock = pygame.time.Clock()
    rewards, info = None, None

    def wants_restart():
        """Handle the keyboard. True if R was pressed."""
        restart = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                raise _Quit
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                restart = True
        return restart

    def on_frame(env, action, total):
        wants_restart()
        last.update(env=env, action=action)
        renderer.draw(env, action, total)
        clock.tick(60)

    last = {}
    try:
        while True:
            rewards, info = run_episode(agent, on_frame)
            result = describe(rewards, info)
            print(f"{title}: {result}")
            while not wants_restart():
                renderer.draw(last["env"], last["action"], sum(rewards), result)
                clock.tick(30)
    except _Quit:
        pygame.quit()
    return rewards, info
