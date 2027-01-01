"""LLM Grand Prix: the reinforcement-learning environment.

    from env import RaceEnv, ACTIONS

    env = RaceEnv()
    obs = env.reset()
    done = False
    while not done:
        action = 4                                   # an index into ACTIONS
        obs, reward, done, info = env.step(action)

Every call to step() is one decision. The chosen action is held for
ACTION_REPEAT physics steps (1/15 s), then you choose again.

You don't need to edit this file.
"""
import copy

import numpy as np

import track as T

# 9 actions: every combination of steer (left, straight, right) and throttle (brake, coast, accelerate)
ACTIONS = [(steer, throttle) for throttle in (1.0, 0.0, -1.0) for steer in (-1.0, 0.0, 1.0)]
ACTION_NAMES = [f"{t}+{s}" for t in ("accelerate", "coast", "brake") for s in ("left", "straight", "right")]

ACTION_REPEAT = 4            # physics steps per decision -> 15 decisions per second
MAX_TIME = 60.0              # seconds before an episode is cut off
STUCK_TIME = 3.0             # episode ends if the car makes no progress for this long

PROGRESS_SCALE = 0.1         # reward per px of track progress (full speed ~ +2.8 per step)
IMPACT_PENALTY = 5.0         # reward lost for each new wall impact
SCRAPE_PENALTY = 0.5         # reward lost for every step spent touching a wall
FINISH_BONUS = 50.0          # reward for completing the lap
TIME_PENALTY = 0.2           # reward lost every step, so dawdling never pays
STUCK_PENALTY = 20.0         # reward lost if the episode ends because the car stopped making progress


N_INPUTS = 21                # how many numbers to_vector gives you


def to_vector(obs):
    """The state as 21 numbers, all roughly between -1 and 1, which is what a neural network likes."""
    return np.concatenate([
        [obs["speed"] / 420.0],                 # 0 = standing still, 1 = top speed
        [obs["heading_error"]],                 # radians
        [obs["lateral_offset"] / 11.5],         # -1 and 1 = touching a wall
        [float(obs["hit_wall"])],
        obs["rays"] / 200.0,                    # 7 distance sensors
        obs["curvature_ahead"] * 30.0,          # the next 10 bends
    ]).astype(np.float32)


class RaceEnv:
    """One lap of the Grand Prix track from a standing start."""

    n_actions = len(ACTIONS)

    def __init__(self, max_time=MAX_TIME):
        self.max_time = max_time
        self.car = None

    def reset(self, start_lateral=0.0):
        """Start a new episode. start_lateral: grid position, px right of the centre line (-9 .. 9)."""
        self.car = T.Car(start_index=0, lateral=start_lateral)
        self.time = 0.0
        self.best_progress = 0.0
        self.last_gain_time = 0.0
        return self.car.observe()

    def peek(self, action):
        """The reward you would get for this action right now, without actually taking it."""
        return copy.deepcopy(self).step(action)[1]

    def step(self, action, on_frame=None):
        """Take one action. Returns (obs, reward, done, info).

        on_frame: only used by watch.py, to draw the car after every physics step.
        """
        steer, throttle = ACTIONS[int(action)]
        car = self.car
        before = car.progress
        hits_before = car.wall_hits
        scraping = 0
        for _ in range(ACTION_REPEAT):
            car.step(steer, throttle)
            scraping += car.hit_wall
            self.time += T.DT
            if on_frame:
                on_frame()
            if car.progress >= T.LAP_LENGTH:
                break

        reward = PROGRESS_SCALE * (car.progress - before)
        reward -= IMPACT_PENALTY * (car.wall_hits - hits_before)
        reward -= SCRAPE_PENALTY * (scraping > 0)
        reward -= TIME_PENALTY

        if car.progress > self.best_progress + 1.0:
            self.best_progress = car.progress
            self.last_gain_time = self.time

        finished = car.progress >= T.LAP_LENGTH
        stuck = self.time - self.last_gain_time > STUCK_TIME
        timeout = self.time >= self.max_time
        if finished:
            reward += FINISH_BONUS
        elif stuck:
            reward -= STUCK_PENALTY
        done = finished or stuck or timeout
        info = {"finished": finished, "stuck": stuck, "timeout": timeout,
                "lap_time": self.time if finished else None,
                "progress": max(0.0, car.progress) / T.LAP_LENGTH,
                "wall_hits": car.wall_hits}
        return car.observe(), reward, done, info
