"""SOLUTION. Week 2, walkthrough 2.1: the car as an RL problem, and a random driver.

    python solutions/random_agent.py           watch it drive
    python solutions/random_agent.py --fast    just print the result
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # find env.py and watch.py

import numpy as np

from env import ACTION_NAMES, RaceEnv
from watch import show

rng = np.random.default_rng(seed=0)


def random_agent(env, obs):
    """Pick one of the 9 actions at random, ignoring the state completely."""
    return int(rng.integers(env.n_actions))


if __name__ == "__main__":
    # Take one step by hand, to see what state, action and reward look like
    env = RaceEnv()
    obs = env.reset()
    print("STATE: what the car sees")
    for name, value in obs.items():
        print(f"  {name:16}", value if name == "hit_wall" else np.round(value, 3).tolist())

    action = 1
    obs, reward, done, info = env.step(action)
    print(f"ACTION {action} ({ACTION_NAMES[action]})")
    print(f"REWARD {reward:.2f}")
    print(f"DONE   {done}")
    print()

    show(random_agent, "Random agent")
