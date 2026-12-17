"""SOLUTION. Week 2, walkthrough 2.4: a driver that always grabs the best immediate reward.

    python solutions/greedy_agent.py           watch it drive
    python solutions/greedy_agent.py --fast    just print the result
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # find env.py and watch.py

import numpy as np

from env import ACTION_NAMES, RaceEnv
from watch import run_episode, show


def greedy_agent(env, obs):
    """Try all 9 actions one step ahead and take the one with the highest reward."""
    rewards = [env.peek(action) for action in range(env.n_actions)]
    return int(np.argmax(rewards))


def print_choices(env, when):
    print(when)
    for action, name in enumerate(ACTION_NAMES):
        print(f"  {name:20} immediate reward {env.peek(action):6.2f}")


if __name__ == "__main__":
    env = RaceEnv()
    env.reset()
    print_choices(env, "On the start line:")
    run_episode(greedy_agent, env=env)
    env.last_gain_time = env.time        # leave out the -20 "got stuck" penalty, so we see what it saw before
    print_choices(env, "Where the greedy agent ended up:")
    print()

    show(greedy_agent, "Greedy agent")
