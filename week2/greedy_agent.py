"""Week 2, walkthrough 2.4: a driver that always grabs the best immediate reward.

    python greedy_agent.py           watch it drive
    python greedy_agent.py --fast    just print the result
"""
import numpy as np

from env import ACTION_NAMES, RaceEnv
from watch import run_episode, show


def greedy_agent(env, obs):
    """Try all 9 actions one step ahead and take the one with the highest reward."""
    # TODO: make a list with the reward of each action, using env.peek(action).
    # peek tells you the reward without really moving the car.
    # Then return the position of the biggest one (hint: np.argmax).
    pass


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
