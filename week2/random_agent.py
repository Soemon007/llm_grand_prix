"""Week 2, walkthrough 2.1: the car as an RL problem, and a random driver.

    python random_agent.py           watch it drive
    python random_agent.py --fast    just print the result
"""
import numpy as np

from env import ACTION_NAMES, RaceEnv
from watch import show

rng = np.random.default_rng(seed=0)


def random_agent(env, obs):
    """Pick one of the 9 actions at random, ignoring the state completely."""
    # TODO: return a random whole number from 0 to 8.
    # Hint: rng.integers(...) from Week 1, and env.n_actions is 9.
    pass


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
