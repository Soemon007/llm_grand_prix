"""Week 3, walkthroughs 3.1 and 3.2: Q-learning with a table.

    python q_learning.py            train, save the table and plot the learning curve
    python q_learning.py --watch    watch the saved table drive

The table is a dictionary: Q[state] is a list of 9 Q-values, one per action.
"""
import os
import pickle
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from env import RaceEnv
from watch import describe, run_episode, show

EPISODES = 1000
ALPHA = 0.2                  # step size
GAMMA = 0.98                 # how much the future counts
EPSILON_DECAY = 0.99         # epsilon is multiplied by this after every episode
EPSILON_END = 0.02           # never explore less than this
TEST_EVERY = 50              # how often to drive one lap without exploring
SEED = 0
SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q_table.pkl")

# Where one bucket ends and the next begins
HEADING_EDGES = [-0.3, -0.1, -0.03, 0.03, 0.1, 0.3]    # rad: pointing left ... pointing right
LATERAL_EDGES = [-7, -2.5, 2.5, 7]                     # px: left side ... right side of the track
SPEED_EDGES = [80, 160, 240, 320]                      # px/s: slow ... fast
BEND_EDGES = [-0.02, -0.006, 0.006, 0.02]              # the bend 80 px ahead: sharp left ... sharp right
SHARPEST_EDGES = [0.006, 0.015, 0.03]                  # sharpest bend 120 to 280 px ahead: straight ... hairpin


def bucket(value, edges):
    """Which bucket is this value in? 0 = below the first edge, len(edges) = above the last."""
    return int(np.searchsorted(edges, value))


def get_state(obs):
    """Squeeze the car's readings into 5 small whole numbers."""
    bends = obs["curvature_ahead"]
    # TODO 1: return a tuple of 5 bucket numbers, in this order:
    #   obs["heading_error"]             with HEADING_EDGES
    #   obs["lateral_offset"]            with LATERAL_EDGES
    #   obs["speed"]                     with SPEED_EDGES
    #   bends[1]                         with BEND_EDGES
    #   np.max(np.abs(bends[2:7]))       with SHARPEST_EDGES
    # The first one is bucket(obs["heading_error"], HEADING_EDGES).
    pass


def q_values(Q, state):
    """The 9 Q-values of a state. A state we've never seen starts with zeros."""
    if state not in Q:
        Q[state] = np.zeros(RaceEnv.n_actions)
    return Q[state]


def choose(Q, state, epsilon, rng):
    """Epsilon-greedy: explore with probability epsilon, otherwise take the best action."""
    # TODO 2: the same idea as choose() in Week 2's bandit.py.
    # A random action is int(rng.integers(RaceEnv.n_actions)).
    # The 9 Q-values of this state are q_values(Q, state).
    pass


def update(Q, state, action, reward, next_state, done):
    """The Q-learning update: move Q(s, a) a step towards r + gamma * max Q(s', a')."""
    # TODO 3:
    # 1. target = reward. If the episode isn't done, add GAMMA times the highest
    #    Q-value of next_state.
    # 2. values = q_values(Q, state). Then move values[action] towards the target:
    #    new = old + ALPHA * (target - old)
    pass


def as_agent(Q):
    """Wrap a table so that watch.py can drive with it."""
    return lambda env, obs: int(np.argmax(q_values(Q, get_state(obs))))


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    obs = RaceEnv().reset()
    obs.update(speed=200.0, heading_error=-0.2, lateral_offset=8.0)
    obs["curvature_ahead"] = np.array([0, 0.01, 0, 0, -0.02, 0, 0, 0, 0, 0])
    state = get_state(obs)
    if state is None:
        raise SystemExit("get_state() gave back None. Finish TODO 1.")
    if tuple(state) != (1, 4, 2, 3, 2):
        raise SystemExit(f"get_state() gave {state} for the test car, but it should be (1, 4, 2, 3, 2). Check TODO 1.")

    rng = np.random.default_rng(0)
    Q = {"a": np.array([0, 0, 5.0, 0, 0, 0, 0, 0, 0]), "b": np.array([0, 10.0, 0, 0, 0, 0, 0, 0, 0])}
    picks = [choose(Q, "a", 1.0, rng) for _ in range(200)]
    if None in picks:
        raise SystemExit("choose() gave back None. Finish TODO 2.")
    if len(set(picks)) < 9 or choose(Q, "a", 0.0, rng) != 2:
        raise SystemExit("choose() should be random when epsilon is 1 and take the best action when it's 0. Check TODO 2.")

    update(Q, "a", 2, 1.0, "b", False)
    if Q["a"][2] == 5.0:
        raise SystemExit("update() didn't change Q(s, a). Finish TODO 3.")
    if not np.isclose(Q["a"][2], 6.16):
        raise SystemExit(f"update() gave {Q['a'][2]:.2f} for the test step, but it should be 6.16. Check TODO 3.")
    update(Q, "b", 1, 0.0, "a", True)
    if not np.isclose(Q["b"][1], 8.0):
        raise SystemExit("When done is True there is no future, so the target is just the reward. Check TODO 3.")


def train():
    rng = np.random.default_rng(SEED)
    env = RaceEnv()
    Q, epsilon = {}, 1.0
    best_reward, history = -np.inf, []
    start = time.time()

    for episode in range(1, EPISODES + 1):
        state, done = get_state(env.reset()), False
        while not done:
            action = choose(Q, state, epsilon, rng)
            obs, reward, done, info = env.step(action)
            next_state = get_state(obs)
            update(Q, state, action, reward, next_state, done)
            state = next_state
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        if episode % TEST_EVERY == 0:                       # a test lap with no exploring
            rewards, info = run_episode(as_agent(Q))
            history.append((episode, sum(rewards)))
            print(f"episode {episode:4}  epsilon {epsilon:.2f}  {len(Q):4} states  {time.time() - start:4.0f} s  "
                  f"test lap: {describe(rewards, info)}", flush=True)
            if sum(rewards) > best_reward:                  # keep the best driver, not the last one
                best_reward = sum(rewards)
                with open(SAVE_FILE, "wb") as f:
                    pickle.dump(Q, f)
    return history


def load():
    if not os.path.exists(SAVE_FILE):
        raise SystemExit("There's no saved table yet. Train first: run this file without --watch.")
    with open(SAVE_FILE, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    if "--watch" not in sys.argv:
        check()
        print("All checks passed. Training...")
        history = train()
        rewards, info = run_episode(as_agent(load()))
        print("Best test lap:", describe(rewards, info))
        plt.plot(*zip(*history), marker="o")
        plt.xlabel("Episode")
        plt.ylabel("Total reward of the test lap")
        plt.title("Q-learning curve")
        plt.show()
    else:
        show(as_agent(load()), "Q-learning")
