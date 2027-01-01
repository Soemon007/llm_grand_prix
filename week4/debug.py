"""Week 4, walkthrough 4.2: find out what's going on inside your training.

    python debug.py mystery                      4 training runs, 3 of them broken
    python debug.py q                            check the Q-values of the car in dqn_model.pt
    python debug.py q runs/base_seed0.pt         check another car
    python debug.py q runs/gamma_0.9_seed0.pt 0.9    add gamma if you trained with a different one
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from dqn import SETTINGS, load, q_values
from env import RaceEnv, to_vector

WEEK4 = os.path.dirname(os.path.abspath(__file__))


def smooth(values, window):
    """Moving average: every point becomes the average of `window` neighbours."""
    # TODO 1: this is the moving average from Week 1. Use np.convolve with
    # np.ones(window) / window  and  mode="valid", and return the result.
    pass


def returns_along_the_lap(rewards, gamma):
    """The discounted return from every step of the lap to the end."""
    returns = np.zeros(len(rewards))
    # TODO 2: the backwards trick from Week 2. Start with G = 0.0 and go through the
    # steps from last to first:  for t in reversed(range(len(rewards))):
    # Each time, G = reward + gamma * G. Store it in returns[t].
    return returns


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    out = smooth([1.0, 2.0, 3.0, 4.0], 2)
    if out is None:
        raise SystemExit("smooth() gave back None. Finish TODO 1.")
    if len(out) != 3 or not np.allclose(out, [1.5, 2.5, 3.5]):
        raise SystemExit(f"Smoothing 1, 2, 3, 4 with window 2 should give 1.5, 2.5, 3.5, but got {out}. Check TODO 1.")
    out = returns_along_the_lap([1.0, 0.0, 10.0], 0.5)
    if not np.any(out):
        raise SystemExit("returns_along_the_lap() is all zeros. Finish TODO 2.")
    if not np.allclose(out, [3.5, 5.0, 10.0]):
        raise SystemExit(f"Rewards 1, 0, 10 with gamma 0.5 should give 3.5, 5, 10, but got {out}. Check TODO 2.")


def mystery():
    """Plot the 4 mystery runs."""
    with open(os.path.join(WEEK4, "mystery_runs.json")) as f:
        runs = json.load(f)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True)
    for column, (name, log) in enumerate(runs.items()):
        top, bottom = axes[0, column], axes[1, column]
        top.plot(log["step"], log["score"], alpha=0.3)
        top.plot(log["step"][2:-2], smooth(log["score"], 5), color="C0")
        top.set_title(f"Run {name}")
        top.set_ylim(-150, 230)
        bottom.plot(log["step"], log["mean_q"], color="C1")
        bottom.set_xlabel("Training steps")
    axes[0, 0].set_ylabel("Test score")
    axes[1, 0].set_ylabel("Average Q-value")
    fig.tight_layout()
    plt.show()


def q_check(model_file, gamma=SETTINGS["gamma"]):
    """Compare what the network promises with what the car really gets."""
    net, env = load(model_file), RaceEnv()
    state, done, promised, rewards, info = to_vector(env.reset()), False, [], [], {}
    while not done:
        q = q_values(net, state)
        promised.append(q.max())
        obs, reward, done, info = env.step(int(np.argmax(q)))
        state = to_vector(obs)
        rewards.append(reward)
    real = returns_along_the_lap(rewards, gamma)
    print(f"average promised by the network: {np.mean(promised):6.1f}")
    print(f"average really collected:        {np.mean(real):6.1f}")
    seconds = np.arange(len(real)) / 15                     # 15 decisions per second
    plt.plot(seconds, promised, label="promised: highest Q-value")
    plt.plot(seconds, real, label="real: discounted return from here")
    plt.xlabel("Time in the lap (s)")
    plt.ylabel("Value")
    plt.title("Does the network know what's coming?")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    check()
    words = sys.argv[1:]
    if words[:1] == ["mystery"]:
        mystery()
    elif words[:1] == ["q"]:
        q_check(words[1] if len(words) > 1 else "dqn_model.pt",
                float(words[2]) if len(words) > 2 else SETTINGS["gamma"])
    else:
        print("All checks passed. Now run it with the word mystery or q after the file name.")
