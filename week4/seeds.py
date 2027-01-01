"""Week 4, walkthrough 4.5: is it really better, or just lucky?

    python seeds.py learning_rate=0.002

Trains the Week 3 settings and your settings with 3 seeds each, and compares them.
You can change several settings: python seeds.py learning_rate=0.002 gamma=0.99
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from dqn import SETTINGS, model_path, name_of, run

SEEDS = [0, 1, 2]


def late_score(log):
    """The average of the last 6 test scores, as in tune.py."""
    return float(np.mean(log["score"][-6:]))


def mean_and_spread(scores):
    """The average score, and the standard deviation: how far a typical score is from that average."""
    # TODO 1: work out the mean. Then for each score, square its distance from the mean.
    # The spread is the square root of the average of those squares.
    # Return both:  return mean, spread
    pass


def verdict(old, new):
    """"better" or "worse" if every new score beats or loses to every old one, otherwise "can't tell"."""
    # TODO 2: return "better" if the worst new score beats the best old score,
    # "worse" if the best new score is below the worst old score, and "can't tell" otherwise.
    pass


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    out = mean_and_spread([2.0, 4.0, 6.0, 8.0])
    if out is None:
        raise SystemExit("mean_and_spread() gave back None. Finish TODO 1.")
    if not np.allclose(out, [5.0, 5 ** 0.5]):
        raise SystemExit(f"For 2, 4, 6, 8 the mean is 5 and the spread 2.24, but got {out}. Check TODO 1.")
    answers = verdict([1, 2, 3], [4, 5, 6]), verdict([4, 5, 6], [1, 2, 3]), verdict([1, 2, 5], [4, 5, 6])
    if None in answers:
        raise SystemExit("verdict() gave back None. Finish TODO 2.")
    if answers != ("better", "worse", "can't tell"):
        raise SystemExit(f"verdict() should give better, worse, can't tell for the test scores, but gave {answers}. Check TODO 2.")


def read_changes(words):
    """Turn ["gamma=0.9"] into {"gamma": 0.9}."""
    changes = {}
    for word in words:
        key, _, value = word.partition("=")
        if key not in SETTINGS or not value:
            raise SystemExit(f"Can't read '{word}'. Write it like gamma=0.9. Settings: {', '.join(SETTINGS)}")
        changes[key] = type(SETTINGS[key])(value.replace("_", ""))
    return changes


if __name__ == "__main__":
    check()
    changes = read_changes(sys.argv[1:])
    if name_of(changes) == "base":
        raise SystemExit("Add at least one changed setting, for example: learning_rate=0.002")
    scores = {}
    for i, setup in enumerate(({}, changes)):
        name = name_of(setup)
        logs = [run(seed=seed, **setup) for seed in SEEDS]
        scores[name] = [late_score(log) for log in logs]
        curves = np.array([log["score"] for log in logs])
        plt.plot(logs[0]["step"], curves.mean(axis=0), color=f"C{i}", label=f"{name} (average)")
        plt.fill_between(logs[0]["step"], curves.min(axis=0), curves.max(axis=0), color=f"C{i}", alpha=0.2)
        best = max(range(len(SEEDS)), key=lambda i: max(logs[i]["score"]))
        print(f"  best car: {os.path.relpath(model_path(name, SEEDS[best]))}")
    print()
    for name, values in scores.items():
        mean, spread = mean_and_spread(values)
        print(f"{name}: late scores {', '.join(f'{v:.1f}' for v in values)}  ->  {mean:.1f} ± {spread:.1f}")
    old, new = scores.values()
    print("Your settings against the Week 3 settings:", verdict(old, new))
    plt.xlabel("Training steps")
    plt.ylabel("Test score")
    plt.title("Average of 3 seeds. The shaded part goes from the worst to the best.")
    plt.legend()
    plt.show()
