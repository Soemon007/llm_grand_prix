"""Week 4, walkthrough 4.3: change one setting at a time and see what it does.

    python tune.py learning_rate
    python tune.py gamma
    python tune.py epsilon_steps

Trains one car per value and draws all the learning curves in one plot.
Finished runs are saved in the runs folder, so you can stop with Ctrl + C and carry on later.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from dqn import SETTINGS, run

# The values to try. The middle one is always the Week 3 setting. Add your own!
VALUES = {
    "learning_rate": [0.0001, 0.0005, 0.002],
    "gamma": [0.9, 0.98, 0.995],
    "epsilon_steps": [10_000, 30_000, 50_000],
}


def try_values(setting, values, run=run):
    """Train one car per value. Everything else stays the same. Returns {value: log}."""
    logs = {}
    # TODO 1: for each value, train a car with  run(**{setting: value})
    # and store what it gives back in logs[value].
    # (With setting = "gamma" and value = 0.9, that's the same as run(gamma=0.9).)
    return logs


def late_score(log):
    """How good the car is once it has settled: the average of its last 6 test scores."""
    # TODO 2: return the average of the last 6 numbers in log["score"].
    pass


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    asked = []

    def fake_run(**changes):
        asked.append(changes)
        return {"score": [0.0]}

    logs = try_values("gamma", [0.5, 0.7], fake_run)
    if not logs:
        raise SystemExit("try_values() didn't give back any logs. Finish TODO 1.")
    if asked != [{"gamma": 0.5}, {"gamma": 0.7}] or list(logs) != [0.5, 0.7]:
        raise SystemExit("try_values() should call run once per value, changing only that setting. Check TODO 1.")
    score = late_score({"score": [-100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    if score is None:
        raise SystemExit("late_score() gave back None. Finish TODO 2.")
    if not np.isclose(score, 3.5):
        raise SystemExit(f"The last 6 scores are 1 to 6, so late_score() should give 3.5, but got {score}. Check TODO 2.")


if __name__ == "__main__":
    check()
    setting = sys.argv[1] if len(sys.argv) > 1 else "learning_rate"
    if setting not in VALUES:
        raise SystemExit(f"Pick one of: {', '.join(VALUES)}. Or add your own setting to VALUES.")
    print(f"Changing {setting}. Everything else stays at the Week 3 settings.")
    logs = try_values(setting, VALUES[setting])
    print()
    print(f"{setting:>14} {'best score':>12} {'late score':>12}")
    for value, log in logs.items():
        note = "  <- Week 3" if value == SETTINGS[setting] else ""
        print(f"{value:>14} {max(log['score']):12.1f} {late_score(log):12.1f}{note}")
        plt.plot(log["step"], log["score"], label=f"{setting} = {value}")
    plt.xlabel("Training steps")
    plt.ylabel("Test score")
    plt.title(f"What does {setting} do?")
    plt.legend()
    plt.show()
