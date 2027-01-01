"""SOLUTION. Week 4, walkthrough 4.4: DQN against Q-learning.

    python solutions/compare.py

Both cars get the same track, the same rewards and the same test: 3 laps, one per grid slot.
Training Q-learning takes a few minutes. Both runs are saved, so the second time is instant.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # find dqn.py

import matplotlib.pyplot as plt

import dqn
import q_learning


def steps_to_finish(log):
    """The first training step where the car finished all 3 test laps, or None if it never did."""
    for step, finished in zip(log["step"], log["finished"]):
        if finished == 3:
            return step
    return None


def best_lap(log):
    """The fastest average lap time of any test, or None. Tests with a DNF have the lap time None."""
    times = [t for t in log["lap_time"] if t is not None]
    return min(times) if times else None


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    log = {"step": [100, 200, 300, 400], "finished": [0, 2, 3, 3], "lap_time": [None, None, 15.0, 12.0]}
    never = {"step": [100, 200], "finished": [0, 2], "lap_time": [None, None]}
    if steps_to_finish(log) is None:
        raise SystemExit("steps_to_finish() gave back None for a car that finished. Finish TODO 1.")
    if steps_to_finish(log) != 300 or steps_to_finish(never) is not None:
        raise SystemExit("steps_to_finish() should give the first step with 3 laps finished, or None. Check TODO 1.")
    if best_lap(log) is None:
        raise SystemExit("best_lap() gave back None for a car that finished. Finish TODO 2.")
    if best_lap(log) != 12.0 or best_lap(never) is not None:
        raise SystemExit("best_lap() should give the smallest lap time that isn't None, or None. Check TODO 2.")


if __name__ == "__main__":
    check()
    logs = {"DQN": dqn.run(), "Q-learning": q_learning.run()}
    print()
    print(f"{'':12} {'first 3 finishes':>18} {'best average lap':>18}")
    for name, log in logs.items():
        steps, lap = steps_to_finish(log), best_lap(log)
        print(f"{name:12} {f'{steps:,} steps' if steps else 'never':>18} {f'{lap:.2f} s' if lap else 'none':>18}")
        plt.plot(log["step"], log["score"], label=name)
    plt.xlabel("Training steps (decisions made)")
    plt.ylabel("Test score")
    plt.title("DQN learns from far less driving")
    plt.legend()
    plt.show()
