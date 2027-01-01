"""SOLUTION. Week 4, walkthrough 4.1: race your car against a bot.

    python solutions/race.py bronze                         race the car in dqn_model.pt
    python solutions/race.py silver runs/base_seed0.pt      race another car
    python solutions/race.py bronze --fast                  just print the result

A race is 3 laps, one from the left, the centre and the right of the grid.
You win if your car finishes all three and its average lap is faster than the bot's.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # find dqn.py and ghost.py

import numpy as np

from dqn import GRID_SLOTS, drive, load
from ghost import ghost_times, show_race


def gap(mine, bot):
    """How many seconds faster we are on average. Negative = we lose. None = we didn't finish every lap."""
    if None in mine.values():
        return None
    return float(np.mean(list(bot.values())) - np.mean(list(mine.values())))


def my_times(net):
    """Drive one lap from each grid slot. Returns {"left": time, "centre": time, "right": time}."""
    times = {}
    for slot, lateral in GRID_SLOTS.items():
        rewards, info = drive(net, lateral)
        times[slot] = info["lap_time"]                      # None if the car didn't finish
    return times


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    bot = {"left": 12.0, "centre": 11.0, "right": 13.0}
    if gap({"left": 11.0, "centre": 10.0, "right": 9.0}, bot) is None:
        raise SystemExit("gap() gave back None for a car that finished all 3 laps. Finish TODO 1.")
    if not np.isclose(gap({"left": 11.0, "centre": 10.0, "right": 9.0}, bot), 2.0):
        raise SystemExit("Our laps average 10 s and the bot's 12 s, so gap() should give 2.0. Check TODO 1.")
    if gap({"left": 11.0, "centre": None, "right": 9.0}, bot) is not None:
        raise SystemExit("If any of our laps is None, gap() should return None. Check TODO 1.")


def race(net, bot_name):
    """Race a bot, print the result, and return the gap."""
    mine, bot = my_times(net), ghost_times(bot_name)
    if set(mine) != set(GRID_SLOTS):
        raise SystemExit("my_times() should have a lap time for left, centre and right. Finish TODO 2.")
    print(f"{'start':8} {'you':>8} {bot_name:>8}")
    for slot in GRID_SLOTS:
        you = f"{mine[slot]:.2f} s" if mine[slot] else "DNF"
        print(f"{slot:8} {you:>8} {bot[slot]:6.2f} s")
    seconds = gap(mine, bot)
    if seconds is None:
        print("You lose: your car has to finish all 3 laps. (DNF = did not finish)")
    elif seconds > 0:
        print(f"You WIN by {seconds:.2f} s per lap!")
    else:
        print(f"You lose by {-seconds:.2f} s per lap.")
    return seconds


if __name__ == "__main__":
    check()
    words = [a for a in sys.argv[1:] if not a.startswith("--")]
    bot_name = words[0] if words else "bronze"
    net = load(words[1] if len(words) > 1 else "dqn_model.pt")
    race(net, bot_name)
    if "--fast" not in sys.argv:
        show_race(net, bot_name)
