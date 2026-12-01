"""Week 1, walkthrough 1.4: plot the laps you drove with play.py.

    python plot_laps.py
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

LAPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_laps.csv")

if not os.path.exists(LAPS_FILE):
    sys.exit("No laps found yet. Drive at least one lap with play.py first, then run this again.")

df = pd.read_csv(LAPS_FILE)
print(df.to_string(index=False))
print("Best lap:", df["lap_time"].min(), "seconds")

plt.plot(df["lap"], df["lap_time"], marker="o")
plt.axhline(df["lap_time"].min(), linestyle="--", label="Best lap = your benchmark")
plt.xlabel("Lap")
plt.ylabel("Lap time (s)")
plt.xticks(df["lap"])
plt.legend()
plt.show()
