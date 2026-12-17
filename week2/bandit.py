"""Week 2, walkthrough 2.3: exploration vs exploitation with a 5-armed bandit.

    python bandit.py

You have 5 sets of tyres. Each one gains you a different amount of time per lap
on average, but every lap is noisy. You don't know the averages. Find the best set!
"""
import matplotlib.pyplot as plt
import numpy as np

TRUE_GAIN = np.array([0.2, 0.5, 1.0, 0.7, 0.1])     # secret! the agent never sees this
N_TYRES = len(TRUE_GAIN)
LAPS = 1000
RUNS = 200                                          # repeat and average, so luck cancels out


def drive_lap(tyre, rng):
    """Seconds gained on one lap with this set of tyres (average + noise)."""
    return rng.normal(TRUE_GAIN[tyre], 1.0)


def choose(Q, epsilon, rng):
    """Epsilon-greedy: explore with probability epsilon, otherwise take the best so far."""
    # TODO 1: if rng.random() is below epsilon, return a random tyre (0 to N_TYRES - 1).
    # Otherwise return the tyre with the highest Q.
    pass


def update(Q, counts, tyre, reward):
    """Move our estimate for this tyre towards the reward we just got."""
    # TODO 2: add 1 to counts[tyre], then
    # new Q = old Q + (reward - old Q) / counts[tyre]
    pass


def run(epsilon, seed):
    """One run of 1000 laps. Returns the reward of every lap and the final estimates."""
    rng = np.random.default_rng(seed)
    Q = np.zeros(N_TYRES)                           # our estimate of each tyre's average gain
    counts = np.zeros(N_TYRES)                      # how often we tried each tyre
    rewards = np.zeros(LAPS)
    for lap in range(LAPS):
        tyre = choose(Q, epsilon, rng)
        if tyre is None:
            raise SystemExit("choose() gave back None. Finish TODO 1, then run this again.")
        rewards[lap] = drive_lap(tyre, rng)
        update(Q, counts, tyre, rewards[lap])
        if counts.sum() != lap + 1:
            raise SystemExit("counts isn't going up by 1 per lap. Finish TODO 2, then run this again.")
    return rewards, Q, counts


if __name__ == "__main__":
    _, Q, counts = run(epsilon=0.1, seed=3)
    print("One run with epsilon = 0.1")
    print("  true averages:", TRUE_GAIN)
    print("  our estimates:", Q.round(2))
    print("  laps on each: ", counts.astype(int))
    print()

    print(f"Average over {RUNS} runs (this takes a few seconds)")
    for epsilon in (0.0, 0.01, 0.1, 0.5):
        rewards = np.mean([run(epsilon, seed)[0] for seed in range(RUNS)], axis=0)
        print(f"  epsilon {epsilon:<4}  mean gain per lap: {rewards.mean():.2f}   last 100 laps: {rewards[-100:].mean():.2f}")
        smooth = np.convolve(rewards, np.ones(20) / 20, mode="valid")       # moving average from Week 1
        plt.plot(np.arange(20, LAPS + 1), smooth, label=f"epsilon = {epsilon}")

    plt.axhline(TRUE_GAIN.max(), color="grey", linestyle="--", label="always the best tyre")
    plt.xlabel("Lap")
    plt.ylabel("Seconds gained per lap")
    plt.title("Too little exploring gets stuck, too much wastes laps")
    plt.legend(loc="lower right")
    plt.show()
