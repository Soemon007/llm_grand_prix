"""Week 2, walkthrough 2.2: turn a list of rewards into one number, the return.

    python returns.py
"""
import numpy as np


def compute_return(rewards, gamma):
    """Discounted return: r0 + gamma * r1 + gamma^2 * r2 + ..."""
    # TODO: start with G = 0 and loop over the rewards BACKWARDS (hint: reversed(rewards)).
    # At each reward, the new G is that reward plus gamma times the old G.
    pass


def check(rewards, gamma, expected):
    answer = compute_return(rewards, gamma)
    if answer is None:
        raise SystemExit("compute_return gave back None. Finish the TODO, then run this again.")
    mark = "[ok]" if np.isclose(answer, expected) else "[X] "
    print(f"{mark} rewards={rewards} gamma={gamma}: you got {answer:.3f}, expected {expected:.3f}")


if __name__ == "__main__":
    check([1, 1, 1], 1.0, 3.0)
    check([1, 1, 1], 0.5, 1.75)
    check([0, 0, 10], 0.9, 8.1)
    check([5, -20, 0], 0.9, -13.0)

    # The same future reward is worth less the further away it is
    print()
    print("A finish bonus of +50, seen from different distances:")
    for seconds in (1, 3, 10):
        steps = seconds * 15                        # the car makes 15 decisions per second
        rewards = [0] * (steps - 1) + [50]
        values = [f"gamma {g}: {compute_return(rewards, g):6.2f}" for g in (0.9, 0.98, 0.99)]
        print(f"  {seconds:2} s away   " + "   ".join(values))
