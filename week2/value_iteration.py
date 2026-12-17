"""Week 2, walkthrough 2.5: value iteration on a tiny race track.

    python value_iteration.py

    #  wall     S  start     F  finish (+10)     G  gravel (-1)
"""
import matplotlib.pyplot as plt
import numpy as np

TRACK = ["########",
         "#......#",
         "#.####.#",
         "#.####.#",
         "#S.GG.F#",
         "########"]
ROWS, COLS = len(TRACK), len(TRACK[0])
START = (4, 1)

MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # up, right, down, left
ARROWS = "↑→↓←"


def step(state, action):
    """The model: where does this action lead, and what reward does it give?"""
    row, col = state[0] + MOVES[action][0], state[1] + MOVES[action][1]
    square = TRACK[row][col]
    if square == "#":
        return state, -1.0, False                   # hit the wall: stay where you are
    if square == "F":
        return (row, col), 10.0, True               # finished
    if square == "G":
        return (row, col), -1.0, False              # gravel
    return (row, col), 0.0, False


STATES = [(r, c) for r in range(ROWS) for c in range(COLS) if TRACK[r][c] not in "#F"]


def sweep(Q, gamma):
    """Update every Q-value once. Returns the new table."""
    new_Q = Q.copy()
    for state in STATES:
        for action in range(4):
            next_state, reward, done = step(state, action)
            # TODO: work out the target and store it in new_Q[state][action].
            # If done:  target = reward
            # If not:   target = reward + gamma * (best Q-value in next_state)
            # Hint: Q[next_state] holds the 4 Q-values of next_state, so use .max()
            pass
    return new_Q


def value_iteration(gamma, tolerance=1e-6):
    """Sweep until nothing changes. Returns the table after every sweep."""
    history = [np.zeros((ROWS, COLS, 4))]
    for _ in range(1000):                           # far more than it needs
        history.append(sweep(history[-1], gamma))
        if np.abs(history[-1] - history[-2]).max() < tolerance:
            break
    return history


def best_route(Q, max_moves=20):
    """Follow the best action from the start."""
    state, route, done = START, "", False
    while not done and len(route) < max_moves:
        action = int(np.argmax(Q[state]))
        state, _, done = step(state, action)
        route += ARROWS[action]
    return route + ("  finish!" if done else "  ...never finishes")


def draw(ax, Q, title):
    """Colour = value of the square (its best Q-value). Arrow = best action."""
    V = np.full((ROWS, COLS), np.nan)
    for r, c in STATES:
        V[r, c] = Q[r, c].max()
    ax.imshow(V, cmap="YlGn", vmin=0, vmax=12)
    for r in range(ROWS):
        for c in range(COLS):
            if TRACK[r][c] == "#":
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#33363d"))
            elif TRACK[r][c] == "F":
                ax.text(c, r, "FINISH", ha="center", va="center", fontsize=7, weight="bold")
            else:
                label = {"S": "start\n", "G": "gravel\n"}.get(TRACK[r][c], "")
                arrow = ARROWS[int(np.argmax(Q[r, c]))] if V[r, c] > 0 else ""
                ax.text(c, r, f"{label}{V[r, c]:.1f} {arrow}", ha="center", va="center", fontsize=7)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


if __name__ == "__main__":
    history = value_iteration(gamma=0.9)
    Q = history[-1]
    if not Q.any():
        raise SystemExit("Every Q-value is still 0. Finish the TODO in sweep(), then run this again.")

    print(f"gamma = 0.9: values stopped changing after {len(history) - 1} sweeps")
    print("Q-values at the start (up, right, down, left):", Q[START].round(2))
    print()
    print("Best route from the start:")
    for gamma in (0.5, 0.9, 0.99):
        print(f"  gamma {gamma:<4}  {best_route(value_iteration(gamma)[-1])}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, n in zip(axes.flat, (1, 3, 6, len(history) - 1)):
        draw(ax, history[n], f"After {n} sweep{'s' if n > 1 else ''}")
    fig.suptitle("Values spread backwards from the finish (gamma = 0.9)")
    plt.tight_layout()
    plt.show()
