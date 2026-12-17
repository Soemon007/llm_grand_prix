# Week 2: Learning the Track

This week you learn the ideas behind reinforcement learning (RL), and write a small program for each one. By the end you'll know every piece of Q-learning, which you build in Week 3.

The theory is on the Notion page. Read each section there first, then do the matching file here.

Haven't done the setup yet? Do the [setup in the main README](../README.md#setup) first. If you downloaded the project in Week 1, download it again to get this folder.

## Step 1. Go into the week2 folder

Open a terminal in the project folder (see [Step 2 of the setup](../README.md#step-2-open-a-terminal-in-the-project-folder)), then type:

```bash
cd week2
```

## Step 2. Do the exercises in order

Open each file in VS Code, find the `TODO`, replace `pass` with your code, save, and run it.

| Section | File | What you write |
| --- | --- | --- |
| 2.1 | `random_agent.py` | A driver that picks random actions |
| 2.2 | `returns.py` | A function that adds up discounted rewards |
| 2.3 | `bandit.py` | An epsilon-greedy agent that finds the best tyres |
| 2.4 | `greedy_agent.py` | A driver that grabs the best immediate reward |
| 2.5 | `value_iteration.py` | Value iteration on a tiny race track |

To run a file, for example the first one:

Windows:

```bash
py random_agent.py
```

Mac:

```bash
python3 random_agent.py
```

If a `TODO` isn't finished, the program tells you so.

The two drivers open a window so you can watch them. Press **R** to run again and **ESC** to quit. To skip the window and only print the result, add `--fast`, like this: `python3 random_agent.py --fast`.

## Stuck?

The finished versions are in the `solutions` folder. Try for at least 20 minutes before you look. You can run them too: `python3 solutions/random_agent.py` (Windows: `py solutions/random_agent.py`).

## Files you don't need to edit

| File | What it is |
| --- | --- |
| `env.py` | The RL environment: the 9 actions, the rewards, and when an episode ends |
| `track.py` | The race track and the car physics, same as Week 1 |
| `watch.py` | Opens the window and runs your driver |
