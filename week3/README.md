# Week 3: Teaching the Car to Drive

This week your car learns to drive by itself. First you write Q-learning, which stores what it learns in a table. Then you write DQN, which uses a neural network instead.

The theory is on the Notion page. Read each section there first, then do the matching file here.

Haven't done the setup yet? Do the [setup in the main README](../README.md#setup) first. If you downloaded the project in an earlier week, download it again to get this folder.

## Step 1. Go into the week3 folder

Open a terminal in the project folder (see [Step 2 of the setup](../README.md#step-2-open-a-terminal-in-the-project-folder)), then type:

```bash
cd week3
```

## Step 2. Install PyTorch

PyTorch is the library we use for neural networks. You need it from section 3.3 onwards. The download is about 130 MB.

Windows:

```bash
py -m pip install torch
```

Mac:

```bash
python3 -m pip install torch
```

Check that it works. This should print a version number:

Windows:

```bash
py -c "import torch; print(torch.__version__)"
```

Mac:

```bash
python3 -c "import torch; print(torch.__version__)"
```

If pip says `No matching distribution found`, check two things:

- **Your Python version.** PyTorch needs Python 3.11 or newer.
- **Your Mac.** New PyTorch versions only support Macs with an Apple chip (M1 or later) and macOS 14 or newer. Click the Apple menu, then About This Mac. If it says Intel, tell your mentor. You can still do sections 3.1 and 3.2.

## Step 3. Do the exercises in order

Open each file in VS Code, find the `TODO`s, replace `pass` with your code, save, and run it. In `q_network.py` there's no `pass`. You add the layers under the `TODO`.

| Section | File | What you write |
| --- | --- | --- |
| 3.1 | `q_learning.py`, TODO 1 | Buckets that turn the car's readings into a state |
| 3.2 | `q_learning.py`, TODOs 2 and 3 | Epsilon-greedy and the Q-learning update |
| 3.3 | `q_network.py` | A neural network that predicts Q-values |
| 3.4 | `replay_buffer.py` | A memory of past driving |
| 3.5 | `dqn.py` | The targets and the target network |

`dqn.py` uses your `q_network.py` and `replay_buffer.py`, so finish those first.

To run a file, for example the first one:

Windows:

```bash
py q_learning.py
```

Mac:

```bash
python3 q_learning.py
```

Every file checks your code before it does anything else. If a `TODO` is missing or wrong, it tells you which one.

## Step 4. Watch your car

`q_learning.py` and `dqn.py` train when you run them. On an M5 Mac, Q-learning took about 2 and a half minutes and DQN took under 1 minute. Older laptops need longer. The program prints a test lap every so often, so you can see how it's doing. Press **Ctrl + C** to stop early.

When training ends you get a learning curve. Close that window to finish. The best car is saved, and you can watch it with `--watch`:

Windows:

```bash
py q_learning.py --watch
```

Mac:

```bash
python3 q_learning.py --watch
```

Press **R** to run again and **ESC** to quit. `dqn.py --watch` works the same way. Training again replaces the saved car.

Keep `dqn_model.pt`. It's your trained DQN car, and you'll need it in Week 4.

## Stuck?

The finished versions are in the `solutions` folder. Try for at least 20 minutes before you look. They come with trained cars, so you can watch those straight away: `python3 solutions/dqn.py --watch` (Windows: `py solutions/dqn.py --watch`).

## Files you don't need to edit

| File | What it is |
| --- | --- |
| `env.py` | The RL environment from Week 2, plus `to_vector`, which turns the car's readings into 21 numbers for the network |
| `track.py` | The race track and the car physics, same as Week 1 |
| `watch.py` | Opens the window and runs your driver |
