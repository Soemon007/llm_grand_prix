# Week 4: Race the Bots

This week you race. First you take your Week 3 car to the track against Bronze. Then you make it faster and go after Silver.

The theory is on the Notion page. Read each section there first, then do the matching file here.

Haven't done the setup yet? Do the [setup in the main README](../README.md#setup) first. You also need PyTorch, see [Step 2 of Week 3](../week3/README.md#step-2-install-pytorch). If you downloaded the project in an earlier week, download it again to get this folder.

## Step 1. Bring your car

Copy your `dqn_model.pt` from your old `week3` folder into this `week4` folder.

Lost it? Use the one in `week3/solutions`. It's also called `dqn_model.pt`.

## Step 2. Go into the week4 folder

Open a terminal in the project folder (see [Step 2 of the setup](../README.md#step-2-open-a-terminal-in-the-project-folder)), then type:

```bash
cd week4
```

## Step 3. Do the exercises in order

Open each file in VS Code, find the `TODO`s, replace them with your code, save, and run it. Every file checks your code first and tells you which `TODO` is missing or wrong.

| Section | File | What you write |
| --- | --- | --- |
| 4.1 | `race.py` | Your lap times and the gap to the bot |
| 4.2 | `debug.py` | Smoothed learning curves and a check of the Q-values |
| 4.3 | `tune.py` | Training with one setting changed at a time |
| 4.4 | `compare.py` | DQN against Q-learning |
| 4.5 | `seeds.py` | Several seeds, to see if an improvement is real |

Here are the commands. On Windows, type `py` instead of `python3`.

```bash
python3 race.py bronze
```

```bash
python3 debug.py mystery
```

```bash
python3 debug.py q
```

```bash
python3 tune.py learning_rate
```

```bash
python3 tune.py gamma
```

```bash
python3 tune.py epsilon_steps
```

```bash
python3 compare.py
```

```bash
python3 seeds.py gamma=0.9
```

## Racing

`race.py` prints the result of 3 laps, then opens a window with the lap from the centre of the grid. Press **R** to race again and **ESC** to quit. Add `--fast` to skip the window.

Every car you train is saved in the `runs` folder. The name says which settings you changed. To race one, add its name:

```bash
python3 race.py silver runs/gamma_0.9_seed0.pt
```

`base` is the name for the Week 3 settings, for example `runs/base_seed0.pt`.

## How long does training take?

On an M5 Mac, one DQN car takes about half a minute and the Q-learning car takes a few minutes. Older laptops need longer. Finished cars are never trained twice, so you can press **Ctrl + C** and carry on later. Only the car that was training is lost.

To train a car again from scratch, delete its two files in `runs`.

## Stuck?

The finished versions are in the `solutions` folder. Try for at least 20 minutes before you look. There's also a fast car in there to race against Silver: `python3 race.py silver solutions/fast_car.pt`.

## Files you don't need to edit

| File | What it is |
| --- | --- |
| `dqn.py` | Your Week 3 DQN in one file, with settings you can change |
| `q_learning.py` | Your Week 3 Q-learning, tested the same way as the DQN |
| `bronze.py` | The code of the Bronze bot. Have a look at how it drives |
| `ghost.py`, `ghosts.npz` | The race window and the bots' recorded laps |
| `mystery_runs.json` | The 4 training runs for section 4.2 |
| `env.py`, `track.py`, `watch.py` | Same as Week 3 |
