# Week 1: Warm-up Lap

This week you drive the car yourself, where you will get a feel of the physics engine, and what your RL agent will have to learn.

Haven't done the setup yet? Do the [setup in the main README](../README.md#setup) first.

## Step 1. Go into the week1 folder

Open a terminal in the project folder (see [Step 2 of the setup](../README.md#step-3-open-a-terminal-in-the-project-folder)), then type:

```bash
cd week1
```

## Step 2. Drive

Windows:

```bash
py play.py
```

Mac:

```bash
python3 play.py
```

A window opens with the track. Wait for the red lights to go out, then go.

| Key | Action |
| --- | --- |
| ↑ | Accelerate |
| ↓ | Brake |
| ← → | Steer |
| SPACE | Re-aligns the car (+2 s penalty) |
| R | Restart |
| ESC | Quit |

Drive **5 laps**. The walls are solid, and hitting them costs you speed.

Driving tips:
- The car has momentum. Turn too hard at speed and it slides wide instead of turning. You'll see skid marks.
- The faster you go, the less the steering turns. Brake before a corner, not in the middle of it.
- If you get stuck, press SPACE. It costs 2 seconds, which is usually less than reversing out.

The game saves your lap times to `my_laps.csv` (in this folder) after every lap.

## Step 3. Plot your laps

Windows:

```bash
py plot_laps.py
```

Mac:

```bash
python3 plot_laps.py
```

A chart opens with one point per lap, with the dashed line being your best lap.

## Files

| File | What it is |
| --- | --- |
| `play.py` | The game. Drive the car with your keyboard |
| `track.py` | The race track and the car physics |
| `plot_laps.py` | Plots the laps saved in `my_laps.csv` |
