# LLM Grand Prix

This is the official repository of "LLM Grand Prix" - WiDS 6.0 Guided Project. Train an AI racer from scratch, then race it against ghost cars driven by bots that ChatGPT, Claude and Gemini designed.

The project runs week by week, and each week gets its own folder.

| Week | Folder | What you do |
| --- | --- | --- |
| 1 | [`week1`](week1) | Drive the race car yourself and set your benchmark lap |
| 2 | [`week2`](week2) | Learn the RL basics and write value iteration on a tiny race track |
| 3 | [`week3`](week3) | Write Q-learning and DQN, and train a car that drives itself |
| 4 | [`week4`](week4) | Debug and tune your DQN car, and race it against the Bronze and Silver bots |

You only do the setup below once. It takes about 10 minutes.

## Setup

### Step 1. Download this project

1. At the top of this page, click the green **Code** button, then **Download ZIP**.
2. Find the ZIP in your Downloads folder and unzip it. On Windows, right-click it and choose **Extract All**. On Mac, double-click it.
3. You now have a folder called `llm_grand_prix-main`. Move it somewhere easy to find, like your Desktop.

If you already use git, `git clone https://github.com/Soemon007/llm_grand_prix.git` works too. Your folder will then be called `llm_grand_prix`.

### Step 2. Open a terminal in the project folder

**Windows**
1. Open the `llm_grand_prix-main` folder in File Explorer.
2. Click the address bar at the top (where the folder path is shown), type `cmd` and press Enter.

A black window opens, already inside the project folder.

**Mac**
1. Open the **Terminal** app. Press Cmd + Space, type `Terminal`, press Enter.
2. Type `cd ` (with a space after it) and drag the `llm_grand_prix-main` folder from Finder into the Terminal window
3. Press Enter.

### Step 3. Install the libraries

Copy the line for your computer into the terminal and press Enter.

Windows:

```bash
py -m pip install -r requirements.txt
```

Mac:

```bash
python3 -m pip install -r requirements.txt
```

This downloads everything the project needs. It can take a few minutes and prints a lot of text.

### Step 4. Check your setup

Windows:

```bash
py check.py
```

Mac:

```bash
python3 check.py
```

Every line should start with `[ok]`, and the last line should say **All good! You're ready to race.**

Now open [`week1`](week1) and start driving.

