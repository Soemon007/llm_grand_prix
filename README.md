# LLM Grand Prix

Train an AI racer from scratch, then race it against ghost cars driven by bots that ChatGPT, Claude and Gemini designed.

The course runs week by week, and each week gets its own folder.

| Week | Folder | What you do |
| --- | --- | --- |
| 1 | [`week1`](week1) | Drive the race car yourself and set your benchmark lap |

You only do the setup below once. It takes about 10 minutes.

## Setup

### Step 1. Install Python

Go to [python.org/downloads](https://www.python.org/downloads/) and click the big yellow download button. Run the installer.

- **Windows:** on the first screen of the installer, tick **"Add python.exe to PATH"** before clicking Install.
- **Mac:** click through the installer with the default options.

Already have Python? Any version from 3.10 up works.

### Step 2. Download this project

1. At the top of this page, click the green **Code** button, then **Download ZIP**.
2. Find the ZIP in your Downloads folder and unzip it. On Windows, right-click it and choose **Extract All**. On Mac, double-click it.
3. You now have a folder called `llm_grand_prix-main`. Move it somewhere easy to find, like your Desktop.

If you already use git, `git clone https://github.com/Soemon007/llm_grand_prix.git` works too. Your folder will then be called `llm_grand_prix`.

### Step 3. Open a terminal in the project folder

A terminal is a window where you type commands. Every command in this course goes into it.

**Windows**
1. Open the `llm_grand_prix-main` folder in File Explorer.
2. Click the address bar at the top (where the folder path is shown), type `cmd` and press Enter.

A black window opens, already inside the project folder.

**Mac**
1. Open the **Terminal** app. Press Cmd + Space, type `Terminal`, press Enter.
2. Type `cd ` (with a space after it). Don't press Enter yet.
3. Drag the `llm_grand_prix-main` folder from Finder into the Terminal window. Its path appears after `cd`.
4. Press Enter.

### Step 4. Install the libraries

Copy the line for your computer into the terminal and press Enter.

Windows:

```bash
py -m pip install -r requirements.txt
```

Mac:

```bash
python3 -m pip install -r requirements.txt
```

This downloads everything the course needs. It can take a few minutes and prints a lot of text. That's normal.

### Step 5. Check your setup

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

## If something goes wrong

**"py" or "python3" is not recognized / command not found.** Python isn't installed, or on Windows the "Add python.exe to PATH" box wasn't ticked. Run the Python installer again, tick the box, and open a new terminal.

**"No such file or directory: requirements.txt".** Your terminal isn't in the project folder. Go back to Step 3.

**"externally-managed-environment" (Mac).** Your Python came from Homebrew, not python.org. The easiest fix is to install Python from python.org (Step 1), close the terminal, open a new one and try again.

**Anything else.** Run the check from Step 5 and send your teacher a screenshot of what it prints.

## What's in this folder

| File | What it is |
| --- | --- |
| `week1/` | Week 1: drive the car yourself |
| `requirements.txt` | The list of libraries the course uses |
| `check.py` | Checks that Python and the libraries are installed |
