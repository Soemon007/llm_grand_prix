"""Your Week 3 DQN in one file, with settings you can change. You don't need to edit this file.

    from dqn import run
    log = run(learning_rate=0.001)     # train with one setting changed

Three things are different from Week 3:
- Cars start from the left, centre or right of the grid, like in a real race.
- A test is 3 laps, one from each grid slot. The score is their average reward.
- Every run is saved in the runs folder. Ask for the same run again and it loads straight away.
"""
import json
import os
import random
import time
from collections import deque

import numpy as np
import torch
from torch import nn

from env import N_INPUTS, RaceEnv, to_vector

GRID_SLOTS = {"left": -9.0, "centre": 0.0, "right": 9.0}
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

SETTINGS = {                       # the Week 3 settings
    "steps": 60_000,               # decisions to train for
    "gamma": 0.98,                 # how much the future counts
    "learning_rate": 0.0005,       # step size of the optimizer
    "batch_size": 64,              # remembered steps per training update
    "buffer_size": 50_000,         # steps the replay buffer remembers
    "train_every": 2,              # one training update every 2 decisions
    "sync_every": 1_000,           # copy the network into the target network this often
    "epsilon_end": 0.05,           # never explore less than this
    "epsilon_steps": 30_000,       # epsilon falls from 1 to epsilon_end over this many steps
}
WARMUP = 1_000                     # steps to collect before training starts
TEST_EVERY = 2_500                 # how often to drive the 3 test laps

torch.set_num_threads(1)           # our network is so small that one CPU core is enough


def make_network():
    return nn.Sequential(nn.Linear(N_INPUTS, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, RaceEnv.n_actions))


def q_values(net, state):
    """The 9 Q-values of one state, as a NumPy array."""
    with torch.no_grad():
        return net(torch.from_numpy(state).unsqueeze(0))[0].numpy()


def best_action(net, state):
    return int(np.argmax(q_values(net, state)))


def drive(net, start_lateral=0.0):
    """Drive one lap without exploring. Returns (list of rewards, info)."""
    env = RaceEnv()
    state, done, rewards, info = to_vector(env.reset(start_lateral)), False, [], {}
    while not done:
        obs, reward, done, info = env.step(best_action(net, state))
        state = to_vector(obs)
        rewards.append(reward)
    return rewards, info


def test(net):
    """3 laps, one per grid slot. Returns (average reward, average lap time or None, laps finished)."""
    laps = [drive(net, lateral) for lateral in GRID_SLOTS.values()]
    times = [info["lap_time"] for _, info in laps if info["finished"]]
    lap_time = float(np.mean(times)) if len(times) == len(laps) else None
    return float(np.mean([sum(rewards) for rewards, _ in laps])), lap_time, len(times)


def train(settings, seed, model_file):
    """Train one car. Saves the best network and returns a log of the training."""
    s = settings
    random.seed(seed)
    torch.manual_seed(seed)
    env = RaceEnv()
    net, target_net = make_network(), make_network()
    target_net.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=s["learning_rate"])
    memory = deque(maxlen=s["buffer_size"])
    log = {"step": [], "score": [], "lap_time": [], "finished": [], "mean_q": [], "epsilon": []}
    slots = list(GRID_SLOTS.values())
    recent_q, best_score = [], -np.inf

    state = to_vector(env.reset(random.choice(slots)))
    for step in range(1, s["steps"] + 1):
        epsilon = max(s["epsilon_end"], 1 - (1 - s["epsilon_end"]) * step / s["epsilon_steps"])
        action = random.randrange(RaceEnv.n_actions) if random.random() < epsilon else best_action(net, state)
        obs, reward, done, _ = env.step(action)
        next_state = to_vector(obs)
        memory.append((state, action, reward, next_state, done))
        state = to_vector(env.reset(random.choice(slots))) if done else next_state

        if step >= WARMUP and step % s["train_every"] == 0:
            states, actions, rewards, next_states, dones = zip(*random.sample(memory, s["batch_size"]))
            states, next_states = torch.from_numpy(np.array(states)), torch.from_numpy(np.array(next_states))
            rewards, dones = torch.tensor(rewards, dtype=torch.float32), torch.tensor(dones, dtype=torch.float32)
            q = net(states).gather(1, torch.tensor(actions).unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                targets = rewards + s["gamma"] * target_net(next_states).max(dim=1).values * (1 - dones)
            loss = nn.functional.smooth_l1_loss(q, targets)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            optimizer.step()
            recent_q.append(q.mean().item())
        if step % s["sync_every"] == 0:
            target_net.load_state_dict(net.state_dict())

        if step % TEST_EVERY == 0:
            score, lap_time, finished = test(net)
            log["step"].append(step)
            log["score"].append(score)
            log["lap_time"].append(lap_time)
            log["finished"].append(finished)
            log["mean_q"].append(float(np.mean(recent_q)))
            log["epsilon"].append(epsilon)
            recent_q = []
            if score > best_score:                      # keep the best car, not the last one
                best_score = score
                torch.save(net.state_dict(), model_file)
    return log


def name_of(changes):
    """The name of a run: "base" for the Week 3 settings, or something like "gamma_0.9"."""
    changes = {k: v for k, v in changes.items() if v != SETTINGS.get(k)}
    return "_".join(f"{k}_{v}" for k, v in sorted(changes.items())) or "base"


def model_path(name, seed=0):
    return os.path.join(RUNS, f"{name}_seed{seed}.pt")


def run(seed=0, **changes):
    """Train a car with some settings changed, or load it if this run was done before. Returns its log."""
    unknown = set(changes) - set(SETTINGS)
    if unknown:
        raise SystemExit(f"There's no setting called {sorted(unknown)}. Pick from: {', '.join(SETTINGS)}")
    settings, name = {**SETTINGS, **changes}, name_of(changes)
    log_file = model_path(name, seed)[:-3] + ".json"
    if os.path.exists(log_file):
        with open(log_file) as f:
            saved = json.load(f)
        if saved["settings"] == settings:
            print(f"  {name}, seed {seed}: already trained, {summary(saved['log'])}", flush=True)
            return saved["log"]

    os.makedirs(RUNS, exist_ok=True)
    print(f"  {name}, seed {seed}: training...", end=" ", flush=True)
    start = time.time()
    log = train(settings, seed, model_path(name, seed))
    with open(log_file, "w") as f:
        json.dump({"settings": settings, "seed": seed, "log": log}, f)
    print(f"{time.time() - start:.0f} s, {summary(log)}", flush=True)
    return log


def summary(log):
    """The best test of a run, in words."""
    best = int(np.argmax(log["score"]))
    lap = f"average lap {log['lap_time'][best]:.2f} s" if log["lap_time"][best] else f"finished {log['finished'][best]} of 3 laps"
    return f"best score {log['score'][best]:.1f}, {lap}"


def load(model_file):
    """Load a trained car. Cars from Week 3 work too."""
    if not os.path.exists(model_file):
        raise SystemExit(f"Can't find {model_file}. Train a car first, or check the name.")
    weights = torch.load(model_file)
    net = make_network()
    net.load_state_dict({name.replace("layers.", ""): w for name, w in weights.items()})
    return net
