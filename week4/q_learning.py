"""Your Week 3 Q-learning, tested the same way as the DQN. You don't need to edit this file.

    from q_learning import run
    log = run(seed=0)              # trains, or loads the run if you did it before
"""
import json
import os
import random
import time

import numpy as np

from dqn import GRID_SLOTS, RUNS, summary
from env import RaceEnv

STEPS = 400_000                # Q-learning needs many more decisions than DQN
ALPHA, GAMMA = 0.2, 0.98
EPSILON_DECAY, EPSILON_END = 0.99, 0.02
TEST_EVERY = 10_000


def bucket(value, edges):
    return int(np.searchsorted(edges, value))


def get_state(obs):
    bends = obs["curvature_ahead"]
    return (bucket(obs["heading_error"], [-0.3, -0.1, -0.03, 0.03, 0.1, 0.3]),
            bucket(obs["lateral_offset"], [-7, -2.5, 2.5, 7]),
            bucket(obs["speed"], [80, 160, 240, 320]),
            bucket(bends[1], [-0.02, -0.006, 0.006, 0.02]),
            bucket(np.max(np.abs(bends[2:7])), [0.006, 0.015, 0.03]))


def q_values(Q, state):
    if state not in Q:
        Q[state] = np.zeros(RaceEnv.n_actions)
    return Q[state]


def test(Q):
    """3 laps, one per grid slot, like test() in dqn.py."""
    scores, times = [], []
    for lateral in GRID_SLOTS.values():
        env = RaceEnv()
        obs, done, total, info = env.reset(lateral), False, 0.0, {}
        while not done:
            action = int(np.argmax(Q.get(get_state(obs), np.zeros(RaceEnv.n_actions))))
            obs, reward, done, info = env.step(action)
            total += reward
        scores.append(total)
        if info["finished"]:
            times.append(info["lap_time"])
    return float(np.mean(scores)), float(np.mean(times)) if len(times) == 3 else None, len(times)


def train(seed):
    rng = random.Random(seed)
    env, Q, epsilon = RaceEnv(), {}, 1.0
    slots = list(GRID_SLOTS.values())
    log = {"step": [], "score": [], "lap_time": [], "finished": []}
    state = get_state(env.reset(rng.choice(slots)))
    for step in range(1, STEPS + 1):
        action = rng.randrange(RaceEnv.n_actions) if rng.random() < epsilon else int(np.argmax(q_values(Q, state)))
        obs, reward, done, _ = env.step(action)
        next_state = get_state(obs)
        target = reward if done else reward + GAMMA * np.max(q_values(Q, next_state))
        q_values(Q, state)[action] += ALPHA * (target - Q[state][action])
        state = next_state
        if done:
            state = get_state(env.reset(rng.choice(slots)))
            epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        if step % TEST_EVERY == 0:
            score, lap_time, finished = test(Q)
            log["step"].append(step)
            log["score"].append(score)
            log["lap_time"].append(lap_time)
            log["finished"].append(finished)
    return log


def run(seed=0):
    """Train a Q-learning car, or load it if this run was done before. Returns its log."""
    log_file = os.path.join(RUNS, f"q_learning_seed{seed}.json")
    if os.path.exists(log_file):
        with open(log_file) as f:
            log = json.load(f)
        print(f"  q_learning, seed {seed}: already trained, {summary(log)}", flush=True)
        return log
    os.makedirs(RUNS, exist_ok=True)
    print(f"  q_learning, seed {seed}: training...", end=" ", flush=True)
    start = time.time()
    log = train(seed)
    with open(log_file, "w") as f:
        json.dump(log, f)
    print(f"{time.time() - start:.0f} s, {summary(log)}", flush=True)
    return log
