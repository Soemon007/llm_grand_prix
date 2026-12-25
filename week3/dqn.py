"""Week 3, walkthrough 3.5: DQN, which is Q-learning with a neural network.

    python dqn.py            train, save the network and plot the learning curve
    python dqn.py --watch    watch the saved network drive

Uses the QNetwork from q_network.py and the ReplayBuffer from replay_buffer.py.
"""
import os
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import q_network
import replay_buffer
from env import N_INPUTS, RaceEnv, to_vector
from q_network import QNetwork
from replay_buffer import ReplayBuffer
from watch import describe, run_episode, show

STEPS = 60_000               # decisions to train for
GAMMA = 0.98                 # how much the future counts
LEARNING_RATE = 0.0005       # step size of the optimizer
BATCH_SIZE = 64              # remembered steps per training update
BUFFER_SIZE = 50_000         # steps the replay buffer remembers
WARMUP = 1_000               # steps to collect before training starts
TRAIN_EVERY = 2              # one training update every 2 decisions
SYNC_EVERY = 1_000           # copy the Q-network into the target network this often
EPSILON_END = 0.05           # never explore less than this
EPSILON_STEPS = 30_000       # epsilon falls from 1 to EPSILON_END over this many steps
TEST_EVERY = 5_000           # how often to drive one lap without exploring
SEED = 0
SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dqn_model.pt")

torch.set_num_threads(1)     # our network is so small that one CPU core is enough


def best_action(net, state):
    """The action with the highest Q-value in this state."""
    with torch.no_grad():
        return int(net(torch.from_numpy(state).unsqueeze(0)).argmax())


def choose(net, state, epsilon):
    """Epsilon-greedy, as in q_learning.py, with the network in place of the table."""
    # TODO 1: with probability epsilon return random.randrange(RaceEnv.n_actions).
    # Otherwise return best_action(net, state).
    pass


def compute_targets(target_net, rewards, next_states, dones):
    """r + gamma * max Q(s', a') for a whole batch, using the target network."""
    with torch.no_grad():                                   # the target is a fixed goal, so don't train through it
        # TODO 2: the highest Q-value in each next state is
        #     best_next = target_net(next_states).max(dim=1).values
        # Return the targets. Multiply the future part by (1 - dones), so it
        # disappears when the episode has ended.
        pass


def sync(net, target_net):
    """Copy everything the Q-network has learned into the target network."""
    # TODO 3: net.state_dict() holds all of the network's weights.
    # Give them to target_net with target_net.load_state_dict(...).
    pass


def train_step(net, target_net, optimizer, batch):
    """One training update on one batch of remembered steps."""
    states, actions, rewards, next_states, dones = batch
    q = net(states).gather(1, actions.unsqueeze(1)).squeeze(1)    # Q-value of the action that was taken
    targets = compute_targets(target_net, rewards, next_states, dones)
    loss = nn.functional.smooth_l1_loss(q, targets)               # how far apart they are
    optimizer.zero_grad()
    loss.backward()                                               # which way to change every weight
    nn.utils.clip_grad_norm_(net.parameters(), 10)                # no wild jumps
    optimizer.step()                                              # change them a little


def epsilon_at(step):
    return max(EPSILON_END, 1 - (1 - EPSILON_END) * step / EPSILON_STEPS)


def as_agent(net):
    """Wrap a network so that watch.py can drive with it."""
    return lambda env, obs: best_action(net, to_vector(obs))


def check():
    """Stops the program with a hint if a TODO isn't right yet."""
    q_network.check()
    replay_buffer.check()
    net, target_net = QNetwork(), QNetwork()
    state = to_vector(RaceEnv().reset())
    picks = [choose(net, state, 1.0) for _ in range(200)]
    if None in picks:
        raise SystemExit("choose() gave back None. Finish TODO 1.")
    if len(set(picks)) < 9 or choose(net, state, 0.0) != best_action(net, state):
        raise SystemExit("choose() should be random when epsilon is 1 and use best_action when it's 0. Check TODO 1.")

    states = torch.randn(4, N_INPUTS)
    rewards, dones = torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([0.0, 0.0, 1.0, 1.0])
    targets = compute_targets(target_net, rewards, states, dones)
    if targets is None:
        raise SystemExit("compute_targets() gave back None. Finish TODO 2.")
    if targets.shape != (4,):
        raise SystemExit(f"4 steps should give 4 targets, but the shape is {tuple(targets.shape)}. Check TODO 2.")
    if not torch.allclose(targets[2:], rewards[2:]):
        raise SystemExit("When done is 1 there is no future, so the target is just the reward. Check TODO 2.")
    with torch.no_grad():
        right = rewards + GAMMA * target_net(states).max(dim=1).values
    if not torch.allclose(targets[:2], right[:2]):
        raise SystemExit("The targets don't match r + gamma * max Q(s', a'). Check TODO 2.")

    sync(net, target_net)
    if not all(torch.equal(a, b) for a, b in zip(net.parameters(), target_net.parameters())):
        raise SystemExit("After sync() both networks should be identical. Finish TODO 3.")


def train():
    random.seed(SEED)
    torch.manual_seed(SEED)
    env = RaceEnv()
    net, target_net = QNetwork(), QNetwork()
    sync(net, target_net)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(BUFFER_SIZE)
    best_reward, history = -np.inf, []
    start = time.time()

    state = to_vector(env.reset())
    for step in range(1, STEPS + 1):
        action = choose(net, state, epsilon_at(step))
        obs, reward, done, info = env.step(action)
        next_state = to_vector(obs)
        buffer.add(state, action, reward, next_state, done)
        state = to_vector(env.reset()) if done else next_state

        if step >= WARMUP and step % TRAIN_EVERY == 0:
            train_step(net, target_net, optimizer, buffer.sample(BATCH_SIZE))
        if step % SYNC_EVERY == 0:
            sync(net, target_net)

        if step % TEST_EVERY == 0:                          # a test lap with no exploring
            rewards, info = run_episode(as_agent(net))
            history.append((step, sum(rewards)))
            print(f"step {step:6}  epsilon {epsilon_at(step):.2f}  {time.time() - start:4.0f} s  "
                  f"test lap: {describe(rewards, info)}", flush=True)
            if sum(rewards) > best_reward:                  # keep the best driver, not the last one
                best_reward = sum(rewards)
                torch.save(net.state_dict(), SAVE_FILE)
    return history


def load():
    if not os.path.exists(SAVE_FILE):
        raise SystemExit("There's no saved network yet. Train first: run this file without --watch.")
    net = QNetwork()
    net.load_state_dict(torch.load(SAVE_FILE))
    return net


if __name__ == "__main__":
    if "--watch" not in sys.argv:
        check()
        print("All checks passed. Training...")
        history = train()
        rewards, info = run_episode(as_agent(load()))
        print("Best test lap:", describe(rewards, info))
        plt.plot(*zip(*history), marker="o")
        plt.xlabel("Training steps")
        plt.ylabel("Total reward of the test lap")
        plt.title("DQN learning curve")
        plt.show()
    else:
        show(as_agent(load()), "DQN")
