"""Week 3, walkthrough 3.4: a memory of past driving.

    python replay_buffer.py

Every step is stored as (state, action, reward, next_state, done).
The network learns from random samples of this memory.
"""
import random
from collections import deque

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)                # when it's full, the oldest step drops out

    def __len__(self):
        return len(self.memory)

    def add(self, state, action, reward, next_state, done):
        """Store one step."""
        # TODO 1: append the 5 values to self.memory as one tuple, in the order above.
        pass

    def sample(self, batch_size):
        """Pick random steps and return them as 5 tensors."""
        # TODO 2: use random.sample(self.memory, batch_size) to pick the steps,
        # then return to_tensors(...) of what you picked.
        pass


def to_tensors(batch):
    """Turn a list of steps into 5 tensors: states, actions, rewards, next_states, dones."""
    states, actions, rewards, next_states, dones = zip(*batch)
    return (torch.from_numpy(np.array(states, dtype=np.float32)),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.from_numpy(np.array(next_states, dtype=np.float32)),
            torch.tensor(dones, dtype=torch.float32))       # 1.0 = the episode ended here


def check():
    """Stops the program with a hint if the buffer isn't right yet."""
    buffer = ReplayBuffer(capacity=100)
    for i in range(150):
        buffer.add(np.full(3, i), i % 9, float(i), np.full(3, i + 1), False)
    if len(buffer) != 100:
        raise SystemExit(f"After 150 steps, a buffer of 100 should hold 100, but holds {len(buffer)}. Check TODO 1 in replay_buffer.py.")
    batch = buffer.sample(32)
    if batch is None:
        raise SystemExit("sample() gave back None. Finish TODO 2 in replay_buffer.py.")
    states, _, rewards, next_states, _ = batch
    if states.shape != (32, 3):
        raise SystemExit(f"32 states of 3 numbers should have shape (32, 3), but got {tuple(states.shape)}.")
    if not (torch.equal(states[:, 0], rewards) and torch.equal(next_states[:, 0], rewards + 1)):
        raise SystemExit("The parts of a step got mixed up. Check the order in add().")
    if len(set(rewards.tolist())) < 32 or torch.equal(rewards, rewards.sort().values):
        raise SystemExit("The sample should be 32 different steps in random order. Use random.sample.")


if __name__ == "__main__":
    check()
    print("[ok] holds the newest 100 steps and forgets the rest")
    print("[ok] samples random steps, with every part in the right place")
