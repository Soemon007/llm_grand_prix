"""SOLUTION. Week 3, walkthrough 3.3: a neural network that predicts Q-values.

    python solutions/q_network.py

The Q-table needed buckets. A network takes the car's readings as plain numbers
and gives back 9 Q-values, one per action.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # find env.py

import torch
from torch import nn

from env import N_INPUTS, RaceEnv, to_vector

HIDDEN = 128                 # neurons in each hidden layer


class QNetwork(nn.Module):
    def __init__(self, n_inputs=N_INPUTS, n_actions=RaceEnv.n_actions):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, n_actions),
        )

    def forward(self, x):
        """x: a batch of states, shape (batch, 21). Returns Q-values, shape (batch, 9)."""
        return self.layers(x)


def check():
    """Stops the program with a hint if the network isn't right yet."""
    net = QNetwork()
    if sum(p.numel() for p in net.parameters()) == 0:
        raise SystemExit("The network has no layers yet. Finish the TODO in q_network.py.")
    out = net(torch.zeros(5, N_INPUTS))
    if out.shape != (5, RaceEnv.n_actions):
        raise SystemExit(f"5 states should give Q-values of shape (5, 9), but got {tuple(out.shape)}.")
    if (net(torch.randn(500, N_INPUTS)) >= 0).all():
        raise SystemExit("Q-values can be negative, so there should be no ReLU after the last layer.")


if __name__ == "__main__":
    check()
    torch.manual_seed(0)
    net = QNetwork()
    print("[ok] 5 states in, 5 rows of 9 Q-values out")
    print("Numbers the network can adjust:", sum(p.numel() for p in net.parameters()))

    state = torch.from_numpy(to_vector(RaceEnv().reset()))
    with torch.no_grad():                                   # just looking, not learning
        q = net(state.unsqueeze(0))[0]                      # unsqueeze: make it a batch of 1
    print("Q-values on the start line, before any training:")
    print(" ", q.numpy().round(3))
