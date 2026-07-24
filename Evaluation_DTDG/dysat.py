"""
DySAT (Sankar et al., 2020) -- "Dynamic Self-Attention Network".

Two attention stages:
  1. Structural attention: a GAT-style attention layer over each snapshot's
     graph, producing a per-node embedding that captures the current
     neighborhood structure.
  2. Temporal attention: for each node, self-attention over its own
     embeddings from the last W snapshots (a sliding window), letting the
     model weigh which past time steps matter most for the current
     representation -- rather than a single fixed recurrence like an
     LSTM/GRU cell.

Simplification note: the original DySAT uses multiple structural-attention
layers with multi-head GAT and a specifically masked, positionally-encoded
temporal transformer block. Here we use a single-layer GAT for structural
attention and nn.MultiheadAttention (with sinusoidal positional encoding)
over a fixed-size trailing window for temporal attention -- the same two
core mechanisms, in a more compact form.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv
from base import DTDGModel


def _sinusoidal_positions(window, dim, device):
    pos = torch.arange(window, device=device).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(window, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class DySAT(DTDGModel):
    def __init__(self, in_dim, hidden_dim, window=5, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.window = window
        self.structural_attn = GATConv(in_dim, hidden_dim, heads=1, concat=False)
        self.temporal_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, batch_first=True
        )

    def init_state(self, num_nodes, device):
        self.num_nodes = num_nodes
        self.device = device
        # Rolling buffer of the last `window` per-snapshot structural
        # embeddings, shape (num_nodes, window, hidden_dim).
        self.buffer = torch.zeros(num_nodes, self.window, self.hidden_dim, device=device)
        self.filled = 0
        self.pos_enc = _sinusoidal_positions(self.window, self.hidden_dim, device)

    def forward_snapshot(self, x, edge_index):
        z_struct = F.elu(self.structural_attn(x, edge_index))    # (N, hidden_dim)

        # Slide the window: drop oldest, append newest.
        self.buffer = torch.cat([self.buffer[:, 1:, :], z_struct.unsqueeze(1)], dim=1)
        self.filled = min(self.filled + 1, self.window)

        seq = self.buffer + self.pos_enc.unsqueeze(0)            # (N, window, hidden_dim)
        # Causal mask: position i may only attend to positions <= i within
        # the window (respects temporal order even though the buffer is
        # a fixed-size sliding window).
        mask = torch.triu(
            torch.full((self.window, self.window), float("-inf"), device=self.device), diagonal=1
        )
        attn_out, _ = self.temporal_attn(seq, seq, seq, attn_mask=mask)
        return attn_out[:, -1, :]   # embedding at the current (most recent) time step

    def detach_state(self):
        self.buffer = self.buffer.detach()