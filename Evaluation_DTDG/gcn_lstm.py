"""
GCN-LSTM: a simple, widely-used discrete-time dynamic graph baseline.

Each snapshot is encoded independently with a (static-weight) GCN to get a
per-snapshot structural embedding, and an LSTM is run across the sequence
of these per-snapshot embeddings (per node) to fold in temporal dynamics.
This is a common, simpler alternative to EvolveGCN: instead of evolving
the GCN's own weights over time, the GCN weights stay fixed and all the
temporal modeling happens downstream, in the recurrent layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv
from base import DTDGModel


class GCNLSTM(DTDGModel):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.gcn = GCNConv(in_dim, hidden_dim)
        self.lstm_cell = nn.LSTMCell(hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim

    def init_state(self, num_nodes, device):
        self.h = torch.zeros(num_nodes, self.hidden_dim, device=device)
        self.c = torch.zeros(num_nodes, self.hidden_dim, device=device)

    def forward_snapshot(self, x, edge_index):
        z = F.relu(self.gcn(x, edge_index))          # (N, hidden_dim), static GCN per snapshot
        self.h, self.c = self.lstm_cell(z, (self.h, self.c))
        return self.h

    def detach_state(self):
        self.h = self.h.detach()
        self.c = self.c.detach()