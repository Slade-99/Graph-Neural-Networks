"""
ROLAND (You et al., 2022) -- "ROLAND: Graph Learning Framework for Dynamic
Graphs".

Core idea: reframes discrete-time dynamic GNNs as a recurrent hierarchy of
node "states" -- at each snapshot, a GNN layer produces an updated message
from the current graph, and a GRU-style update combines it with the node's
previous state to produce the new state. Stacking this per-layer (rather
than only at the final embedding) is ROLAND's key architectural idea:
every GNN layer has its OWN recurrent update, not just the final output.

Simplification note: ROLAND's paper also proposes a live-update /
meta-learning training strategy (fine-tuning on each new snapshot in an
online setting). That training-time mechanism is orthogonal to the
architecture itself and is left out here for consistency with the shared
train_dtdg.py training loop used for all 6 models -- what's implemented is
ROLAND's core "recurrent GNN layer" architecture (2-layer GCN, each with
its own per-layer GRU state update).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv
from base import DTDGModel


class ROLAND(DTDGModel):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gcn1 = GCNConv(in_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        # One GRU cell PER layer -- each layer's representation has its own
        # recurrent memory, not just the final output embedding.
        self.gru1 = nn.GRUCell(hidden_dim, hidden_dim)
        self.gru2 = nn.GRUCell(hidden_dim, hidden_dim)

    def init_state(self, num_nodes, device):
        self.h1 = torch.zeros(num_nodes, self.hidden_dim, device=device)
        self.h2 = torch.zeros(num_nodes, self.hidden_dim, device=device)

    def forward_snapshot(self, x, edge_index):
        m1 = F.relu(self.gcn1(x, edge_index))
        self.h1 = self.gru1(m1, self.h1)             # layer-1 recurrent state update

        m2 = F.relu(self.gcn2(self.h1, edge_index))
        self.h2 = self.gru2(m2, self.h2)              # layer-2 recurrent state update

        return self.h2

    def detach_state(self):
        self.h1 = self.h1.detach()
        self.h2 = self.h2.detach()