"""
EvolveGCN (Pareja et al., 2020) -- "EvolveGCN: Evolving Graph Convolutional
Networks for Dynamic Graphs".

Core idea: instead of learning one static GCN weight matrix, the GCN's
weight matrix itself evolves over time via an RNN, so message passing at
each snapshot uses a weight matrix tailored to that point in time.

Two variants, differing in what drives the recurrence:
  - EvolveGCN-H ("H" = hidden state driven by node embeddings): the GRU's
    INPUT at each step is derived from the current node embeddings
    (summarized via mean pooling here), so the graph's content directly
    steers how the weights evolve.
  - EvolveGCN-O ("O" = weights evolve as their Own autonomous dynamical
    system): the GRU receives no external input tied to node content --
    only the previous weight matrix feeds forward, so weights evolve
    purely from their own trajectory over time.

Simplification note: the original paper uses a GRU operating on the
weight's row/column space with a top-k node summarization step to match
dimensions. For clarity and compactness we instead flatten the weight
matrix into a single vector and drive a standard GRUCell over that
flattened vector directly -- functionally the same "recurrent weight"
idea, just without the paper's exact top-k summarization mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from base import DTDGModel


def _gcn_propagate(x, edge_index, W, num_nodes):
    """One GCN layer with a GIVEN (possibly time-evolved) weight matrix W,
    using symmetric normalization D^-1/2 A D^-1/2, self-loops included."""
    device = x.device
    src, dst = edge_index
    self_loops = torch.arange(num_nodes, device=device)
    src_full = torch.cat([src, self_loops])
    dst_full = torch.cat([dst, self_loops])

    deg = torch.zeros(num_nodes, device=device)
    deg.scatter_add_(0, dst_full, torch.ones_like(dst_full, dtype=torch.float))
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    norm = deg_inv_sqrt[src_full] * deg_inv_sqrt[dst_full]

    xw = x @ W                                  # (N, out_dim)
    out = torch.zeros_like(xw)
    out.index_add_(0, dst_full, xw[src_full] * norm.unsqueeze(-1))
    return out


class EvolveGCNH(DTDGModel):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        # GRU input = mean-pooled node embedding (in_dim); hidden = flattened W
        self.gru = nn.GRUCell(in_dim, in_dim * hidden_dim)
        self.W0 = nn.Parameter(torch.empty(in_dim, hidden_dim))
        nn.init.xavier_uniform_(self.W0)

    def init_state(self, num_nodes, device):
        self.num_nodes = num_nodes
        self.W_hidden = self.W0.detach().clone().reshape(1, -1).to(device)
        self.W_hidden = self.W_hidden.repeat(1, 1)  # (1, in_dim*hidden_dim)

    def forward_snapshot(self, x, edge_index):
        pooled_input = x.mean(dim=0, keepdim=True)             # (1, in_dim)
        self.W_hidden = self.gru(pooled_input, self.W_hidden)  # (1, in_dim*hidden_dim)
        W_t = self.W_hidden.view(self.in_dim, self.hidden_dim)
        z = _gcn_propagate(x, edge_index, W_t, self.num_nodes)
        return F.relu(z)

    def detach_state(self):
        self.W_hidden = self.W_hidden.detach()


class EvolveGCNO(DTDGModel):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        flat_size = in_dim * hidden_dim
        # No external content-driven input: GRU is fed the previous weight
        # itself as "input" each step, so it evolves as its own dynamical
        # system, independent of node content.
        self.gru = nn.GRUCell(flat_size, flat_size)
        self.W0 = nn.Parameter(torch.empty(in_dim, hidden_dim))
        nn.init.xavier_uniform_(self.W0)

    def init_state(self, num_nodes, device):
        self.num_nodes = num_nodes
        self.W_hidden = self.W0.detach().clone().reshape(1, -1).to(device)

    def forward_snapshot(self, x, edge_index):
        self.W_hidden = self.gru(self.W_hidden, self.W_hidden)
        W_t = self.W_hidden.view(self.in_dim, self.hidden_dim)
        z = _gcn_propagate(x, edge_index, W_t, self.num_nodes)
        return F.relu(z)

    def detach_state(self):
        self.W_hidden = self.W_hidden.detach()