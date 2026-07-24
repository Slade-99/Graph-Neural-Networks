"""
HTGN (Yang et al., 2021) -- "Discrete-time Temporal Network Embedding via
Implicit Hierarchical Learning in Hyperbolic Space" (Hyperbolic Temporal
Graph Network).

Core idea: many real networks (including AS-peering graphs, which have a
hierarchical, hub-and-spoke structure -- a handful of high-degree
transit/backbone ASes and many low-degree edge ASes) embed more naturally
into hyperbolic space than Euclidean space, since hyperbolic space's
volume grows exponentially with radius, mirroring tree-like hierarchies.
HTGN does graph convolution and temporal recurrence with hyperbolic-aware
operations on the Poincare ball, plus a "hyperbolic gated recurrent unit"
to track how the hierarchy evolves over time.

Simplification note: this is a compact log-map/exp-map ("tangent space")
implementation, the standard practical trick for hyperbolic neural nets:
  1. log-map hyperbolic points to the Euclidean tangent space at the origin
  2. do ordinary Euclidean operations there (GCN conv, GRU)
  3. exp-map back onto the Poincare ball
This captures HTGN's core idea (hyperbolic representations + temporal
recurrence + hyperbolic attention aggregation) without implementing the
full Riemannian-optimization machinery (e.g. Riemannian Adam) of the
original paper -- ordinary Euclidean optimizers work fine on the tangent
space parameters here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv
from base import DTDGModel

EPS = 1e-5


def _project(x, c):
    """Clip points to stay strictly inside the Poincare ball of curvature c."""
    norm = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    max_norm = (1 - EPS) / (c ** 0.5)
    cond = norm > max_norm
    projected = x / norm * max_norm
    return torch.where(cond, projected, x)


def exp_map0(v, c):
    """Exponential map from the tangent space at the origin -> Poincare ball."""
    sqrt_c = c ** 0.5
    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
    coef = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
    return _project(coef * v, c)


def log_map0(x, c):
    """Logarithmic map from the Poincare ball -> tangent space at the origin."""
    sqrt_c = c ** 0.5
    x_norm = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    coef = torch.atanh((sqrt_c * x_norm).clamp(max=1 - EPS)) / (sqrt_c * x_norm)
    return coef * x


class HTGN(DTDGModel):
    def __init__(self, in_dim, hidden_dim, curvature=1.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.c = curvature
        # Structural aggregation done in Euclidean tangent space (standard
        # practice), then mapped onto the hyperbolic manifold.
        self.struct_layer = GATConv(in_dim, hidden_dim, heads=1, concat=False)
        # "Hyperbolic GRU" == ordinary GRUCell operating on tangent-space
        # (log-mapped) hyperbolic hidden state.
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

    def init_state(self, num_nodes, device):
        self.h_hyp = torch.zeros(num_nodes, self.hidden_dim, device=device)  # origin of the ball

    def forward_snapshot(self, x, edge_index):
        z_euclidean = F.elu(self.struct_layer(x, edge_index))   # (N, hidden_dim)

        # Map current hyperbolic hidden state down to tangent space, update
        # with a standard GRU using the new structural signal as input,
        # then map the updated hidden state back onto the Poincare ball.
        h_tangent = log_map0(self.h_hyp, self.c)
        h_tangent_new = self.gru(z_euclidean, h_tangent)
        self.h_hyp = exp_map0(h_tangent_new, self.c)

        # Return tangent-space coordinates for the (Euclidean) inner-product
        # decoder used downstream -- equivalent to scoring in the tangent
        # space at the origin, a common practical simplification.
        return log_map0(self.h_hyp, self.c)

    def detach_state(self):
        self.h_hyp = self.h_hyp.detach()