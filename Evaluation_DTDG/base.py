"""
Shared pieces used by every model in this package:

  - InnerProductDecoder: turns a pair of node embeddings into an edge score
    (logit). Every model below produces per-snapshot node embeddings; this
    decoder is what actually scores candidate (u, v) pairs for link
    prediction, kept identical across all 6 models so differences in
    reported metrics reflect the ENCODER (temporal GNN), not the decoder.

  - DTDGModel: a tiny ABC documenting the common interface every model
    implements, so the training script (train_dtdg.py) can drive any of
    them identically:
        model.init_state(num_nodes, device)   -- reset recurrent memory
        model.forward_snapshot(x, edge_index) -- consume one snapshot,
                                                   return (num_nodes, hidden_dim)
                                                   node embeddings
"""

import torch
import torch.nn as nn


class InnerProductDecoder(nn.Module):
    """score(u, v) = <z_u, z_v>  (a logit; apply sigmoid for a probability)."""

    def forward(self, z, pairs):
        # pairs: LongTensor (num_pairs, 2)
        zu = z[pairs[:, 0]]
        zv = z[pairs[:, 1]]
        return (zu * zv).sum(dim=-1)


class DTDGModel(nn.Module):
    """Common interface every temporal GNN in this package implements."""

    def init_state(self, num_nodes, device):
        """Reset any recurrent state (hidden vectors, evolving weights, ...)
        before processing a fresh sequence of snapshots from t=0."""
        raise NotImplementedError

    def forward_snapshot(self, x, edge_index):
        """
        x: (num_nodes, in_dim) node features for the current snapshot
        edge_index: (2, num_edges) current snapshot's edges

        Consumes this snapshot (updating internal recurrent state) and
        returns (num_nodes, hidden_dim) node embeddings usable for link
        prediction at this time step.
        """
        raise NotImplementedError

    def detach_state(self):
        """Detach all recurrent state tensors from the autograd graph.
        Called after each training step to implement truncated
        backprop-through-time (truncation length 1): each snapshot's loss
        is backpropagated immediately, then the state is detached so the
        next snapshot's graph doesn't grow unbounded across the whole
        sequence."""
        raise NotImplementedError