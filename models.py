import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import GCNConv
from torch_geometric.utils import add_self_loops, degree

class GCNBaseline(nn.Module):
    """
    Standard GCN applied to each snapshot independently.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNBaseline, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.conv2(x, edge_index)
        return x

class GCNGRUModel(nn.Module):
    """
    Spatial-Temporal model: GCN extracts structural features per snapshot,
    and a GRU tracks structural evolution across snapshots.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNGRUModel, self).__init__()
        self.gcn = GCNBaseline(in_channels, hidden_channels, out_channels)
        self.gru = nn.GRUCell(out_channels, out_channels)

    def forward(self, snapshot_list):
        h = None
        for snapshot in snapshot_list:
            x, edge_index = snapshot.x, snapshot.edge_index
            spatial_emb = self.gcn(x, edge_index)
            
            if h is None or h.size(0) != spatial_emb.size(0):
                h = torch.zeros(spatial_emb.size(0), spatial_emb.size(1), device=x.device)
            
            h = self.gru(spatial_emb, h)
        return h

class EvolveGCNConv(MessagePassing):
    """
    Custom GCN Layer that allows passing externally evolved weight matrices 
    dynamically at each snapshot timestep.
    """
    def __init__(self):
        super(EvolveGCNConv, self).__init__(aggr='add')

    def forward(self, x, edge_index, weight):
        # Linearly transform node features using the evolved weights: X * W
        x = torch.matmul(x, weight)

        # Standard GCN symmetric normalization
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class EvolveGCNOModel(nn.Module):
    """
    EvolveGCN-O: Evolving parameters ONLY.
    Uses a GRU cell to update GCN weights based on past weights.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(EvolveGCNOModel, self).__init__()
        self.conv1 = EvolveGCNConv()
        self.conv2 = EvolveGCNConv()

        # Learnable initial weight parameters
        self.W1 = nn.Parameter(torch.Tensor(in_channels, hidden_channels))
        self.W2 = nn.Parameter(torch.Tensor(hidden_channels, out_channels))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

        # GRU cells to evolve weights (treating target dim as batch size)
        self.gru1 = nn.GRUCell(in_channels, in_channels)
        self.gru2 = nn.GRUCell(hidden_channels, hidden_channels)
        self.relu = nn.ReLU()

    def forward(self, snapshot_list):
        W1, W2 = self.W1, self.W2
        out = None

        for snapshot in snapshot_list:
            x, edge_index = snapshot.x, snapshot.edge_index

            # Evolve weights: W_t = GRU(W_{t-1}, W_{t-1})
            W1 = self.gru1(W1.t(), W1.t()).t()
            W2 = self.gru2(W2.t(), W2.t()).t()

            # Pass through spatial layers
            h = self.conv1(x, edge_index, W1)
            h = self.relu(h)
            out = self.conv2(h, edge_index, W2)

        return out


class EvolveGCNHModel(nn.Module):
    """
    EvolveGCN-H: Evolving parameters with Node Embedding Hidden States.
    Uses a summary of current node features to guide weight evolution.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(EvolveGCNHModel, self).__init__()
        self.conv1 = EvolveGCNConv()
        self.conv2 = EvolveGCNConv()

        self.W1 = nn.Parameter(torch.Tensor(in_channels, hidden_channels))
        self.W2 = nn.Parameter(torch.Tensor(hidden_channels, out_channels))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

        # Projects pooled graph features to match the required input size of the GRU cells
        self.proj1 = nn.Linear(in_channels, hidden_channels * in_channels)
        self.proj2 = nn.Linear(hidden_channels, out_channels * hidden_channels)

        self.gru1 = nn.GRUCell(in_channels, in_channels)
        self.gru2 = nn.GRUCell(hidden_channels, hidden_channels)
        self.relu = nn.ReLU()

    def forward(self, snapshot_list):
        W1, W2 = self.W1, self.W2
        out = None

        for snapshot in snapshot_list:
            x, edge_index = snapshot.x, snapshot.edge_index

            # --- Layer 1 Weight Evolution ---
            # Pool node features across the graph to obtain a consistent contextual state
            x_summary = torch.mean(x, dim=0)
            x_projected = self.proj1(x_summary).view(W1.size(1), W1.size(0))
            W1 = self.gru1(x_projected, W1.t()).t()

            h = self.conv1(x, edge_index, W1)
            h = self.relu(h)

            # --- Layer 2 Weight Evolution ---
            h_summary = torch.mean(h, dim=0)
            h_projected = self.proj2(h_summary).view(W2.size(1), W2.size(0))
            W2 = self.gru2(h_projected, W2.t()).t()

            out = self.conv2(h, edge_index, W2)

        return out


class LinkPredictor(nn.Module):
    def __init__(self):
        super(LinkPredictor, self).__init__()

    def forward(self, node_embeddings, edge_index):
        src, dst = edge_index[0], edge_index[1]
        scores = (node_embeddings[src] * node_embeddings[dst]).sum(dim=-1)
        return torch.sigmoid(scores)