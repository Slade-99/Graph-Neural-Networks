import torch
import numpy as np
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score, average_precision_score

def load_dataset(path):
    """Loads the pre-split dataset from a .pt file safely in PyTorch 2.6+."""
    data = torch.load(path, map_location='cpu', weights_only=False)
    
    if isinstance(data, dict) and 'train' in data:
        return data['train'], data['val'], data['test']
    else:
        raise ValueError("Dataset format not recognized. Ensure the .pt file is a dictionary with 'train', 'val', and 'test' keys.")

def get_negative_edges(edge_index, num_nodes):
    """Generates negative edge samples matching the count of positive edges."""
    return negative_sampling(
        edge_index=edge_index,
        num_nodes=num_nodes,
        num_neg_samples=edge_index.size(1)
    )

def compute_metrics(pos_preds, neg_preds):
    """
    Computes link prediction metrics including AUC, AP, MRR, and Hits@K.
    """
    pos_preds = pos_preds.detach().cpu()
    neg_preds = neg_preds.detach().cpu()

    # AUC & AP
    preds = torch.cat([pos_preds, neg_preds]).numpy()
    labels = torch.cat([
        torch.ones_like(pos_preds),
        torch.zeros_like(neg_preds)
    ]).numpy()

    auc = roc_auc_score(labels, preds)
    ap = average_precision_score(labels, preds)

    # Ranking metrics (MRR, Hits@K)
    neg = neg_preds.numpy()
    ranks = []

    for p in pos_preds.numpy():
        # optimistic ranking
        rank = 1 + np.sum(neg >= p)
        ranks.append(rank)

    ranks = np.asarray(ranks)

    mrr = np.mean(1.0 / ranks) if len(ranks) > 0 else 0.0
    hits10 = np.mean(ranks <= 10) if len(ranks) > 0 else 0.0
    hits20 = np.mean(ranks <= 20) if len(ranks) > 0 else 0.0
    hits50 = np.mean(ranks <= 50) if len(ranks) > 0 else 0.0

    return {
        "AUC": auc,
        "AP": ap,
        "MRR": mrr,
        "Hits@10": hits10,
        "Hits@20": hits20,
        "Hits@50": hits50,
    }