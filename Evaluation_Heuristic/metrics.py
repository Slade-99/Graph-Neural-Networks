"""
Link prediction metrics.

Convention used throughout:
- For a given snapshot/query, we have a set of positive edges and a set of
  sampled negative edges, each with a score from a heuristic.
- AP / mAP follow the standard "ranking" definition (like information
  retrieval): rank all candidates (pos+neg) by score descending, AP =
  average of precision@k evaluated at each positive's rank.
- MRR and Hits@K are computed in the common KG/link-prediction style:
  for EACH positive edge (u, v), rank it against a pool of negative
  candidates (typically negatives sampled for that specific source node u),
  find the rank of the true edge, then MRR = mean(1/rank), Hits@K =
  fraction of positives ranked <= K.
- AUC is computed globally: for all (positive, negative) score pairs,
  AUC = P(score_pos > score_neg) (with 0.5 credit for ties), equivalent to
  sklearn.metrics.roc_auc_score on the binary labels vs scores.
"""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def auc_score(pos_scores, neg_scores):
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    return roc_auc_score(y_true, y_score)


def average_precision(pos_scores, neg_scores):
    """Standard AP (area under PR curve), sklearn convention."""
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    return average_precision_score(y_true, y_score)


def mean_average_precision(per_query_pos_neg_scores):
    """
    per_query_pos_neg_scores: list of (pos_scores, neg_scores) tuples, one
    per query group (e.g. one per source node, or one per snapshot).
    Returns mAP = mean of AP over all query groups.
    """
    aps = []
    for pos_scores, neg_scores in per_query_pos_neg_scores:
        if len(pos_scores) == 0 or len(neg_scores) == 0:
            continue
        aps.append(average_precision(pos_scores, neg_scores))
    return float(np.mean(aps)) if aps else float("nan")


def mrr_and_hits(per_edge_rank_data, ks=(10, 20, 50)):
    """
    per_edge_rank_data: list of (pos_score, neg_scores_array) — one entry
    per true positive edge, where neg_scores_array are the scores of the
    corrupted/negative candidates it's ranked against.

    Rank is computed as 1 + number of negatives strictly greater than the
    positive score, with a tie-averaging correction (adds 0.5 for each tie)
    -- this is the standard "average rank under ties" convention.

    Returns: dict with 'MRR' and 'Hits@K' for each K in ks.
    """
    ranks = []
    for pos_score, neg_scores in per_edge_rank_data:
        greater = np.sum(neg_scores > pos_score)
        ties = np.sum(neg_scores == pos_score)
        rank = greater + 0.5 * ties + 1
        ranks.append(rank)

    ranks = np.array(ranks)
    mrr = float(np.mean(1.0 / ranks))
    hits = {f"Hits@{k}": float(np.mean(ranks <= k)) for k in ks}
    return {"MRR": mrr, **hits}