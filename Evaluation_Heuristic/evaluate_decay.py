"""
Evaluate topological heuristics for temporal link prediction on AS-733
using a TIME-DECAYED CUMULATIVE graph.

Instead of every historical edge counting equally (plain cumulative,
evaluate.py) or only the last k snapshots counting at all (sliding window,
evaluate_sliding.py), here every historical edge is assigned a recency
weight and heuristics are computed on the WEIGHTED graph:

    w_uv = sum_{i=1}^{t} lambda^{t-i} * 1[(u,v) in G_i]

An edge seen very recently (i close to t) gets weight close to 1; an edge
seen long ago gets exponentially small weight. lambda in (0, 1) controls
the decay rate (lambda close to 1 = slow decay / long memory, lambda close
to 0 = fast decay / short memory -- similar in spirit to the sliding
window's k, but smooth/continuous instead of a hard cutoff).

This weight accumulates efficiently via a simple recurrence instead of
recomputing the whole sum from scratch every step:

    w_uv(i) = lambda * w_uv(i-1) + 1[(u,v) in G_i]

Since heuristics.py's functions assume unweighted graphs (they use plain
degree/neighbor counts), this file defines WEIGHTED versions of each
heuristic that use edge weight and weighted degree ("strength") instead.

Consistent with the cumulative protocol you settled on earlier: the decayed
weighted graph W is built ONCE from train+val (frozen), then used to score
every test snapshot -- it does not keep growing/decaying through test.

Usage:
    python evaluate_time_decay.py --data /path/to/as733.pt --lam 0.9 \
        --num_neg 1 --seeds 501 502 503 504 505 506 507 508 509 510
"""

import argparse
import numpy as np
import torch
import networkx as nx
from scipy import sparse
from scipy.sparse.linalg import eigs
from scipy import stats

from metrics import auc_score, average_precision, mean_average_precision, mrr_and_hits


# --------------------------------------------------------------------------
# Data utilities
# --------------------------------------------------------------------------

def pyg_to_nx(data):
    """Convert a PyG Data object (edge_index only, undirected) to networkx.Graph."""
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    ei = data.edge_index.numpy()
    edges = list(zip(ei[0].tolist(), ei[1].tolist()))
    G.add_edges_from(edges)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def build_time_decayed_graph(ordered_snapshots, lam):
    """
    ordered_snapshots: temporally ordered list of PyG Data objects (e.g.
        train + val). The LAST snapshot in this list is treated as t (the
        "current" time the decay is anchored to); the first is the oldest.

    Returns a networkx.Graph W where every edge ever observed across the
    snapshots is present, with a 'weight' attribute equal to:
        w_uv = sum_{i=1}^{t} lambda^{t-i} * 1[(u,v) in G_i]
    computed via the incremental recurrence w(i) = lambda*w(i-1) + indicator,
    which is mathematically identical to the closed-form sum but only
    requires one pass through the snapshots.
    """
    if not (0.0 < lam < 1.0):
        raise ValueError("lam (decay factor) must be in (0, 1)")

    num_nodes = ordered_snapshots[0].num_nodes
    weight = {}  # frozenset({u, v}) -> accumulated weight

    for data in ordered_snapshots:
        # Decay all existing weights by one time step.
        for key in list(weight.keys()):
            weight[key] *= lam

        ei = data.edge_index.numpy()
        edges_this_snapshot = set(
            frozenset(e) for e in zip(ei[0].tolist(), ei[1].tolist()) if e[0] != e[1]
        )
        for fe in edges_this_snapshot:
            weight[fe] = weight.get(fe, 0.0) + 1.0

    W = nx.Graph()
    W.add_nodes_from(range(num_nodes))
    for fe, w in weight.items():
        u, v = tuple(fe)
        W.add_edge(u, v, weight=w)
    return W


# --------------------------------------------------------------------------
# Weighted heuristic scorers
# --------------------------------------------------------------------------

def _strength(W, node):
    """Weighted degree ('strength') of a node."""
    return W.degree(node, weight="weight") if node in W else 0.0


def weighted_common_neighbors(W, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u not in W or v not in W:
            continue
        common = set(W[u]) & set(W[v])
        s = 0.0
        for z in common:
            w_uz = W[u][z]["weight"]
            w_vz = W[v][z]["weight"]
            s += 0.5 * (w_uz + w_vz)
        scores[i] = s
    return scores


def weighted_adamic_adar(W, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u not in W or v not in W:
            continue
        common = set(W[u]) & set(W[v])
        s = 0.0
        for z in common:
            w_uz = W[u][z]["weight"]
            w_vz = W[v][z]["weight"]
            strength_z = _strength(W, z)
            # log(1 + strength) avoids issues when strength < 1 (which can
            # happen with decayed weights, unlike plain integer degrees)
            denom = np.log(1.0 + strength_z)
            if denom > 0:
                s += 0.5 * (w_uz + w_vz) / denom
        scores[i] = s
    return scores


def weighted_resource_allocation(W, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u not in W or v not in W:
            continue
        common = set(W[u]) & set(W[v])
        s = 0.0
        for z in common:
            w_uz = W[u][z]["weight"]
            w_vz = W[v][z]["weight"]
            strength_z = _strength(W, z)
            if strength_z > 0:
                s += 0.5 * (w_uz + w_vz) / strength_z
        scores[i] = s
    return scores


def weighted_preferential_attachment(W, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        scores[i] = _strength(W, u) * _strength(W, v)
    return scores


def _weighted_adjacency_and_index(W):
    nodes = list(W.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    A = nx.to_scipy_sparse_array(W, nodelist=nodes, format="csr", dtype=np.float64, weight="weight")
    return A, idx


def weighted_katz(W, pairs, beta=None, beta_frac=0.9):
    """Katz index computed on the WEIGHTED adjacency matrix."""
    A, idx = _weighted_adjacency_and_index(W)
    n = A.shape[0]

    if beta is None:
        try:
            lam_max = abs(eigs(A, k=1, which="LM", return_eigenvectors=False)[0])
        except Exception:
            lam_max = max(abs(np.linalg.eigvals(A.toarray())))
        if lam_max == 0:
            lam_max = 1.0
        beta = beta_frac / lam_max

    I = sparse.identity(n, format="csc")
    M = (I - beta * A).tocsc()
    katz_mat = sparse.linalg.inv(M) - I

    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u in idx and v in idx:
            scores[i] = katz_mat[idx[u], idx[v]]
    return scores


def weighted_local_path(W, pairs, beta=0.01):
    """Local Path index (A^2 + beta*A^3) on the WEIGHTED adjacency matrix."""
    A, idx = _weighted_adjacency_and_index(W)
    A2 = A @ A
    A3 = A2 @ A
    LP = A2 + beta * A3

    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u in idx and v in idx:
            scores[i] = LP[idx[u], idx[v]]
    return scores


def weighted_personalized_pagerank(W, pairs, alpha=0.85, symmetrize=True):
    """Personalized PageRank using edge weights (networkx supports this natively)."""
    sources = set()
    for u, v in pairs:
        sources.add(u)
        if symmetrize:
            sources.add(v)

    ppr_vectors = {}
    for s in sources:
        if s not in W:
            ppr_vectors[s] = {}
            continue
        personalization = {n: 0.0 for n in W.nodes()}
        personalization[s] = 1.0
        try:
            ppr_vectors[s] = nx.pagerank(
                W, alpha=alpha, personalization=personalization,
                weight="weight", max_iter=200
            )
        except nx.PowerIterationFailedConvergence:
            ppr_vectors[s] = nx.pagerank(
                W, alpha=alpha, personalization=personalization,
                weight="weight", max_iter=500, tol=1e-4
            )

    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        s_uv = ppr_vectors.get(u, {}).get(v, 0.0)
        if symmetrize:
            s_vu = ppr_vectors.get(v, {}).get(u, 0.0)
            scores[i] = 0.5 * (s_uv + s_vu)
        else:
            scores[i] = s_uv
    return scores


WEIGHTED_HEURISTICS = {
    "WeightedCommonNeighbors": weighted_common_neighbors,
    "WeightedAdamicAdar": weighted_adamic_adar,
    "WeightedResourceAllocation": weighted_resource_allocation,
    "WeightedPreferentialAttachment": weighted_preferential_attachment,
    "WeightedKatz": weighted_katz,
    "WeightedLocalPath": weighted_local_path,
    "WeightedPersonalizedPageRank": weighted_personalized_pagerank,
}


# --------------------------------------------------------------------------
# Edge selection / negative sampling (edge presence, ignoring weight magnitude)
# --------------------------------------------------------------------------

def get_new_edges(W, G_target):
    """Edges present in G_target but not already present (any weight) in W."""
    e_hist = set(frozenset(e) for e in W.edges())
    e_target = set(frozenset(e) for e in G_target.edges())
    new = e_target - e_hist
    return [tuple(e) for e in new]


def sample_negative_edges(W, G_target, num_samples, rng):
    """Sample node pairs absent from both W and G_target."""
    nodes = list(W.nodes())
    n = len(nodes)
    existing = set(frozenset(e) for e in W.edges()) | set(
        frozenset(e) for e in G_target.edges()
    )
    negs = []
    max_tries = num_samples * 50
    tries = 0
    while len(negs) < num_samples and tries < max_tries:
        u, v = rng.choice(n, size=2, replace=False)
        u, v = nodes[u], nodes[v]
        fe = frozenset((u, v))
        if fe not in existing:
            negs.append((u, v))
            existing.add(fe)
        tries += 1
    return negs


# --------------------------------------------------------------------------
# Single-seed evaluation for one heuristic across all test snapshots
# --------------------------------------------------------------------------

def evaluate_heuristic_one_seed(W, test_snapshots, heuristic_fn, num_neg_per_pos, seed):
    rng = np.random.default_rng(seed)

    all_pos_scores, all_neg_scores = [], []
    per_query_pos_neg = []
    per_edge_rank_data = []

    for data in test_snapshots:
        G_target = pyg_to_nx(data)

        pos_edges = get_new_edges(W, G_target)
        if len(pos_edges) == 0:
            continue

        neg_edges = sample_negative_edges(
            W, G_target, num_samples=len(pos_edges) * num_neg_per_pos, rng=rng
        )
        if len(neg_edges) == 0:
            continue

        pos_scores = heuristic_fn(W, pos_edges)
        neg_scores = heuristic_fn(W, neg_edges)

        all_pos_scores.append(pos_scores)
        all_neg_scores.append(neg_scores)
        per_query_pos_neg.append((pos_scores, neg_scores))

        for ps in pos_scores:
            per_edge_rank_data.append((ps, neg_scores))

    if not all_pos_scores:
        return None

    pos_scores_cat = np.concatenate(all_pos_scores)
    neg_scores_cat = np.concatenate(all_neg_scores)

    results = {
        "AUC": auc_score(pos_scores_cat, neg_scores_cat),
        "AP": average_precision(pos_scores_cat, neg_scores_cat),
        "mAP": mean_average_precision(per_query_pos_neg),
    }
    results.update(mrr_and_hits(per_edge_rank_data, ks=(10, 20, 50)))
    return results


# --------------------------------------------------------------------------
# Multi-seed aggregation
# --------------------------------------------------------------------------

def mean_ci(values, confidence=0.95):
    values = np.array(values, dtype=float)
    mean = values.mean()
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    if len(values) > 1:
        se = sd / np.sqrt(len(values))
        h = se * stats.t.ppf((1 + confidence) / 2.0, len(values) - 1)
    else:
        h = 0.0
    return mean, sd, (mean - h, mean + h)


def run_full_evaluation(W, test_snapshots, num_neg_per_pos=1, seeds=range(501, 511)):
    metric_names = ["AUC", "AP", "mAP", "MRR", "Hits@10", "Hits@20", "Hits@50"]
    summary = {}

    for name, fn in WEIGHTED_HEURISTICS.items():
        print(f"\n=== {name} ===")
        per_seed_results = {m: [] for m in metric_names}

        for seed in seeds:
            res = evaluate_heuristic_one_seed(W, test_snapshots, fn, num_neg_per_pos, seed)
            if res is None:
                continue
            for m in metric_names:
                per_seed_results[m].append(res[m])
            print(f"  seed {seed}: " + ", ".join(f"{m}={res[m]:.4f}" for m in metric_names))

        summary[name] = {}
        for m in metric_names:
            mean, sd, ci = mean_ci(per_seed_results[m])
            summary[name][m] = {"mean": mean, "sd": sd, "ci95": ci}
            print(f"  {m}: {mean:.4f} +/- {sd:.4f}  (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])")

    return summary


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="path to .pt file")
    parser.add_argument("--lam", type=float, default=0.9,
                         help="decay factor lambda in (0,1); closer to 1 = longer memory")
    parser.add_argument("--num_neg", type=int, default=1, help="negatives per positive edge")
    parser.add_argument("--max_test_snapshots", type=int, default=None,
                         help="limit number of test snapshots for a quick test run")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(501, 511)))
    args = parser.parse_args()

    data_dict = torch.load(args.data, weights_only=False)
    train_snapshots = data_dict["train"]
    val_snapshots = data_dict["val"]
    test_snapshots = data_dict["test"]
    if args.max_test_snapshots:
        test_snapshots = test_snapshots[: args.max_test_snapshots]

    print(f"train snapshots: {len(train_snapshots)}, val snapshots: {len(val_snapshots)}, "
          f"test snapshots: {len(test_snapshots)}")

    # Build the time-decayed weighted history graph ONCE from train+val,
    # anchored at the end of val (t = last val snapshot). Frozen for all
    # test predictions, consistent with the plain cumulative protocol.
    history_snapshots = train_snapshots + val_snapshots
    W = build_time_decayed_graph(history_snapshots, lam=args.lam)
    print(f"Time-decayed history graph W (lambda={args.lam}): "
          f"{W.number_of_nodes()} nodes, {W.number_of_edges()} weighted edges")
    print(f"Seeds: {args.seeds}")

    run_full_evaluation(W, test_snapshots, num_neg_per_pos=args.num_neg, seeds=args.seeds)


if __name__ == "__main__":
    main()