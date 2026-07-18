"""
Evaluate topological heuristics for temporal link prediction on AS-733
using a SLIDING WINDOW history graph (instead of a fully cumulative one).

Protocol:
  - All snapshots are laid out in temporal order: train + val + test.
  - For each test snapshot at global index i, the "history" graph used to
    compute heuristic scores is built from ONLY the most recent k snapshots
    immediately preceding it: snapshots[i-k : i]  (k = --window_size).
  - Positives = edges in test snapshot i that are NOT in that window graph
    (i.e., links that formed within the window's follow-up period).
  - Negatives = sampled pairs absent from both the window graph and the
    test snapshot.
  - This window slides forward as i increases, so (unlike the cumulative
    version) older snapshots eventually "fall out" of the history graph --
    the heuristic only ever sees the most recent k snapshots, not all of
    history. This is the main way this file differs from the cumulative
    evaluate.py.

Usage:
    python evaluate_sliding.py --data /path/to/as733.pt --window_size 5 \
        --num_neg 1 --seeds 501 502 503 504 505 506 507 508 509 510
"""

import argparse
import numpy as np
import torch
import networkx as nx
from scipy import stats

from heuristics import HEURISTICS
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


def build_window_graph(snapshot_list):
    """
    Union all edges from a LIST of PyG Data snapshots (the current window)
    into a single graph. Same mechanics as a cumulative graph, but the
    caller only ever passes in the last k snapshots, not all of history.
    """
    W = nx.Graph()
    for data in snapshot_list:
        W.add_nodes_from(range(data.num_nodes))
        ei = data.edge_index.numpy()
        edges = list(zip(ei[0].tolist(), ei[1].tolist()))
        W.add_edges_from(edges)
    W.remove_edges_from(nx.selfloop_edges(W))
    return W


def get_new_edges(G_hist, G_target):
    """Edges present in G_target but not in G_hist (both undirected, same node set)."""
    e_hist = set(frozenset(e) for e in G_hist.edges())
    e_target = set(frozenset(e) for e in G_target.edges())
    new = e_target - e_hist
    return [tuple(e) for e in new]


def sample_negative_edges(G_hist, G_target, num_samples, rng):
    """
    Sample node pairs that are NOT edges in G_hist and NOT edges in
    G_target (true negatives w.r.t. both the window history and the
    snapshot being predicted).
    """
    nodes = list(G_hist.nodes())
    n = len(nodes)
    existing = set(frozenset(e) for e in G_hist.edges()) | set(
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
            existing.add(fe)  # avoid resampling duplicates
        tries += 1
    return negs


# --------------------------------------------------------------------------
# Single-seed evaluation for one heuristic across all test snapshots
# --------------------------------------------------------------------------

def evaluate_heuristic_one_seed(all_snapshots, test_start_idx, window_size,
                                 heuristic_fn, num_neg_per_pos, seed):
    """
    all_snapshots: full temporally-ordered list of PyG Data objects
                   (train + val + test concatenated, in order).
    test_start_idx: index into all_snapshots where the test split begins.
    window_size (k): number of most-recent snapshots to union into the
                   history graph for each test prediction.

    For test snapshot at global index i (i >= test_start_idx):
        window_snaps = all_snapshots[max(0, i - window_size) : i]
        W = union of edges in window_snaps
        positives  = edges in all_snapshots[i] not in W
        negatives  = sampled pairs absent from both W and all_snapshots[i]
    """
    rng = np.random.default_rng(seed)

    all_pos_scores, all_neg_scores = [], []
    per_query_pos_neg = []     # for mAP: grouped per test snapshot
    per_edge_rank_data = []    # for MRR/Hits: one (pos, negs) per positive edge

    for i in range(test_start_idx, len(all_snapshots)):
        window_start = max(0, i - window_size)
        window_snaps = all_snapshots[window_start:i]
        if len(window_snaps) == 0:
            continue  # no history yet to compute heuristics from

        W = build_window_graph(window_snaps)
        G_target = pyg_to_nx(all_snapshots[i])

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


def run_full_evaluation(all_snapshots, test_start_idx, window_size,
                         num_neg_per_pos=1, seeds=range(501, 511)):
    metric_names = ["AUC", "AP", "mAP", "MRR", "Hits@10", "Hits@20", "Hits@50"]
    summary = {}

    for name, fn in HEURISTICS.items():
        print(f"\n=== {name} (window_size={window_size}) ===")
        per_seed_results = {m: [] for m in metric_names}

        for seed in seeds:
            res = evaluate_heuristic_one_seed(
                all_snapshots, test_start_idx, window_size, fn, num_neg_per_pos, seed
            )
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
    parser.add_argument("--window_size", type=int, required=True,
                         help="number of most-recent snapshots to use as history (k)")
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

    # Concatenate in temporal order: train, val, test. The window for a
    # test snapshot can (and typically will, near the start of test) reach
    # back into val and even train snapshots -- that's expected, since the
    # window just wants "the last k snapshots before this point in time"
    # regardless of which split they were originally labeled as.
    all_snapshots = train_snapshots + val_snapshots + test_snapshots
    test_start_idx = len(train_snapshots) + len(val_snapshots)

    print(f"train snapshots: {len(train_snapshots)}, val snapshots: {len(val_snapshots)}, "
          f"test snapshots: {len(test_snapshots)}")
    print(f"Total snapshots: {len(all_snapshots)}, test starts at index {test_start_idx}")
    print(f"Window size (k): {args.window_size}")
    print(f"Seeds: {args.seeds}")

    run_full_evaluation(
        all_snapshots, test_start_idx, args.window_size,
        num_neg_per_pos=args.num_neg, seeds=args.seeds
    )


if __name__ == "__main__":
    main()