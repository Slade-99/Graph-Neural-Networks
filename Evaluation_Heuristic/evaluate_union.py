"""
Evaluate topological heuristics for temporal link prediction on AS-733.

Protocol (standard "next snapshot" temporal link prediction):
  - For each consecutive pair of snapshots (G_t, G_{t+1}) in a split:
      * G_t provides the observed topology used to COMPUTE heuristic scores
      * Positive edges = edges present in G_{t+1} but not in G_t (new links)
      * Negative edges = sampled non-edges (not present in G_t nor G_{t+1})
  - Score all pos+neg pairs with each heuristic computed on G_t.
  - Aggregate metrics per snapshot-transition, then across transitions.
  - Repeat over >=10 random seeds (only the negative sampling is seed
    dependent) and report mean +/- SD as well as a confidence interval.

Usage:
    python evaluate.py --data /path/to/as733.pt --split test --num_neg 1 \
        --seeds 501 502 503 504 505 506 507 508 509 510
"""

import argparse
import numpy as np
import torch
import networkx as nx
from scipy import stats
import pandas as pd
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


def build_cumulative_graph(snapshot_list):
    """
    Union all edges seen across a list of PyG Data snapshots into a single
    static graph H. Used to build the "history" graph from train+val before
    predicting on test. Order doesn't matter for the final structure (it's
    a set union) -- what matters is that H represents everything observed
    up to the start of the test period.
    """
    H = nx.Graph()
    for data in snapshot_list:
        H.add_nodes_from(range(data.num_nodes))
        ei = data.edge_index.numpy()
        edges = list(zip(ei[0].tolist(), ei[1].tolist()))
        H.add_edges_from(edges)
    H.remove_edges_from(nx.selfloop_edges(H))
    return H


def get_new_edges(G_t, G_next):
    """Edges present in G_next but not G_t (both undirected, same node set)."""
    e_t = set(frozenset(e) for e in G_t.edges())
    e_next = set(frozenset(e) for e in G_next.edges())
    new = e_next - e_t
    return [tuple(e) for e in new]


def sample_negative_edges(G_t, G_next, num_samples, rng):
    """
    Sample node pairs that are NOT edges in G_t and NOT edges in G_next
    (true negatives w.r.t. both current and future topology).
    """
    nodes = list(G_t.nodes())
    n = len(nodes)
    existing = set(frozenset(e) for e in G_t.edges()) | set(
        frozenset(e) for e in G_next.edges()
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
# Single-seed evaluation for one heuristic across all snapshot transitions
# --------------------------------------------------------------------------

def evaluate_heuristic_one_seed(H, test_snapshots, heuristic_fn, num_neg_per_pos, seed):
    """
    H: cumulative history graph built from train+val (fixed / static,
       computed once outside this function and passed in for efficiency
       across seeds/heuristics).
    test_snapshots: list of PyG Data objects from the test split. Each one
       is evaluated independently against H (H does NOT grow during test --
       every test snapshot is predicted from the same train+val history).

    For each test snapshot G_test:
        positives = edges in G_test that are NOT already in H
                    (i.e., links that formed after the train+val period)
        negatives = sampled pairs absent from both H and G_test
    """
    rng = np.random.default_rng(seed)

    all_pos_scores, all_neg_scores = [], []
    per_query_pos_neg = []     # for mAP: grouped per test snapshot
    per_edge_rank_data = []    # for MRR/Hits: one (pos, negs) per positive edge

    for data in test_snapshots:
        G_test = pyg_to_nx(data)

        pos_edges = get_new_edges(H, G_test)
        if len(pos_edges) == 0:
            continue

        neg_edges = sample_negative_edges(
            H, G_test, num_samples=len(pos_edges) * num_neg_per_pos, rng=rng
        )
        if len(neg_edges) == 0:
            continue

        pos_scores = heuristic_fn(H, pos_edges)
        neg_scores = heuristic_fn(H, neg_edges)

        all_pos_scores.append(pos_scores)
        all_neg_scores.append(neg_scores)
        per_query_pos_neg.append((pos_scores, neg_scores))

        # For MRR/Hits@K: rank each positive against ALL negatives sampled
        # for this test snapshot (a common per-snapshot negative pool).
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


def run_full_evaluation(H, test_snapshots, num_neg_per_pos=1, seeds=range(501, 511), save_path="results_union.csv"):
    """
    H: cumulative train+val history graph (built once via build_cumulative_graph).
    test_snapshots: list of PyG Data objects from the test split.
    """
    metric_names = ["AUC", "AP", "mAP", "MRR", "Hits@10", "Hits@20", "Hits@50"]
    summary = {}
    csv_rows = []

    for name, fn in HEURISTICS.items():
        print(f"\n=== {name} ===")
        per_seed_results = {m: [] for m in metric_names}

        for seed in seeds:
            res = evaluate_heuristic_one_seed(H, test_snapshots, fn, num_neg_per_pos, seed)
            if res is None:
                continue
            for m in metric_names:
                per_seed_results[m].append(res[m])
            print(f"  seed {seed}: " + ", ".join(f"{m}={res[m]:.4f}" for m in metric_names))

        summary[name] = {}
        row = {"Heuristic": name}
        for m in metric_names:
            mean, sd, ci = mean_ci(per_seed_results[m])
            summary[name][m] = {"mean": mean, "sd": sd, "ci95": ci}
            row[f"{m}_mean"] = mean
            row[f"{m}_sd"] = sd
            print(f"  {m}: {mean:.4f} +/- {sd:.4f}  (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])")
        
        csv_rows.append(row)
    
    df = pd.DataFrame(csv_rows)
    df.to_csv(save_path, index=False)

    return summary


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="path to .pt file")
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

    # Build the cumulative history graph H = union(train, val) ONCE.
    # This is fixed / static for every test snapshot and every heuristic --
    # we do NOT let H grow as we walk through test.
    H = build_cumulative_graph(train_snapshots + val_snapshots)
    print(f"Cumulative history graph H: {H.number_of_nodes()} nodes, "
          f"{H.number_of_edges()} edges")
    print(f"Seeds: {args.seeds}")

    run_full_evaluation(H, test_snapshots, num_neg_per_pos=args.num_neg, seeds=args.seeds)


if __name__ == "__main__":
    main()