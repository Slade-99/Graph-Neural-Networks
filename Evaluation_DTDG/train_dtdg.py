"""
Train and evaluate all 6 discrete-time dynamic graph models (EvolveGCN-H,
EvolveGCN-O, GCN-LSTM, DySAT, HTGN, ROLAND) on AS-733 link prediction.

Everything kept consistent with the earlier heuristic / Node2Vec+ML
experiments:
  - same metrics (metrics.py: AUC, AP, mAP, MRR, Hits@10/20/50)
  - same negative-edge ratio convention (--num_neg, default 50 this time,
    as you specified)
  - same seeds (501-510 default) with mean +/- SD and 95% CI aggregation
    (reusing evaluate.py's mean_ci)
  - edge existence / sampling logic reused directly from evaluate.py
    (get_new_edges, sample_negative_edges, pyg_to_nx) -- not reimplemented

What's genuinely different for this family of models, and unavoidably so:
  - These are RECURRENT models. Unlike the heuristics or the frozen
    Node2Vec embeddings, their node representations are only meaningful as
    the output of sequentially consuming snapshots in order -- there's no
    "static H" to hand them. So the model processes train+val snapshots
    in temporal order to learn, then CONTINUES rolling forward through the
    test snapshots at eval time (state carries over from the end of val).
    The "history graph used to define positive/negative candidates" is
    therefore a running union that grows as we move through time, not a
    frozen graph -- this is inherent to how temporal GNNs work, not a
    protocol choice.
  - Each model is retrained from scratch per seed (unlike the heuristics,
    which needed no training at all, and unlike the Node2Vec embeddings,
    which were trained once). This is standard practice for GNN papers:
    the multi-seed loop captures variance from weight initialization and
    training stochasticity, not just negative sampling.
  - Truncated backprop-through-time (truncation length 1): the loss at
    each snapshot transition is backpropagated immediately, then recurrent
    state is detached before moving to the next snapshot. This keeps
    memory bounded regardless of how many hundreds of snapshots AS-733 has,
    at the cost of not propagating gradients across long time horizons --
    a standard, practical trade-off for streaming/online temporal GNN
    training.

Results are written to CSV (not printed as the primary output) --
`--raw_csv` gets one row per (model, seed) with every metric; `--summary_csv`
gets one row per (model, metric) with mean/sd/95% CI across seeds.

Usage:
    python train_dtdg.py --data /path/to/as733.pt --num_neg 50 \
        --seeds 501 502 503 504 505 506 507 508 509 510 \
        --epochs 5 --hidden_dim 64 --device auto \
        --raw_csv results_raw.csv --summary_csv results_summary.csv
"""

import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import evaluate as ev  # reuse pyg_to_nx, get_new_edges, sample_negative_edges, mean_ci
from metrics import auc_score, average_precision, mean_average_precision, mrr_and_hits
from init import MODEL_REGISTRY, InnerProductDecoder


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available, falling back to CPU.")
        return "cpu"
    return device


def build_model(name, in_dim, hidden_dim, window):
    cls = MODEL_REGISTRY[name]
    if name == "DySAT":
        return cls(in_dim, hidden_dim, window=window)
    if name == "HTGN":
        return cls(in_dim, hidden_dim, curvature=1.0)
    return cls(in_dim, hidden_dim)


# --------------------------------------------------------------------------
# Precompute per-snapshot tensors and nx graphs once (shared across all
# models/seeds/epochs -- avoids redundant PyG->networkx conversion).
# --------------------------------------------------------------------------

def precompute_snapshots(snapshots, device):
    xs, edge_indices, nx_graphs = [], [], []
    for data in snapshots:
        xs.append(data.x.float().to(device))
        edge_indices.append(data.edge_index.to(device))
        nx_graphs.append(ev.pyg_to_nx(data))
    return xs, edge_indices, nx_graphs


# --------------------------------------------------------------------------
# Single-seed train + eval for one model
# --------------------------------------------------------------------------

def run_one_seed(model_name, train_val, test, num_nodes, in_dim, hidden_dim,
                  window, num_neg_per_pos, epochs, lr, seed, device):
    set_seed(seed)
    rng = np.random.default_rng(seed)

    xs_tv, eis_tv, graphs_tv = train_val
    xs_te, eis_te, graphs_te = test

    model = build_model(model_name, in_dim, hidden_dim, window).to(device)
    decoder = InnerProductDecoder().to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(decoder.parameters()), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    # --- Training: roll through train+val in order, predict t from state after t-1 ---
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.init_state(num_nodes, device)
        model.train()

        z = model.forward_snapshot(xs_tv[0], eis_tv[0])
        G_running = graphs_tv[0].copy()

        for t in range(1, len(train_val[0])):
            pos_edges = ev.get_new_edges(G_running, graphs_tv[t])
            if pos_edges:
                neg_edges = ev.sample_negative_edges(
                    G_running, graphs_tv[t], len(pos_edges) * num_neg_per_pos, rng
                )
                if neg_edges:
                    pairs = torch.tensor(pos_edges + neg_edges, dtype=torch.long, device=device)
                    labels = torch.cat([
                        torch.ones(len(pos_edges), device=device),
                        torch.zeros(len(neg_edges), device=device),
                    ])
                    logits = decoder(z, pairs)
                    loss = bce(logits, labels)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            model.detach_state()
            G_running.add_edges_from(graphs_tv[t].edges())
            z = model.forward_snapshot(xs_tv[t], eis_tv[t])

    # --- Evaluation: continue rolling forward through test snapshots ---
    model.eval()
    all_pos_scores, all_neg_scores = [], []
    per_query_pos_neg = []
    per_edge_rank_data = []

    with torch.no_grad():
        for t in range(len(test[0])):
            pos_edges = ev.get_new_edges(G_running, graphs_te[t])
            if pos_edges:
                neg_edges = ev.sample_negative_edges(
                    G_running, graphs_te[t], len(pos_edges) * num_neg_per_pos, rng
                )
                if neg_edges:
                    pos_pairs = torch.tensor(pos_edges, dtype=torch.long, device=device)
                    neg_pairs = torch.tensor(neg_edges, dtype=torch.long, device=device)
                    pos_scores = torch.sigmoid(decoder(z, pos_pairs)).cpu().numpy()
                    neg_scores = torch.sigmoid(decoder(z, neg_pairs)).cpu().numpy()

                    all_pos_scores.append(pos_scores)
                    all_neg_scores.append(neg_scores)
                    per_query_pos_neg.append((pos_scores, neg_scores))
                    for ps in pos_scores:
                        per_edge_rank_data.append((ps, neg_scores))

            G_running.add_edges_from(graphs_te[t].edges())
            z = model.forward_snapshot(xs_te[t], eis_te[t])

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
# CSV output
# --------------------------------------------------------------------------

def write_raw_csv(path, rows, metric_names):
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["model", "seed"] + metric_names)
        for row in rows:
            writer.writerow(row)


def write_summary_csv(path, summary, metric_names):
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["model", "metric", "mean", "sd", "ci95_low", "ci95_high", "num_seeds"])
        for model_name, metrics_dict in summary.items():
            for m in metric_names:
                mean, sd, ci, n = metrics_dict[m]
                writer.writerow([model_name, m, mean, sd, ci[0], ci[1], n])


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+",
                         default=list(MODEL_REGISTRY.keys()),
                         help=f"which models to run, from {list(MODEL_REGISTRY.keys())}")
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--window", type=int, default=5, help="DySAT temporal attention window")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_neg", type=int, default=50, help="negatives per positive edge")
    parser.add_argument("--max_test_snapshots", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(501, 511)))
    parser.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--raw_csv", type=str, default="dtdg_results_raw.csv")
    parser.add_argument("--summary_csv", type=str, default="dtdg_results_summary.csv")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    data_dict = torch.load(args.data, weights_only=False)
    train_snapshots = data_dict["train"]
    val_snapshots = data_dict["val"]
    test_snapshots = data_dict["test"]
    if args.max_test_snapshots:
        test_snapshots = test_snapshots[: args.max_test_snapshots]

    train_val_snapshots = train_snapshots + val_snapshots
    num_nodes = train_snapshots[0].num_nodes
    in_dim = train_snapshots[0].x.shape[1]

    print(f"train+val snapshots: {len(train_val_snapshots)}, test snapshots: {len(test_snapshots)}")
    print(f"num_nodes: {num_nodes}, in_dim: {in_dim}")

    train_val_pre = precompute_snapshots(train_val_snapshots, device)
    test_pre = precompute_snapshots(test_snapshots, device)

    metric_names = ["AUC", "AP", "mAP", "MRR", "Hits@10", "Hits@20", "Hits@50"]

    # Clear/overwrite CSVs at the start of a run so re-runs don't silently append.
    for path in (args.raw_csv, args.summary_csv):
        if os.path.exists(path):
            os.remove(path)

    summary = {}
    for model_name in args.models:
        print(f"\n=== {model_name} ===")
        per_seed_results = {m: [] for m in metric_names}
        raw_rows = []

        for seed in args.seeds:
            res = run_one_seed(
                model_name, train_val_pre, test_pre, num_nodes, in_dim,
                args.hidden_dim, args.window, args.num_neg, args.epochs,
                args.lr, seed, device,
            )
            if res is None:
                print(f"  seed {seed}: no valid test transitions, skipped")
                continue
            print(f"  seed {seed}: " + ", ".join(f"{m}={res[m]:.4f}" for m in metric_names))
            for m in metric_names:
                per_seed_results[m].append(res[m])
            raw_rows.append([model_name, seed] + [res[m] for m in metric_names])

        write_raw_csv(args.raw_csv, raw_rows, metric_names)

        summary[model_name] = {}
        for m in metric_names:
            if per_seed_results[m]:
                mean, sd, ci = ev.mean_ci(per_seed_results[m])
                n = len(per_seed_results[m])
            else:
                mean, sd, ci, n = float("nan"), float("nan"), (float("nan"), float("nan")), 0
            summary[model_name][m] = (mean, sd, ci, n)
            print(f"  {m}: {mean:.4f} +/- {sd:.4f}  (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}], n={n})")

    write_summary_csv(args.summary_csv, summary, metric_names)
    print(f"\nRaw per-seed results written to: {args.raw_csv}")
    print(f"Aggregated summary written to: {args.summary_csv}")


if __name__ == "__main__":
    main()