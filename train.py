import os
import argparse
import torch
import torch.nn as nn
import numpy as np
from models import GCNBaseline, GCNGRUModel, EvolveGCNOModel, EvolveGCNHModel, LinkPredictor
from utils import load_dataset, get_negative_edges, compute_metrics

def main():
    parser = argparse.ArgumentParser(description="Dynamic Link Prediction Training")
    parser.add_argument('--dataset', type=str, required=True, help="Path to the dataset .pt file")
    parser.add_argument('--model_type', type=str, default='gcn_gru', 
                        choices=['gcn', 'gcn_gru', 'evolve_gcn_o', 'evolve_gcn_h'])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--window_size', type=int, default=5, help="Number of past snapshots to look at")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data using pre-split configurations
    train_snapshots, val_snapshots, _ = load_dataset(args.dataset)

    in_channels = train_snapshots[0].x.size(1)
    hidden_channels = 64
    out_channels = 32

    if args.model_type == 'gcn':
        model = GCNBaseline(in_channels, hidden_channels, out_channels).to(device)
    elif args.model_type == 'gcn_gru':
        model = GCNGRUModel(in_channels, hidden_channels, out_channels).to(device)
    elif args.model_type == 'evolve_gcn_o':
        model = EvolveGCNOModel(in_channels, hidden_channels, out_channels).to(device)
    elif args.model_type == 'evolve_gcn_h':
        model = EvolveGCNHModel(in_channels, hidden_channels, out_channels).to(device)

    predictor = LinkPredictor().to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(predictor.parameters()), lr=args.lr)
    criterion = nn.BCELoss()

    best_val_auc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        predictor.train()
        total_loss = 0
        count = 0

        # Slide window across training snapshots
        for i in range(args.window_size, len(train_snapshots)):
            optimizer.zero_grad()
            
            history = [s.to(device) for s in train_snapshots[i - args.window_size: i]]
            target_snapshot = train_snapshots[i].to(device)
            
            # FIXED: All models except standard static 'gcn' take the full history list
            if args.model_type == 'gcn':
                node_emb = model(history[-1].x, history[-1].edge_index)
            else:
                node_emb = model(history)

            pos_edges = target_snapshot.edge_index
            neg_edges = get_negative_edges(pos_edges, target_snapshot.x.size(0)).to(device)

            pos_preds = predictor(node_emb, pos_edges)
            neg_preds = predictor(node_emb, neg_edges)

            loss = criterion(pos_preds, torch.ones_like(pos_preds)) + criterion(neg_preds, torch.zeros_like(neg_preds))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1

        # Validation phase
        model.eval()
        predictor.eval()
        val_metrics_list = []

        with torch.no_grad():
            for i in range(len(val_snapshots)):
                history_pool = train_snapshots + val_snapshots
                idx = len(train_snapshots) + i
                history = [s.to(device) for s in history_pool[idx - args.window_size: idx]]
                target_snapshot = history_pool[idx].to(device)

                # FIXED: Applied the same conditional switch for evaluation execution branches
                if args.model_type == 'gcn':
                    node_emb = model(history[-1].x, history[-1].edge_index)
                else:
                    node_emb = model(history)

                pos_edges = target_snapshot.edge_index
                neg_edges = get_negative_edges(pos_edges, target_snapshot.x.size(0)).to(device)

                pos_preds = predictor(node_emb, pos_edges)
                neg_preds = predictor(node_emb, neg_edges)

                snapshot_metrics = compute_metrics(pos_preds, neg_preds)
                val_metrics_list.append(snapshot_metrics)

        mean_metrics = {k: np.mean([m[k] for m in val_metrics_list]) for k in val_metrics_list[0].keys()}

        print(f"Epoch {epoch:02d} | Train Loss: {total_loss/count:.4f} | "
              f"Val AUC: {mean_metrics['AUC']:.4f} | Val MRR: {mean_metrics['MRR']:.4f} | "
              f"Val Hits@10: {mean_metrics['Hits@10']:.4f}")

        if mean_metrics['AUC'] > best_val_auc:
            best_val_auc = mean_metrics['AUC']
            checkpoint = {
                'model_state': model.state_dict(),
                'predictor_state': predictor.state_dict(),
                'args': args
            }
            torch.save(checkpoint, 'best_model.pt')

if __name__ == '__main__':
    main()