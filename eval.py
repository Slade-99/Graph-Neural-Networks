import argparse
import csv
import os
import torch
import numpy as np
from models import GCNBaseline, GCNGRUModel, EvolveGCNOModel, EvolveGCNHModel, LinkPredictor
from utils import load_dataset, get_negative_edges, compute_metrics

def main():
    parser = argparse.ArgumentParser(description="Dynamic Link Prediction Evaluation")
    parser.add_argument('--checkpoint', type=str, default='best_model.pt')
    parser.add_argument('--output_csv', type=str, default='benchmark_results.csv')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = checkpoint['args']

    train_snapshots, val_snapshots, test_snapshots = load_dataset(train_args.dataset)
    
    in_channels = train_snapshots[0].x.size(1)
    hidden_channels = 64
    out_channels = 32

    if train_args.model_type == 'gcn':
        model = GCNBaseline(in_channels, hidden_channels, out_channels).to(device)
    elif train_args.model_type == 'gcn_gru':
        model = GCNGRUModel(in_channels, hidden_channels, out_channels).to(device)
    elif train_args.model_type == 'evolve_gcn_o':
        model = EvolveGCNOModel(in_channels, hidden_channels, out_channels).to(device)
    elif train_args.model_type == 'evolve_gcn_h':
        model = EvolveGCNHModel(in_channels, hidden_channels, out_channels).to(device)

    predictor = LinkPredictor().to(device)
    model.load_state_dict(checkpoint['model_state'])
    predictor.load_state_dict(checkpoint['predictor_state'])

    model.eval()
    predictor.eval()

    test_metrics_list = []
    history_pool = val_snapshots + test_snapshots

    with torch.no_grad():
        for i in range(len(test_snapshots)):
            idx = len(val_snapshots) + i
            history = [s.to(device) for s in history_pool[idx - train_args.window_size: idx]]
            target_snapshot = history_pool[idx].to(device)

            # FIXED: Handle history versus static snapshot requirements
            if train_args.model_type == 'gcn':
                node_emb = model(history[-1].x, history[-1].edge_index)
            else:
                node_emb = model(history)

            pos_edges = target_snapshot.edge_index
            neg_edges = get_negative_edges(pos_edges, target_snapshot.x.size(0)).to(device)

            pos_preds = predictor(node_emb, pos_edges)
            neg_preds = predictor(node_emb, neg_edges)

            snapshot_metrics = compute_metrics(pos_preds, neg_preds)
            test_metrics_list.append(snapshot_metrics)

    mean_metrics = {k: np.mean([m[k] for m in test_metrics_list]) for k in test_metrics_list[0].keys()}

    dataset_name = os.path.basename(train_args.dataset)
    print(f"\n{'='*60}")
    print(f"Final Test Results for {dataset_name} ({train_args.model_type})")
    print(f"{'='*60}")
    for metric_name, val in mean_metrics.items():
        print(f"{metric_name:<12}: {val:.4f}")
    print(f"{'='*60}\n")

    file_exists = os.path.isfile(args.output_csv)
    headers = ['Dataset', 'Model', 'Test_AUC', 'Test_AP', 'Test_MRR', 'Test_Hits@10', 'Test_Hits@20', 'Test_Hits@50']
    
    with open(args.output_csv, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
            
        writer.writerow([
            dataset_name, 
            train_args.model_type, 
            round(mean_metrics['AUC'], 4), 
            round(mean_metrics['AP'], 4), 
            round(mean_metrics['MRR'], 4), 
            round(mean_metrics['Hits@10'], 4), 
            round(mean_metrics['Hits@20'], 4), 
            round(mean_metrics['Hits@50'], 4)
        ])

if __name__ == '__main__':
    main()