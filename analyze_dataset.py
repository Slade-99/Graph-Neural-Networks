import argparse
import torch
from torch_geometric.data import Data

def analyze_dataset(file_path):
    print(f"\n{'='*50}")
    print(f"Analyzing: {file_path}")
    print(f"{'='*50}")
    
    try:
        # The critical fix for PyTorch 2.6+: weights_only=False
        data = torch.load(file_path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    print(f"Top-level data structure: {type(data)}\n")

    if isinstance(data, dict):
        print("Structure: Dictionary. Keys found:")
        for key, val in data.items():
            print(f"\n--- Key: '{key}' ---")
            print(f"Type: {type(val)}")
            
            if isinstance(val, list):
                print(f"Length: {len(val)} items.")
                if len(val) > 0:
                    first_item = val[0]
                    print(f"Type of item [0]: {type(first_item)}")
                    print(f"Item [0] content: {first_item}")
                    
                    # If it's a PyG Data object, let's look inside
                    if isinstance(first_item, Data):
                        print(f"Node features (x) shape: {getattr(first_item, 'x', 'None')}")
                        print(f"Edge index shape: {getattr(first_item, 'edge_index', 'None')}")
                        print(f"Edge attributes: {getattr(first_item, 'edge_attr', 'None')}")
                        if hasattr(first_item, 'time'):
                            print(f"Timestamp/Time: {first_item.time}")
            else:
                print(f"Value: {val}")

    elif isinstance(data, list):
        print("Structure: List (Flat array of snapshots)")
        print(f"Length: {len(data)} items.")
        if len(data) > 0:
            first_item = data[0]
            print(f"\nType of item [0]: {type(first_item)}")
            print(f"Item [0] content: {first_item}")
            
            if isinstance(first_item, Data):
                print(f"Node features (x) shape: {getattr(first_item, 'x', 'None')}")
                print(f"Edge index shape: {getattr(first_item, 'edge_index', 'None')}")
                if hasattr(first_item, 'time'):
                    print(f"Timestamp/Time: {first_item.time}")
    else:
        print("Unknown data structure:")
        print(data)
    print(f"{'='*50}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Inspect a PyTorch Geometric .pt dataset.")
    parser.add_argument('--dataset', type=str, required=True, help="Path to the .pt file")
    args = parser.parse_args()
    
    analyze_dataset(args.dataset)