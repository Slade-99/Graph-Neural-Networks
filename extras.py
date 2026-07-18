import torch
import numpy as np



data = torch.load("D:\Works\Graph-Neural-Networks\Evaluation_Heuristic\citation_data.pt", map_location='cpu', weights_only=False)
print(data['train'].keys())