import pandas as pd

# Define the file path
file_path = "/home/azwad/Works/GNN/gnn_citation_dataset/processed/nodes_final.parquet"

try:
    # Read the parquet file
    df = pd.read_parquet(file_path)
    
    # Get and print the columns
    print("--- File Loaded Successfully ---")
    print(f"Total Columns: {len(df.columns)}")
    print(f"Total Rows: {len(df)}")
    print("\n--- Column Names ---")
    for col in df.columns:
        print(f"- {col}")
        
    # Optional: Show a quick preview of the first few rows
    print("\n--- Data Preview ---")
    print(df.head())

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found. Please check the path.")
except Exception as e:
    print(f"An error occurred: {e}")