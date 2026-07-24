# run_all.py

import subprocess
import sys

# Use the same Python interpreter that's running this script
PYTHON = sys.executable

DATASETS = [
    "as733.pt",
    "sbm.pt"
]



NUM_NEG = 50



def run(cmd):
    print("\n" + "=" * 80)
    print("Running:")
    print(" ".join(cmd))
    print("=" * 80)

    subprocess.run(cmd, check=True)


# ------------------------------------------------------------------
# Union
# ------------------------------------------------------------------
"""
for dataset in DATASETS_2:

    cmd = [
        PYTHON,
        "evaluate_ml.py",
        "--data", dataset,
        "--p", str(pq1[0]),
        "--q", str(pq1[1]),
        "--num_neg", str(NUM_NEG),
        "--seeds",str(501)
    ]

    run(cmd)

"""
# ------------------------------------------------------------------
# SBM
# ------------------------------------------------------------------

for dataset in DATASETS:

    cmd = [
        PYTHON,
        "train_dtdg.py",
        "--data", dataset,

        "--seeds",str(501)
    ]

    run(cmd)




print("\nAll experiments completed successfully.")


