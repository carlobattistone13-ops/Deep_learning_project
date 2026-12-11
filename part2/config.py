"""Paths, skeleton code, device and seeds for Part 2.

Every other script imports this module first, so the skeleton files (load_data.py, data.py, train.py, metrics.py)
can be imported afterwards.

Folder layout (the repository): the skeleton code is in the repository root and these scripts are in part2/.
Everything the scripts produce is written to folders in the repository root (not submitted):
    load_data.py, data.py, train.py, metrics.py   <- skeleton code (unchanged)
    data/                                         <- dataset cache (downloaded on the first run)
    results/                                      <- numbers (JSON)
    figures/                                      <- plots
    checkpoints/                                  <- trained models
    part2/                                        <- these scripts
Set the environment variables PART2_DIR (folder for data/, results/, figures/, checkpoints/) or SKELETON_DIR to use
other folders.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # scripts save the figures to files instead of opening windows
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(os.environ.get("PART2_DIR", SCRIPT_DIR.parent))        # repository root
SKELETON_DIR = Path(os.environ.get("SKELETON_DIR", WORK_DIR))

RESULTS_DIR = WORK_DIR / "results"
FIGURES_DIR = WORK_DIR / "figures"
CKPT_DIR = WORK_DIR / "checkpoints"
for d in (RESULTS_DIR, FIGURES_DIR, CKPT_DIR):
    d.mkdir(exist_ok=True)

missing = [f for f in ["load_data.py", "data.py", "train.py", "metrics.py"] if not (SKELETON_DIR / f).exists()]
if missing:
    raise FileNotFoundError(f"{missing} not found in {SKELETON_DIR}: put the skeleton files in the repository root "
                            f"or set SKELETON_DIR")
sys.path.insert(0, str(SKELETON_DIR))

# The reported numbers were obtained on CPU (as in Q2.1 and Q2.2). Set the environment variable USE_GPU=1 to use a
# GPU if there is one (results can then differ very slightly).
USE_GPU = os.environ.get("USE_GPU", "0") == "1"
device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")

SEEDS = [0, 1, 2]


if __name__ == "__main__":
    print("skeleton:", SKELETON_DIR, "| results:", RESULTS_DIR, "| figures:", FIGURES_DIR)
    print("torch", torch.__version__, "| device:", device)
