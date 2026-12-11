"""Section 1 of the notebook: paths, skeleton code, device and run settings for Part 4.

Every other script imports this module first, so the skeleton files (load_data.py, data.py, train.py, metrics.py)
can be imported afterwards.

Folder layout (the repository): the skeleton code is in the repository root and these scripts are in part4/.
Everything the scripts produce is written to folders in the repository root (not submitted):
    load_data.py, data.py, train.py, metrics.py   <- skeleton code (unchanged)
    data/                                         <- dataset cache (downloaded on the first run)
    part4_outputs/                                <- results JSON files and figures
    checkpoints/                                  <- trained models
    part4/                                        <- these scripts
Set the environment variables PART4_DIR (folder for data/, part4_outputs/, checkpoints/) or SKELETON_DIR to use
other folders. (The notebook version also ran on Kaggle and Colab; the scripts are meant for a local machine.)
"""
import os
import sys
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # scripts save the figures to files instead of showing them
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(os.environ.get("PART4_DIR", SCRIPT_DIR.parent))        # repository root
SKELETON_DIR = Path(os.environ.get("SKELETON_DIR", WORK_DIR))

DATA_DIR = WORK_DIR / "data"                                # dataset cache (downloaded on the first run)
OUT_DIR = WORK_DIR / "part4_outputs"                        # results JSON and figures
OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR = WORK_DIR / "checkpoints"                         # trained models (not submitted)
CKPT_DIR.mkdir(exist_ok=True)

missing = [f for f in ["load_data.py", "data.py", "train.py", "metrics.py"] if not (SKELETON_DIR / f).exists()]
if missing:
    raise FileNotFoundError(f"{missing} not found in {SKELETON_DIR}: put the skeleton files in the repository root "
                            f"or set SKELETON_DIR")
sys.path.insert(0, str(SKELETON_DIR))

if torch.cuda.is_available():
    device = "cuda"
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    device = "mps"                                          # Apple-silicon GPU
else:
    device = "cpu"

# ---- run settings ----
SEEDS = [0, 1, 2]                  # final runs of Q4.1 and Q4.2; most scripts accept --seeds 0 for a quick test


def cfg_id(cfg):
    """Short id of a configuration, used in the keys of the saved runs and in the checkpoint names."""
    return hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


if __name__ == "__main__":
    print("skeleton:", SKELETON_DIR, "| data:", DATA_DIR, "| outputs:", OUT_DIR)
    print("torch", torch.__version__, "| device:", device, "|",
          torch.cuda.get_device_name(0) if device == "cuda" else "")
