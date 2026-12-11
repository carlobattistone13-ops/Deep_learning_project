import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")
FIGURES_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
