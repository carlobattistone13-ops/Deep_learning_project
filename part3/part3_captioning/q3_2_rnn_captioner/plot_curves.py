import os
import sys
import math

import torch
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import common
from common import CKPT_DIR, FIGURES_DIR

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0

checkpoint = torch.load(os.path.join(CKPT_DIR, f"q3_2_rnn_seed{SEED}.pt"), map_location="cpu")
train_losses = checkpoint["train_losses"]
val_losses = checkpoint["val_losses"]
epochs = range(1, len(train_losses) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(epochs, train_losses, marker="o", label="train")
ax1.plot(epochs, val_losses, marker="o", label="validation")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy per token")
ax1.set_title("Loss")

ax2.plot(epochs, [math.exp(l) for l in train_losses], marker="o", label="train")
ax2.plot(epochs, [math.exp(l) for l in val_losses], marker="o", label="validation")
ax2.set_xlabel("epoch")
ax2.set_ylabel("perplexity")
ax2.set_title("Perplexity")

for ax in (ax1, ax2):
    ax.axvline(checkpoint["best_epoch"], color="gray", linestyle="--")
    ax.legend()

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, f"q32_curves_seed{SEED}.png"))
