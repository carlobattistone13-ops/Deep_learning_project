"""Sections 11 and 16 of the notebook: cross-attention over image regions.

For a few test images we generate a caption greedily and, for every generated word, take the cross-attention weights of
the last decoder block at the position that produced it, averaged over the 4 heads: 64 weights summing to 1, reshaped to
the 8x8 grid and overlaid on the image (bilinear upsampling to 64x64). Caveats: attention shows where information is
read from, not what caused the word, and the maps are coarse.
"""
from config import device, OUT_DIR     # first: sets the matplotlib backend and the skeleton import path
import torch
import matplotlib.pyplot as plt

from data_prep import data, itos, EOS, PAD, test_img_loader
from decoding import greedy_decode


def plot_attention(model, indices, max_words=9, fname="q41_attention.png"):
    model.eval()
    imgs = torch.stack([test_img_loader.dataset[i][0] for i in indices]).to(device)
    seq, attn = greedy_decode(model, imgs, return_attn=True)
    fig, axes = plt.subplots(len(indices), max_words + 1, figsize=(1.7 * (max_words + 1), 1.9 * len(indices)))
    for r, i in enumerate(indices):
        raw = data["test"]["images"][i].permute(1, 2, 0)
        axes[r, 0].imshow(raw); axes[r, 0].set_title("input", fontsize=8)
        words = []
        for t, tok in enumerate(seq[r, 1:].tolist()):          # step t produced token t+1
            if tok in (EOS, PAD):
                break
            words.append((itos[tok], attn[t][r].mean(0).view(8, 8)))
        for c in range(max_words):
            ax = axes[r, c + 1]
            ax.imshow(raw)
            if c < len(words):
                w, a = words[c]
                ax.imshow(a, cmap="jet", alpha=0.5, extent=(-0.5, 63.5, 63.5, -0.5), interpolation="bilinear")
                ax.set_title(w, fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT_DIR / fname, dpi=150); plt.close(fig)
    print("saved", OUT_DIR / fname)
