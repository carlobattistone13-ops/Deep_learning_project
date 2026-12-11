"""Q4.2, Section 16 of the notebook: cross-attention over image regions.

The same four test images as in Q4.1 (Section 11), with the seed-0 model of a pretrained variant (by default the frozen
one), so that the attention maps can be compared with those of the CNN trained from scratch (q41_attention.png).
Loads the model from checkpoints/ (saved by q42_train.py); nothing is trained. Writes part4_outputs/q42_attention.png
(frozen) or q42_attention_finetune.png.
    python q42_attention.py
    python q42_attention.py --variant finetune
"""
import argparse

from config import device, CKPT_DIR, cfg_id     # first: skeleton import path
import torch

from data_prep import MAX_LEN, V
from q42_model import PretrainedCaptioner
from q42_train import VARIANTS
from attention_plot import plot_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=list(VARIANTS), default="frozen")
    best_name = parser.parse_args().variant
    _cfg = VARIANTS[best_name]
    model_q42 = PretrainedCaptioner(V, _cfg["d"], _cfg["layers"], _cfg["heads"], MAX_LEN, _cfg["dropout"],
                                    finetune=_cfg["finetune"], img_drop=_cfg["img_drop"], aux=_cfg["aux"] > 0).to(device)
    model_q42.load_state_dict(torch.load(CKPT_DIR / f"q42_{best_name}_{cfg_id(_cfg)}_seed0.pt", map_location=device))
    plot_attention(model_q42, [0, 125, 250, 375],
                   fname="q42_attention.png" if best_name == "frozen" else f"q42_attention_{best_name}.png")


if __name__ == "__main__":
    main()
