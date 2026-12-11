"""Q2.5: the CNN and its saved training runs.

Three blocks of [3x3 convolution -> ReLU -> 2x2 max-pooling] with 16, 32 and 64 channels, then global average pooling
and a linear layer to the 10 classes.
  * padding=1 keeps the size of the feature map at each convolution; each max-pooling halves it: 64 -> 32 -> 16 -> 8.
  * padding_mode="circular": the border wraps around (indices mod n), exactly as in Q1.1. Together with the circular
    shifts of torch.roll, this makes the convolutions exactly equivariant to the shifts we test.
  * Global average pooling (AdaptiveAvgPool2d(1)) averages each of the 64 channels over all positions: this is the
    function g(x) of Q1.1(b), which is translation invariant.
  * 24,234 parameters, 133 times fewer than the MLP (3,214,346) and 5 times fewer than the linear model (122,890).

run_cnn(lr, seed, permuted) is the same as run_study of Q2.3: it trains the CNN with Adam, 50 epochs and no early
stopping (the protocol of Q2.3), saves the numbers to results/q25_cnn_runs.json and the model to checkpoints/, and
skips runs that are already saved. All models are saved because the shift experiment needs them (about 100 KB each).

Run it directly to print the architecture and the parameter counts:
    python cnn.py
"""
import json

import torch
import torch.nn as nn

from config import device, RESULTS_DIR, CKPT_DIR
from load_data import CLASSES
from train import count_parameters
from training import train_on, loaders
from inductive_bias import make_permuted_loaders


def make_cnn(channels=(16, 32, 64), dropout=0.0):
    """Small CNN: [3x3 conv -> ReLU -> 2x2 max-pool] per block, then global average pooling and a linear layer."""
    layers = []
    in_ch = 3
    for out_ch in channels:
        layers += [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="circular"),  # keeps 64x64, 32x32, ...
                   nn.ReLU(),
                   nn.MaxPool2d(2)]                         # halves height and width: 64 -> 32 -> 16 -> 8
        in_ch = out_ch
    layers += [nn.AdaptiveAvgPool2d(1),                     # global average pooling: (B, 64, 8, 8) -> (B, 64, 1, 1)
               nn.Flatten(),                                # -> (B, 64)
               nn.Dropout(dropout),
               nn.Linear(in_ch, len(CLASSES))]              # -> (B, 10) class scores
    return nn.Sequential(*layers)


CNN_FILE = RESULTS_DIR / "q25_cnn_runs.json"
cnn_results = json.load(open(CNN_FILE)) if CNN_FILE.exists() else {}
_perm_loaders = None


def run_cnn(lr, seed, permuted=False):
    """Train the CNN with Adam(lr), 50 epochs, no early stopping (same protocol as the MLP in Q2.3).
    Saves the numbers to CNN_FILE and the model to checkpoints/; skips runs that are already saved."""
    global _perm_loaders
    key = f"lr={lr} | seed={seed} | permuted={permuted}"
    if key not in cnn_results:
        if permuted and _perm_loaders is None:
            _perm_loaders = make_permuted_loaders()
        r = train_on(make_model=make_cnn,
                     make_optimizer=lambda m: torch.optim.Adam(m.parameters(), lr=lr),
                     seed=seed, epochs=50, loaders=_perm_loaders if permuted else loaders)
        cnn_results[key] = {"lr": lr, "seed": seed, "permuted": permuted,
                            **{k: r[k] for k in ["best_epoch", "best_val_acc", "train_acc_at_best", "test_acc",
                                                 "train_acc", "val_acc", "train_eval_loss", "val_loss"]},
                            "test_preds": r["test_preds"].tolist()}
        with open(CNN_FILE, "w") as f:
            json.dump(cnn_results, f, indent=1)
        torch.save(r["model"].state_dict(),
                   CKPT_DIR / f"q25_cnn_lr{lr}_seed{seed}{'_perm' if permuted else ''}.pt")
    return cnn_results[key]


CNN_LRS = [3e-4, 1e-3, 3e-3]     # around the usual 1e-3 for Adam on CNNs, one step (factor 3) below and above
BEST_CNN_LR = 3e-3               # selected on the validation set (best mean over 3 seeds), see q25_train.py


def load_cnn(seed, lr=BEST_CNN_LR, permuted=False):
    """A trained CNN from checkpoints/ (saved by run_cnn), ready for evaluation."""
    model = make_cnn()
    model.load_state_dict(torch.load(CKPT_DIR / f"q25_cnn_lr{lr}_seed{seed}{'_perm' if permuted else ''}.pt",
                                     map_location="cpu"))
    model.to(device).eval()
    return model


if __name__ == "__main__":
    from training import make_base_mlp
    cnn = make_cnn()
    print(cnn)
    print("output shape:", tuple(cnn(torch.zeros(5, 3, 64, 64)).shape))
    print(f"CNN parameters: {count_parameters(cnn):,}")
    print(f"MLP parameters: {count_parameters(make_base_mlp()):,}")
