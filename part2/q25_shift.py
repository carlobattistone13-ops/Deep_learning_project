"""Q2.5: the shift experiment with the CNN, compared with the MLP, and the check "shift modulo 8".

Prediction from Q1.1: convolutions with circular padding and ReLU are equivariant to every circular shift, but a 2x2
max-pooling with stride 2 is equivariant only to even shifts, which it halves. After three poolings, only shifts that
are multiples of 2^3 = 8 reach the last 8x8 feature map as an exact circular shift, and global average pooling then
removes it. The accuracy at shifts 8, 16, 24 and 32 must therefore be EXACTLY the accuracy without a shift.

* The three selected CNNs (lr 3e-3) are loaded from checkpoints/ (check: the two printed lists must be equal) and the
  shift experiment of Q2.4 is repeated with the same functions. The MLP curves are read from
  results/q24_shift_mlp.json (written by q24_shift.py).
* Figure: horizontal (left) and vertical (right) shifts; grey vertical lines at the multiples of 8.
* Check: a shift of 10 pixels is a shift of 2 followed by a shift of 8, which does not change the output of the CNN,
  so shifts that differ by 8 (2 and 10, 6 and 14) must give IDENTICAL accuracies for every seed.
Writes results/q25_shift_cnn.json and figures/q25_shift.png. About 2 minutes on a laptop CPU.
    python q25_shift.py
"""
import json

import torch
import matplotlib.pyplot as plt

from config import RESULTS_DIR, FIGURES_DIR, SEEDS
from common import evaluate
from training import test_loader
from inductive_bias import SHIFTS, shift_curve, shifted_accuracy
from cnn import load_cnn, run_cnn, BEST_CNN_LR


def main():
    cnn_models = [load_cnn(seed) for seed in SEEDS]
    # check: must equal the saved test accuracies
    print([round(evaluate(m, test_loader)["acc"], 4) for m in cnn_models],
          [round(run_cnn(BEST_CNN_LR, s)["test_acc"], 4) for s in SEEDS])

    # MLP curves of Q2.4
    mlp = json.load(open(RESULTS_DIR / "q24_shift_mlp.json"))
    assert mlp["shifts"] == SHIFTS
    mlp_shift_mean,  mlp_shift_std  = torch.tensor(mlp["horizontal"]["mean"]), torch.tensor(mlp["horizontal"]["std"])
    mlp_vshift_mean, mlp_vshift_std = torch.tensor(mlp["vertical"]["mean"]),   torch.tensor(mlp["vertical"]["std"])

    # shifts: the same functions as for the MLP in Q2.4
    cnn_shift_mean,  cnn_shift_std  = shift_curve(cnn_models, test_loader, dims=3)    # horizontal
    cnn_vshift_mean, cnn_vshift_std = shift_curve(cnn_models, test_loader, dims=2)    # vertical

    print(f"\n{'shift':>5} | {'MLP horiz.':>13} | {'CNN horiz.':>13} | {'MLP vert.':>13} | {'CNN vert.':>13}")
    for i, s in enumerate(SHIFTS):
        print(f"{s:5d} | {100 * mlp_shift_mean[i]:5.2f} ± {100 * mlp_shift_std[i]:4.2f} | "
              f"{100 * cnn_shift_mean[i]:5.2f} ± {100 * cnn_shift_std[i]:4.2f} | "
              f"{100 * mlp_vshift_mean[i]:5.2f} ± {100 * mlp_vshift_std[i]:4.2f} | "
              f"{100 * cnn_vshift_mean[i]:5.2f} ± {100 * cnn_vshift_std[i]:4.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, direction, mlp_m, mlp_s, cnn_m, cnn_s in [
            (axes[0], "horizontal", mlp_shift_mean,  mlp_shift_std,  cnn_shift_mean,  cnn_shift_std),
            (axes[1], "vertical",   mlp_vshift_mean, mlp_vshift_std, cnn_vshift_mean, cnn_vshift_std)]:
        ax.errorbar(SHIFTS, 100 * mlp_m, yerr=100 * mlp_s, marker="o", capsize=3, label="MLP 2x256")
        ax.errorbar(SHIFTS, 100 * cnn_m, yerr=100 * cnn_s, marker="s", capsize=3, label="CNN")
        for s in [8, 16, 24, 32]:                                    # multiples of 8: exact invariance expected
            ax.axvline(s, color="grey", alpha=0.2)
        ax.axhline(10, color="grey", linestyle="--", label="chance")
        ax.set(xlabel=f"{direction} shift (pixels, circular)", title=f"{direction} shift")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q25_shift.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "q25_shift_cnn.json", "w") as f:
        json.dump({"shifts": SHIFTS,
                   "horizontal": {"mean": cnn_shift_mean.tolist(),  "std": cnn_shift_std.tolist()},
                   "vertical":   {"mean": cnn_vshift_mean.tolist(), "std": cnn_vshift_std.tolist()}}, f, indent=1)
    print("saved", RESULTS_DIR / "q25_shift_cnn.json", "and", FIGURES_DIR / "q25_shift.png")

    # check: the accuracy of the CNN depends only on the shift modulo 8
    print()
    for a, b in [(2, 10), (6, 14)]:                       # pairs that differ by 8
        for dims, name in [(3, "horizontal"), (2, "vertical")]:
            acc_a = [shifted_accuracy(m, test_loader, a, dims) for m in cnn_models]
            acc_b = [shifted_accuracy(m, test_loader, b, dims) for m in cnn_models]
            print(f"{name:<10} shift {a:2d}: {acc_a}  |  shift {b:2d}: {acc_b}")


if __name__ == "__main__":
    main()
