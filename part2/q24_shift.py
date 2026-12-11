"""Q2.4 Inductive biases of MLPs, experiment 2: shifted test images.

The three baseline MLPs are evaluated (no retraining) on test images shifted circularly by 0, 1, 2, ..., 32 pixels
(dense for small shifts, then up to half of the image), horizontally (to the right) and vertically (down).
Check: at shift 0 the accuracy equals the baseline test accuracy, 29.63%.
Writes results/q24_shift_mlp.json and figures/q24_shift.png. About 1 minute on a laptop CPU.
    python q24_shift.py
"""
import json

import matplotlib.pyplot as plt

from config import RESULTS_DIR, FIGURES_DIR, SEEDS
from training import load_base_mlp, test_loader
from inductive_bias import SHIFTS, shift_curve


def main():
    mlp_models = [load_base_mlp(seed) for seed in SEEDS]
    mlp_shift_mean,  mlp_shift_std  = shift_curve(mlp_models, test_loader, dims=3)    # horizontal
    mlp_vshift_mean, mlp_vshift_std = shift_curve(mlp_models, test_loader, dims=2)    # vertical
    print(f"{'shift':>5} | {'horizontal':>13} | {'vertical':>13}")
    for i, s in enumerate(SHIFTS):
        print(f"{s:5d} | {100 * mlp_shift_mean[i]:5.2f} ± {100 * mlp_shift_std[i]:4.2f} | "
              f"{100 * mlp_vshift_mean[i]:5.2f} ± {100 * mlp_vshift_std[i]:4.2f}")

    with open(RESULTS_DIR / "q24_shift_mlp.json", "w") as f:
        json.dump({"shifts": SHIFTS,
                   "horizontal": {"mean": mlp_shift_mean.tolist(), "std": mlp_shift_std.tolist()},
                   "vertical":   {"mean": mlp_vshift_mean.tolist(), "std": mlp_vshift_std.tolist()}}, f, indent=1)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.errorbar(SHIFTS, 100 * mlp_shift_mean, yerr=100 * mlp_shift_std, marker="o", capsize=3,
                label="MLP 2x256, horizontal shift")
    ax.errorbar(SHIFTS, 100 * mlp_vshift_mean, yerr=100 * mlp_vshift_std, marker="s", capsize=3,
                label="MLP 2x256, vertical shift")
    ax.axhline(10, color="grey", linestyle="--", label="chance (10%)")
    ax.set(xlabel="shift of the test images (pixels, circular)", ylabel="test accuracy (%)",
           title="Q2.4: test accuracy under shifts")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q24_shift.png", dpi=150)
    plt.close(fig)
    print("saved", RESULTS_DIR / "q24_shift_mlp.json", "and", FIGURES_DIR / "q24_shift.png")


if __name__ == "__main__":
    main()
