"""Q2.4 Inductive biases of MLPs, experiment 3: pixel permutation.

All images (training, validation and test) are shuffled with the same fixed permutation of the 64 x 64 pixel positions
(seed 123). The figure shows one test image (class "train") before and after the permutation.
The baseline MLP of Q2.3 (same configuration, 50 epochs, seeds 0-2) is then trained FROM SCRATCH on the permuted images
(about 4 minutes on a laptop CPU; these runs are not cached).

Result: validation 37.43 ± 0.47% against 37.50 ± 0.52%, test 30.30 ± 0.50% against 29.63 ± 0.40%, no *: the permutation
does not change anything for the MLP. The first layer computes the sum of (weight x pixel) over all pixels, and the
order of the terms does not matter, so permuting the pixels is equivalent to permuting the weights.
Writes figures/q24_permuted_example.png and results/q24_permutation_mlp.json.
    python q24_permutation.py
"""
import json

import matplotlib.pyplot as plt

from config import RESULTS_DIR, FIGURES_DIR, SEEDS
from load_data import CLASSES
from common import data
from training import STUDY_BASE, train_config_on, runs_of, fmt_ms, compare, loaders
from inductive_bias import PERM_SEED, make_permuted_loaders, to_displayable


def main():
    perm_loaders = make_permuted_loaders()

    i = 0                                                   # any test image
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.8))
    axes[0].imshow(to_displayable(loaders[2].dataset.images[i]))
    axes[0].set_title(f"original ({CLASSES[data['test']['labels'][i]]})", fontsize=9)
    axes[1].imshow(to_displayable(perm_loaders[2].dataset.images[i]))
    axes[1].set_title("pixels permuted", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q24_permuted_example.png", dpi=150)
    plt.close(fig)
    print("saved", FIGURES_DIR / "q24_permuted_example.png")

    base_runs = runs_of(STUDY_BASE)                         # saved in Q2.3, not retrained
    base_val  = [r["best_val_acc"] for r in base_runs]
    base_test = [r["test_acc"] for r in base_runs]

    perm_runs = []
    for seed in SEEDS:
        r = train_config_on(STUDY_BASE, seed, perm_loaders)     # same configuration and budget as the Q2.3 baseline
        perm_runs.append(r)
        print(f"seed {seed} | best epoch {r['best_epoch']:2d} | train@50 {r['train_acc'][-1]:.4f} | "
              f"val {r['best_val_acc']:.4f} | test {r['test_acc']:.4f}")

    perm_val  = [r["best_val_acc"] for r in perm_runs]
    perm_test = [r["test_acc"] for r in perm_runs]
    print(f"\npermuted: val {fmt_ms(perm_val)} ({compare(perm_val, base_val)}) | "
          f"test {fmt_ms(perm_test)} ({compare(perm_test, base_test)})")
    print(f"original: val {fmt_ms(base_val)} | test {fmt_ms(base_test)}")

    with open(RESULTS_DIR / "q24_permutation_mlp.json", "w") as f:
        json.dump({"perm_seed": PERM_SEED,
                   "runs": [{k: r[k] for k in ["seed", "best_epoch", "best_val_acc", "test_acc", "train_acc"]}
                            for r in perm_runs]}, f, indent=1)
    print("saved", RESULTS_DIR / "q24_permutation_mlp.json")


if __name__ == "__main__":
    main()
