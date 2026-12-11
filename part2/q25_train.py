"""Q2.5 From MLPs to CNNs: training runs of the CNN (learning-rate selection, 3 seeds, permuted pixels).

"The same protocol" as for the MLP means the same budget (50 epochs, no early stopping), optimizer (Adam), batch size
and seeds, and a learning rate SELECTED ON THE VALIDATION SET, as in Q2.2; it does not mean the same learning rate.
The MLP needs a very small learning rate (1e-5): each first-layer unit has 12,288 inputs, so small changes of all its
weights add up to a large change of its output. A CNN filter has only 3 x 3 x 3 = 27 inputs, so the CNN needs larger
steps. For Adam on CNNs about 1e-3 is a usual value; we try one step (factor 3) below and above it, with seed 0.

1. Grid 3e-4, 1e-3, 3e-3 with seed 0. 1e-3 and 3e-3 were tied (57.1%) and the best value lay at the upper end of the
   grid, so:
   (a) one larger learning rate, 1e-2 (seed 0), to check that the optimum lies inside the grid: 41.0%, clearly worse;
   (b) the two tied values with seeds 1 and 2; the best MEAN validation accuracy is 3e-3 (58.20 ± 1.05% against
       55.87 ± 1.10% for 1e-3): the tie with seed 0 was a coincidence. Selected: BEST_CNN_LR = 3e-3.
2. Pixel permutation: the selected CNN is trained from scratch on the permuted images of Q2.4 (same permutation,
   seed 123), seeds 0-2. A 3x3 filter combines neighbouring pixels to detect edges and textures; after the permutation
   the nine pixels under a filter come from unrelated places in the image, so the CNN should lose most of its advantage.

11 runs of about 6.5 minutes on a laptop CPU (about 7.7 s per epoch), i.e. about 70 minutes the first time. Every run is
saved to results/q25_cnn_runs.json and checkpoints/ and is not repeated, so afterwards the script takes a few seconds.
    python q25_train.py
    python q25_train.py --speed-test     (optional: 2 epochs, only to measure the time per epoch)
"""
import argparse
import time

import torch

from config import SEEDS
from training import train_on, loaders, fmt_ms
from cnn import make_cnn, run_cnn, CNN_LRS, BEST_CNN_LR


def speed_test():
    start = time.time()
    test_run = train_on(make_model=make_cnn,
                        make_optimizer=lambda m: torch.optim.Adam(m.parameters(), lr=1e-3),
                        seed=0, epochs=2, loaders=loaders)
    print(f"{(time.time() - start) / 2:.1f} s per epoch | val acc after 2 epochs: {max(test_run['val_acc']):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speed-test", action="store_true")
    if parser.parse_args().speed_test:
        speed_test()
        return

    # 1. choosing the learning rate on the validation set (seed 0)
    for lr in CNN_LRS:
        r = run_cnn(lr, seed=0)
        print(f"lr {lr:<7} | best epoch {r['best_epoch']:2d} | train@50 {r['train_acc'][-1]:.4f} | "
              f"val {r['best_val_acc']:.4f} | test {r['test_acc']:.4f}")

    # (a) is the optimum inside the grid? one more learning rate above the largest one
    r = run_cnn(1e-2, seed=0)
    print(f"lr 0.01    | best epoch {r['best_epoch']:2d} | train@50 {r['train_acc'][-1]:.4f} | val {r['best_val_acc']:.4f}")

    # (b) the two tied learning rates with 3 seeds: select the best MEAN validation accuracy
    print()
    for lr in [1e-3, 3e-3]:
        rs = [run_cnn(lr, seed) for seed in SEEDS]          # seed 0 is already saved and is not retrained
        val = [r["best_val_acc"] for r in rs]
        print(f"lr {lr:<6} | val {fmt_ms(val)} | per seed {[round(v, 4) for v in val]} | "
              f"best epochs {[r['best_epoch'] for r in rs]}")
    print("selected learning rate:", BEST_CNN_LR)

    # 2. pixel permutation with the CNN
    print()
    perm_cnn_runs = [run_cnn(BEST_CNN_LR, seed, permuted=True) for seed in SEEDS]
    for r in perm_cnn_runs:
        print(f"permuted | seed {r['seed']} | best epoch {r['best_epoch']:2d} | train@50 {r['train_acc'][-1]:.4f} | "
              f"val {r['best_val_acc']:.4f} | test {r['test_acc']:.4f}")


if __name__ == "__main__":
    main()
