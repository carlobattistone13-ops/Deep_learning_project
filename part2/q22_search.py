"""Q2.2, Steps 1-3: the MLP and the search for its configuration on the validation set.

Step 1, the model: make_mlp(depth, width, activation, dropout) (in common.py) stacks `depth` hidden layers
[Linear -> activation -> Dropout] between Flatten and the output layer. A hidden layer Linear(n_in, n_out) has
n_in * n_out + n_out parameters, so almost all parameters of an MLP are in the first layer (12,288 x width).
This script first prints the structure of a 2x256 MLP, its output shape and the parameter counts of all sizes.

Step 2, a general training function: train_model (in common.py) works with any model, optimizer, learning-rate
schedule, number of epochs and early-stopping patience, and also records the validation loss and the training accuracy
and loss (measured on the training images in eval mode, not shuffled) after every epoch.
--test-run: one sanity run (1 hidden layer of 256 ReLU units, Adam lr 1e-4, at most 30 epochs, patience 10, seed 0).

Step 3, the search: we tune ONE design choice at a time (a greedy, stage-wise search): try several values of one
choice, keep the best, and move on to the next choice. All runs use seed 0, at most 50 epochs and the validation
accuracy of the restored epoch.
  * Stage 1: learning rate (Adam, 1x256 ReLU): 1e-6 ... 1e-3.
  * Stage 2: optimizer: Adam, AdamW, RMSprop with the stage-1 learning rate; SGD and SGD with momentum 0.9 with their
    own learning rates (1e-3, 1e-2).
  * Stage 3: depth x width, {1, 2, 3} x {128, 256, 512}, ordered from the fewest to the most parameters.
  * Stage 4: activation (ReLU, Tanh, GELU).  Stage 5: dropout (0, 0.2, 0.5).
  * Stage 6: learning-rate schedule (none, cosine annealing over the 50 epochs, step decay x0.5 every 10 epochs).
  * Stage 7: early-stopping patience (10, 5, 20).
  * Tie rule (stages 3-7): among the options within 0.5 points of the best, take the first one listed (the simplest).
  * Stage 8: a single seed is noisy, so the 3 configurations with the highest seed-0 validation accuracy over all runs
    of stages 1-7 are rerun with seeds 1 and 2; among those within 0.5 points of the best MEAN, the one with the fewest
    parameters is selected.
Saves every run and the selected configuration to results/q22_search.json. About 15 minutes on a laptop CPU.
The stages are decided by differences of a few tenths of a point, smaller than the seed-to-seed noise, so on another
machine the search can select a different, equally good configuration; q22_final.py therefore uses the configuration
reported in Q2.2 by default (see its docstring).
    python q22_search.py
    python q22_search.py --test-run
"""
import argparse
import json
import time

import torch

from config import RESULTS_DIR, SEEDS
from train import count_parameters
from common import (make_mlp, ACTIVATIONS, make_optimizer_from, make_scheduler_from, train_model, mean_std)

BASE_CONFIG = {"lr": 1e-4, "optimizer": "adam", "depth": 1, "width": 256, "activation": "relu",
               "dropout": 0.0, "schedule": "none", "epochs": 50, "patience": 10}

search_results = {}   # (configuration, seed) -> result, so that no run is repeated
search_log = []       # one row per run, for the report


def run_config(cfg, seed=0):
    key = (json.dumps(cfg, sort_keys=True), seed)
    if key not in search_results:
        start = time.time()
        r = train_model(
            make_model=lambda: make_mlp(cfg["depth"], cfg["width"], ACTIVATIONS[cfg["activation"]], cfg["dropout"]),
            make_optimizer=lambda model: make_optimizer_from(cfg, model),
            make_scheduler=lambda optimizer: make_scheduler_from(cfg, optimizer),
            seed=seed, epochs=cfg["epochs"], patience=cfg["patience"])
        r["seconds"] = time.time() - start
        del r["model"]                        # keep only the numbers (saves memory)
        search_results[key] = r
        search_log.append({"config": dict(cfg), "seed": seed,
                           **{k: r[k] for k in ["n_params", "best_epoch", "epochs_run", "best_val_acc",
                                                "train_acc_at_best", "seconds"]}})
    return search_results[key]


TIE = 0.005   # 0.5 points of accuracy


def stage(title, cfg, options, tie_rule=True):
    """Try cfg updated with each option (a dict of changes) and return the selected configuration.
    Options must be listed from the simplest (or default) to the most complex.
    tie_rule=False: take the best validation accuracy.
    tie_rule=True:  among the options within TIE of the best, take the first one listed (the simplest)."""
    print(title)
    print(f"{'option':<40} | val acc | train acc | best ep | epochs | params    | time")
    rows = []
    for option in options:
        c = {**cfg, **option}
        r = run_config(c)
        rows.append((c, option, r))
        cap = "  (reached the epoch limit)" if r["epochs_run"] == c["epochs"] and r["best_epoch"] > c["epochs"] - c["patience"] else ""
        label = ", ".join(f"{k}={v}" for k, v in option.items())
        print(f"{label:<40} | {r['best_val_acc']:.4f}  | {r['train_acc_at_best']:.4f}    | {r['best_epoch']:7d} | "
              f"{r['epochs_run']:6d} | {r['n_params']:>9,} | {r['seconds']:4.0f}s{cap}")

    best_acc = max(r["best_val_acc"] for _, _, r in rows)
    if tie_rule:
        chosen = next(row for row in rows if row[2]["best_val_acc"] >= best_acc - TIE - 1e-9)
    else:
        chosen = next(row for row in rows if row[2]["best_val_acc"] == best_acc)
    c, option, r = chosen
    note = "" if r["best_val_acc"] == best_acc else f" (best was {best_acc:.4f}; within 0.5 points, so we keep the simpler option)"
    print(f"-> selected: {option} (val acc {r['best_val_acc']:.4f}){note}")
    return c


def check_model():
    # Step 1b: structure, output shape and number of parameters
    print(make_mlp(depth=2, width=256))
    x = torch.zeros(5, 3, 64, 64)                     # a fake batch of 5 images
    print("output shape:", tuple(make_mlp(depth=2, width=256)(x).shape))
    print()
    print("depth | width | parameters")
    for depth in [0, 1, 2, 3]:
        for width in [128, 256, 512]:
            if depth == 0 and width != 128:
                continue                              # depth 0 = linear model, width is not used
            print(f"{depth:5d} | {width if depth else '-':>5} | {count_parameters(make_mlp(depth, width)):,}")


def test_run():
    # Step 2b: one MLP run
    run = train_model(make_model=lambda: make_mlp(depth=1, width=256),
                      make_optimizer=lambda model: torch.optim.Adam(model.parameters(), lr=1e-4),
                      seed=0, epochs=30, patience=10, verbose=True)
    print(f"parameters: {run['n_params']:,} | epochs run: {run['epochs_run']} | best epoch: {run['best_epoch']}")
    print(f"at the best epoch: train acc {run['train_acc_at_best']:.4f} | val acc {run['best_val_acc']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-run", action="store_true")
    check_model()
    if parser.parse_args().test_run:
        test_run()
        return

    cfg = dict(BASE_CONFIG)
    cfg = stage("Stage 1: learning rate (Adam)", cfg, [{"lr": lr} for lr in [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]],
                tie_rule=False)
    lr1 = cfg["lr"]
    cfg = stage("Stage 2: optimizer", cfg, [
        {"optimizer": "adam", "lr": lr1},
        {"optimizer": "adamw", "lr": lr1},
        {"optimizer": "rmsprop", "lr": lr1},
        {"optimizer": "sgd", "lr": 1e-3},
        {"optimizer": "sgd", "lr": 1e-2},
        {"optimizer": "sgd_momentum", "lr": 1e-3},
        {"optimizer": "sgd_momentum", "lr": 1e-2},
    ], tie_rule=False)
    # options ordered from the fewest to the most parameters, so that the tie rule keeps the smaller model
    arch = sorted([(d, w) for d in [1, 2, 3] for w in [128, 256, 512]],
                  key=lambda dw: count_parameters(make_mlp(*dw)))
    cfg = stage("Stage 3: depth x width", cfg, [{"depth": d, "width": w} for d, w in arch])
    cfg = stage("Stage 4: activation", cfg, [{"activation": a} for a in ["relu", "tanh", "gelu"]])
    cfg = stage("Stage 5: dropout", cfg, [{"dropout": p} for p in [0.0, 0.2, 0.5]])
    cfg = stage("Stage 6: learning-rate schedule", cfg, [{"schedule": s} for s in ["none", "cosine", "step"]])
    cfg = stage("Stage 7: early-stopping patience", cfg, [{"patience": p} for p in [10, 5, 20]])
    print()
    print("configuration after stage 7:", cfg)

    # Stage 8: confirm the 3 best configurations with 3 seeds
    seed0 = [(r["best_val_acc"], cfg_json) for (cfg_json, seed), r in search_results.items() if seed == 0]
    top3 = [json.loads(cfg_json) for _, cfg_json in sorted(seed0, reverse=True)[:3]]

    print("Stage 8: 3 seeds for the 3 best configurations")
    candidates = []
    for c in top3:
        accs = [run_config(c, seed)["best_val_acc"] for seed in SEEDS]
        m, s = mean_std(accs)
        n_params = run_config(c, 0)["n_params"]
        candidates.append((m, n_params, c))
        print(f"{100 * m:.2f} ± {100 * s:.2f} %   per seed {[round(a, 4) for a in accs]}   {n_params:,} params   {c}")

    # tie rule: among the candidates within 0.5 points of the best mean, keep the one with the fewest parameters
    best_mean = max(m for m, _, _ in candidates)
    near = [cand for cand in candidates if cand[0] >= best_mean - TIE - 1e-9]
    _, _, best_config = min(near, key=lambda cand: cand[1])

    print()
    print("SELECTED MLP CONFIGURATION:", best_config)

    with open(RESULTS_DIR / "q22_search.json", "w") as f:
        json.dump({"search_log": search_log, "best_config": best_config}, f, indent=1)
    print(f"{len(search_log)} runs saved to", RESULTS_DIR / "q22_search.json")


if __name__ == "__main__":
    main()
