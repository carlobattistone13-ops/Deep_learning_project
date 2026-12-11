"""Shared code of Q2.3-Q2.5: loaders, the training function, the selected MLP and the Q2.3 study runs.

* make_loaders(flip, normalize): (train, validation, test) loaders with the training-set statistics mean and std.
  flip=True flips each TRAINING image horizontally with probability 1/2 every time it is read (data augmentation,
  implemented in the skeleton's image_loaders); validation and test images are never flipped. normalize=False only
  scales the pixels to [0, 1].
* train_on: the function train_model of Q2.2 with two changes:
    1. the loaders are an argument (normal loaders, loaders with flips in Q2.3, permuted pixels in Q2.4 and Q2.5);
    2. the training accuracy is measured on a separate copy of the training images (TensorDataset): normalized,
       never flipped and not shuffled. With the flipping dataset the training accuracy would change from one
       measurement to the next, and every random flip draws a number from PyTorch's random number generator, so runs
       with the same seed would no longer be comparable. The training accuracy is only a diagnostic; the flips still
       act on every training update.
  The learning-rate scheduler of Q2.2 is removed: the selected configuration does not use one ("schedule": "none").
  set_seed(seed) is called before the model is built, so the seed fixes the initial weights, the shuffling order,
  the dropout masks and the flips.
* BEST_CONFIG: the configuration selected in Q2.2, read from results/q22_final.json (not typed by hand);
  train_config_on(cfg, seed, loaders) trains the MLP of a configuration.
* STUDY_BASE: the Q2.3 baseline = the selected MLP with a FIXED budget of 50 epochs (no early stopping).
* run_study(cfg, seed): trains one configuration with one seed and saves the numbers to results/q23_runs.json after
  every run; runs that are already saved are not repeated. The three baseline models are saved in checkpoints/
  (Q2.4 uses them).
* fmt_ms, compare: "mean ± std" in % and the difference to the baseline with the no-overlap rule (*).
"""
import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from config import device, RESULTS_DIR, CKPT_DIR, SEEDS
from train import train, set_seed, count_parameters
from data import image_loaders
from common import (data, mean, std, BATCH_SIZE, loss_fn, evaluate, mean_std, make_mlp, ACTIVATIONS,
                    make_optimizer_from)


# ---------------------------------------------------------------------------------------------------------------
# Data loaders with and without flips and normalization
# ---------------------------------------------------------------------------------------------------------------
def make_loaders(flip=False, normalize=True):
    """(train, val, test) loaders; flip=True adds random horizontal flips to the TRAINING set only.
    normalize=False: pixels only scaled to [0, 1], no per-channel standardization."""
    if normalize:
        return image_loaders(data, batch_size=BATCH_SIZE, mean=mean, std=std, flip=flip)
    return image_loaders(data, batch_size=BATCH_SIZE, flip=flip)


loaders = make_loaders()
test_loader = loaders[2]


# ---------------------------------------------------------------------------------------------------------------
# Training function train_on
# ---------------------------------------------------------------------------------------------------------------
def train_on(make_model, make_optimizer, seed, epochs, loaders, patience=None, verbose=False):
    train_loader, val_loader, test_loader = loaders          # changed: the loaders are an argument

    # changed: training images only for MEASURING the training accuracy:
    # already normalized, never flipped, not shuffled
    train_eval_loader = DataLoader(TensorDataset(train_loader.dataset.images, train_loader.dataset.labels),
                                   batch_size=256, shuffle=False)

    set_seed(seed)                     # fixes initial weights, shuffling order, dropout and flips
    model = make_model()
    optimizer = make_optimizer(model)

    log = {"val_loss": [], "train_acc": [], "train_eval_loss": []}
    def val_score_fn(model):           # called by train() after every epoch, in eval mode
        val = evaluate(model, val_loader)
        tr = evaluate(model, train_eval_loader)
        log["val_loss"].append(val["loss"])
        log["train_acc"].append(tr["acc"])
        log["train_eval_loss"].append(tr["loss"])
        return val["acc"]              # train() keeps the epoch with the highest value

    history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                    epochs=epochs, patience=patience, device=device, verbose=verbose)

    best = history["best_epoch"]       # the model now holds the parameters of this epoch
    test = evaluate(model, test_loader)
    return {"seed": seed, "model": model, "n_params": count_parameters(model),
            "train_loss": history["train_loss"],         # per epoch, averaged during training
            "train_eval_loss": log["train_eval_loss"],   # per epoch, eval mode
            "train_acc": log["train_acc"],               # per epoch, eval mode
            "val_loss": log["val_loss"],
            "val_acc": history["val_score"],
            "epochs_run": len(history["train_loss"]),
            "best_epoch": best,
            "best_val_acc": history["val_score"][best - 1],
            "train_acc_at_best": log["train_acc"][best - 1],
            "test_acc": test["acc"],
            "test_preds": test["preds"]}


# ---------------------------------------------------------------------------------------------------------------
# The selected MLP of Q2.2
# ---------------------------------------------------------------------------------------------------------------
BEST_CONFIG = json.load(open(RESULTS_DIR / "q22_final.json"))["config"]   # selected in Q2.2


def train_config_on(cfg, seed, loaders):
    """Train the MLP described by the configuration cfg with one seed."""
    return train_on(
        make_model=lambda: make_mlp(cfg["depth"], cfg["width"], ACTIVATIONS[cfg["activation"]], cfg["dropout"]),
        make_optimizer=lambda model: make_optimizer_from(cfg, model),
        seed=seed, epochs=cfg["epochs"], patience=cfg["patience"], loaders=loaders)


# ---------------------------------------------------------------------------------------------------------------
# Q2.3: baseline, factors and saved runs
# ---------------------------------------------------------------------------------------------------------------
# Q2.3 baseline: the selected MLP of Q2.2, but with a FIXED budget of 50 epochs (no early stopping)
STUDY_BASE = {**BEST_CONFIG, "patience": None, "flip": False, "normalize": True}

# Q2.3: one factor at a time around STUDY_BASE (each option changes exactly one value)
STUDY = {
    "learning rate": [{"lr": v} for v in [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]],
    "dropout":       [{"dropout": p} for p in [0.0, 0.2, 0.5, 0.8]],
    "normalization": [{"normalize": True}, {"normalize": False}],
    "augmentation":  [{"flip": False}, {"flip": True}],
}

RESULTS_FILE = RESULTS_DIR / "q23_runs.json"
study = json.load(open(RESULTS_FILE)) if RESULTS_FILE.exists() else {}   # resume if it exists


def run_study(cfg, seed):
    """Train cfg with one seed, save the numbers to RESULTS_FILE, skip runs that are already saved."""
    key = json.dumps(cfg, sort_keys=True) + f" | seed {seed}"
    if key not in study:
        loaders = make_loaders(flip=cfg["flip"], normalize=cfg["normalize"])
        r = train_config_on(cfg, seed, loaders)
        study[key] = {"config": cfg, "seed": seed,
                      **{k: r[k] for k in ["best_epoch", "best_val_acc", "train_acc_at_best", "test_acc",
                                           "train_acc", "val_acc", "train_eval_loss", "val_loss"]},
                      "test_preds": r["test_preds"].tolist()}
        with open(RESULTS_FILE, "w") as f:                  # save after EVERY run
            json.dump(study, f, indent=1)
        if cfg == STUDY_BASE:                               # keep the baseline models for Q2.4
            torch.save(r["model"].state_dict(), CKPT_DIR / f"q23_base_seed{seed}.pt")
    return study[key]


def runs_of(cfg):
    """The 3 saved runs of a configuration (nothing is retrained)."""
    return [run_study(cfg, seed) for seed in SEEDS]


def fmt_ms(values):
    m, s = mean_std(values)
    return f"{100 * m:5.2f} ± {100 * s:4.2f}"


def compare(values, base):
    """Difference of the means (in points) and whether the per-seed results do not overlap."""
    diff = 100 * (mean_std(values)[0] - mean_std(base)[0])
    no_overlap = max(values) < min(base) or min(values) > max(base)
    return f"{diff:+5.2f}{'*' if no_overlap else ' '}"


def make_base_mlp():
    """The baseline MLP of Q2.3, untrained."""
    return make_mlp(STUDY_BASE["depth"], STUDY_BASE["width"], ACTIVATIONS[STUDY_BASE["activation"]],
                    STUDY_BASE["dropout"])


def load_base_mlp(seed):
    """The baseline MLP of Q2.3 (saved by run_study), ready for evaluation."""
    model = make_base_mlp()
    model.load_state_dict(torch.load(CKPT_DIR / f"q23_base_seed{seed}.pt", map_location="cpu"))
    model.to(device).eval()
    return model
