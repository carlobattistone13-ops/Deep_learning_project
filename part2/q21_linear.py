"""Q2.1, Steps 2-3: the linear classifier (multinomial logistic regression).

* Model: a linear classifier is an MLP with no hidden layer. Flatten turns each image (3x64x64) into a vector of
  12,288 numbers and Linear(12288, 10) computes one score per class: 12,288 x 10 + 10 = 122,890 parameters.
* One training run (train_linear): plain mini-batch SGD (no momentum, no weight decay), batch size 64, a fixed budget
  of 50 epochs. set_seed(seed) comes before building the model, so it fixes the initial weights and the shuffling
  order. The skeleton's train() evaluates the validation accuracy after every epoch and restores the parameters of
  the best epoch; we also record the validation loss.
* Learning rate: every learning rate in {1e-4, 3e-4, 1e-3, 1e-2, 1e-1} with seeds 0, 1, 2 (15 runs); the one with the
  highest mean best-validation accuracy is chosen (the test set is never used for this choice).
* Learning curves of the chosen learning rate (figures/q21_linear_curves.png): left, training loss (the mean over the
  mini-batches of each epoch) and validation loss; right, validation accuracy, with a star at the restored epoch.
* Test accuracy of the best-validation checkpoint (mean ± std over the 3 seeds) and the accuracy on each class.
* Saves results/q21_linear.json (all runs, chosen learning rate, test predictions) and the 3 models of the chosen
  learning rate to checkpoints/linear_lr<lr>_seed<s>.pt (used by q22_final.py for the comparison).
About 15 minutes on a laptop CPU.
    python q21_linear.py
    python q21_linear.py --check     (only one run, lr 0.01, seed 0, printing every epoch)
"""
import argparse
import json

import torch
import matplotlib.pyplot as plt

from config import device, RESULTS_DIR, FIGURES_DIR, CKPT_DIR, SEEDS
from load_data import CLASSES
from metrics import per_class_accuracy
from train import train, set_seed, count_parameters
from common import (data, EPOCHS, make_linear_model, loss_fn, evaluate, mean_std,
                    train_loader, val_loader, test_loader)

LEARNING_RATES = [1e-4, 3e-4, 1e-3, 1e-2, 1e-1]
RESULTS_FILE = RESULTS_DIR / "q21_linear.json"


def train_linear(lr, seed, verbose=False):
    set_seed(seed)                            # same seed -> same initial weights and same shuffling
    model = make_linear_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    val_losses = []                           # train() does not record the validation loss, so we do
    def val_score_fn(model):
        result = evaluate(model, val_loader)
        val_losses.append(result["loss"])
        return result["acc"]                  # train() keeps the epoch with the highest value

    history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                    epochs=EPOCHS, device=device, verbose=verbose)

    # here the model holds the parameters of the best validation epoch
    test = evaluate(model, test_loader)
    return {"lr": lr, "seed": seed, "model": model,
            "train_loss": history["train_loss"],    # one value per epoch
            "val_loss": val_losses,                 # one value per epoch
            "val_acc": history["val_score"],        # one value per epoch
            "best_epoch": history["best_epoch"],
            "best_val_acc": max(history["val_score"]),
            "test_acc": test["acc"],
            "test_preds": test["preds"]}


def plot_curves(best_runs, best_lr):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for r, color in zip(best_runs, ["tab:blue", "tab:orange", "tab:green"]):
        epochs = range(1, len(r["train_loss"]) + 1)
        ax_loss.plot(epochs, r["train_loss"], color=color, label=f"train, seed {r['seed']}")
        ax_loss.plot(epochs, r["val_loss"], color=color, linestyle="--", label=f"validation, seed {r['seed']}")
        ax_acc.plot(epochs, r["val_acc"], color=color, label=f"seed {r['seed']}")
        b = r["best_epoch"]
        ax_acc.plot(b, r["val_acc"][b - 1], marker="*", markersize=14, color=color, markeredgecolor="black")

    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    ax_acc.set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy (★ = best epoch)")
    ax_loss.legend(fontsize=8)
    ax_acc.legend(fontsize=8)
    ax_loss.grid(alpha=0.3)
    ax_acc.grid(alpha=0.3)
    fig.suptitle(f"Linear classifier, SGD, lr = {best_lr}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q21_linear_curves.png", dpi=150)
    plt.close(fig)
    print("saved", FIGURES_DIR / "q21_linear_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    print("device:", device, "| parameters:", count_parameters(make_linear_model()))
    if parser.parse_args().check:
        run = train_linear(lr=0.01, seed=0, verbose=True)
        print("best epoch:", run["best_epoch"], "| best val acc:", round(run["best_val_acc"], 4))
        return

    # ---- 3a: 5 learning rates x 3 seeds ----
    runs = {}
    for lr in LEARNING_RATES:
        runs[lr] = []
        for seed in SEEDS:
            r = train_linear(lr, seed)
            runs[lr].append(r)
            print(f"lr {lr:<6} seed {seed}: best epoch {r['best_epoch']:2d} | best val acc {r['best_val_acc']:.4f}")

    # ---- 3b: choose the learning rate on the validation set ----
    print("\n  lr    | best val acc (%) | best epoch")
    for lr in LEARNING_RATES:
        acc_m, acc_s = mean_std([r["best_val_acc"] for r in runs[lr]])
        ep_m, ep_s = mean_std([r["best_epoch"] for r in runs[lr]])
        print(f" {lr:<6} | {100 * acc_m:6.2f} ± {100 * acc_s:4.2f}   | {ep_m:4.1f} ± {ep_s:4.1f}")

    best_lr = max(LEARNING_RATES, key=lambda lr: mean_std([r["best_val_acc"] for r in runs[lr]])[0])
    print("chosen learning rate:", best_lr)

    # ---- 3c: learning curves ----
    plot_curves(runs[best_lr], best_lr)

    # ---- 3d: test accuracy (the final Q2.1 number) ----
    acc_m, acc_s = mean_std([r["test_acc"] for r in runs[best_lr]])
    print(f"\nlinear classifier, lr = {best_lr}: TEST accuracy = {100 * acc_m:.2f} ± {100 * acc_s:.2f} %")
    print("per seed:", [round(r["test_acc"], 4) for r in runs[best_lr]])

    per_class = torch.stack([per_class_accuracy(r["test_preds"], data["test"]["labels"])
                             for r in runs[best_lr]])           # shape (3 seeds, 10 classes)
    print()
    for k, name in enumerate(CLASSES):
        print(f"{name:>11}: {100 * per_class[:, k].mean():5.1f} %")

    # ---- 3e: save the models of the chosen learning rate and the numbers ----
    for r in runs[best_lr]:
        torch.save(r["model"].state_dict(), CKPT_DIR / f"linear_lr{best_lr}_seed{r['seed']}.pt")
    with open(RESULTS_FILE, "w") as f:
        json.dump({"best_lr": best_lr, "seeds": SEEDS,
                   "runs": [{k: (v.tolist() if k == "test_preds" else v) for k, v in r.items() if k != "model"}
                            for lr in LEARNING_RATES for r in runs[lr]]}, f, indent=1)
    print("saved", RESULTS_FILE, "and the models in", CKPT_DIR)


if __name__ == "__main__":
    main()
