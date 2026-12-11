"""Q2.2, Step 4: the selected MLP - learning curves, test accuracy, comparison with the linear model.

* The selected configuration is trained again with seeds 0, 1, 2. By default this is the configuration REPORTED in Q2.2
  (REPORTED_CONFIG below), which our search selected in the run we report: 2x256 ReLU, Adam lr 1e-5, no dropout, no
  schedule, patience 10. The search is decided by differences of a few tenths of a point between configurations (e.g. 37.2
  vs. 37.8% validation accuracy), smaller than the seed-to-seed noise, so on another machine tiny floating-point
  differences can make it select a different, equally good configuration (on one laptop CPU it selected dropout 0.2 with
  a cosine schedule, 37.83 ± 0.25% validation accuracy vs. 37.50 ± 0.52% for the reported one). To reproduce the
  numbers of the report, Q2.2-Q2.5 therefore use the reported configuration; --from-search uses the configuration in
  results/q22_search.json instead.
* Learning curves (figures/q22_mlp_curves.png): one colour per seed; left, loss; right, accuracy; solid = training set
  (eval mode), dashed = validation set; the star marks the restored (best-validation) epoch.
* Test accuracy and comparison with the linear baseline of Q2.1 (its 3 models are loaded from checkpoints/, saved by
  q21_linear.py): test accuracy of the best-validation checkpoint (mean ± std over seeds 0, 1, 2), validation accuracy,
  training accuracy at the restored epoch, number of parameters, and the per-class test accuracy of both models.
* Saves the 3 MLPs to checkpoints/mlp_best_seed<s>.pt and the selected configuration with its results to
  results/q22_final.json, which Q2.3-Q2.5 read.
About 3 minutes on a laptop CPU.
    python q22_final.py
    python q22_final.py --from-search
"""
import argparse
import json

import torch
import matplotlib.pyplot as plt

from config import RESULTS_DIR, FIGURES_DIR, CKPT_DIR, SEEDS, device
from load_data import CLASSES
from metrics import per_class_accuracy
from train import count_parameters
from common import data, make_linear_model, evaluate, mean_std, train_config, train_eval_loader


# the configuration selected by the search in the run we report (Q2.2)
REPORTED_CONFIG = {"activation": "relu", "depth": 2, "dropout": 0.0, "epochs": 50, "lr": 1e-05, "optimizer": "adam",
                   "patience": 10, "schedule": "none", "width": 256}


def plot_curves(mlp_runs, best_config):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for r, color in zip(mlp_runs, ["tab:blue", "tab:orange", "tab:green"]):
        epochs = range(1, r["epochs_run"] + 1)
        ax_loss.plot(epochs, r["train_eval_loss"], color=color, label=f"train, seed {r['seed']}")
        ax_loss.plot(epochs, r["val_loss"], color=color, linestyle="--", label=f"validation, seed {r['seed']}")
        ax_acc.plot(epochs, r["train_acc"], color=color, label=f"train, seed {r['seed']}")
        ax_acc.plot(epochs, r["val_acc"], color=color, linestyle="--", label=f"validation, seed {r['seed']}")
        b = r["best_epoch"]
        ax_acc.plot(b, r["val_acc"][b - 1], marker="*", markersize=14, color=color, markeredgecolor="black")

    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss (eval mode)")
    ax_acc.set(xlabel="epoch", ylabel="accuracy", title="Accuracy (★ = best validation epoch)")
    ax_loss.legend(fontsize=7, ncol=2)
    ax_acc.legend(fontsize=7, ncol=2)
    ax_loss.grid(alpha=0.3)
    ax_acc.grid(alpha=0.3)
    c = best_config
    fig.suptitle(f"MLP {c['depth']}x{c['width']} {c['activation']}, dropout {c['dropout']}, {c['optimizer']} lr={c['lr']}, "
                 f"schedule {c['schedule']}, patience {c['patience']}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q22_mlp_curves.png", dpi=150)
    plt.close(fig)
    print("saved", FIGURES_DIR / "q22_mlp_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-search", action="store_true",
                        help="use the configuration selected by q22_search.py on this machine")
    if parser.parse_args().from_search:
        best_config = json.load(open(RESULTS_DIR / "q22_search.json"))["best_config"]
    else:
        best_config = dict(REPORTED_CONFIG)
        search_file = RESULTS_DIR / "q22_search.json"
        if search_file.exists():
            searched = json.load(open(search_file))["best_config"]
            if searched != best_config:
                print("note: the search on this machine selected", searched,
                      "\n      we use the configuration reported in Q2.2 (use --from-search for the other one)")

    # ---- 4a: train the selected configuration with seeds 0, 1, 2 ----
    print("selected configuration:", best_config)
    mlp_runs = []
    for seed in SEEDS:
        r = train_config(best_config, seed)
        mlp_runs.append(r)
        print(f"seed {seed}: best epoch {r['best_epoch']:2d}/{r['epochs_run']} | train acc {r['train_acc_at_best']:.4f} | "
              f"val acc {r['best_val_acc']:.4f}")

    # ---- 4b: learning curves ----
    plot_curves(mlp_runs, best_config)

    # ---- 4c: test accuracy and comparison with the linear baseline of Q2.1 ----
    q21 = json.load(open(RESULTS_DIR / "q21_linear.json"))
    best_lr = q21["best_lr"]
    lin_runs = [r for r in q21["runs"] if r["lr"] == best_lr]
    lin_models = []
    for r in lin_runs:
        m = make_linear_model()
        m.load_state_dict(torch.load(CKPT_DIR / f"linear_lr{best_lr}_seed{r['seed']}.pt", map_location="cpu"))
        lin_models.append(m.to(device))

    mlp_test = mean_std([r["test_acc"] for r in mlp_runs])
    mlp_val = mean_std([r["best_val_acc"] for r in mlp_runs])
    mlp_train = mean_std([r["train_acc_at_best"] for r in mlp_runs])

    lin_test = mean_std([r["test_acc"] for r in lin_runs])
    lin_val = mean_std([r["best_val_acc"] for r in lin_runs])
    lin_train = mean_std([evaluate(m, train_eval_loader)["acc"] for m in lin_models])

    fmt = lambda ms: f"{100 * ms[0]:5.2f} ± {100 * ms[1]:4.2f}"
    print(f"\n{'model':<8} | {'parameters':>10} | {'train acc (%)':>14} | {'val acc (%)':>13} | {'TEST acc (%)':>13}")
    print(f"{'linear':<8} | {count_parameters(lin_models[0]):>10,} | {fmt(lin_train):>14} | {fmt(lin_val):>13} | {fmt(lin_test):>13}")
    print(f"{'MLP':<8} | {mlp_runs[0]['n_params']:>10,} | {fmt(mlp_train):>14} | {fmt(mlp_val):>13} | {fmt(mlp_test):>13}")
    print("MLP test accuracy per seed:", [round(r["test_acc"], 4) for r in mlp_runs])

    gap = mlp_test[0] - lin_test[0]
    print(f"\nMLP - linear (test): {100 * gap:+.2f} points; std across seeds: linear {100 * lin_test[1]:.2f}, MLP {100 * mlp_test[1]:.2f}")

    # per-class test accuracy, mean over seeds
    labels = data["test"]["labels"]
    pc_lin = torch.stack([per_class_accuracy(torch.tensor(r["test_preds"]), labels) for r in lin_runs]).mean(0)
    pc_mlp = torch.stack([per_class_accuracy(r["test_preds"], labels) for r in mlp_runs]).mean(0)
    print(f"\n{'class':>11} | linear | MLP   | change")
    for k, name in enumerate(CLASSES):
        print(f"{name:>11} | {100 * pc_lin[k]:5.1f}  | {100 * pc_mlp[k]:5.1f} | {100 * (pc_mlp[k] - pc_lin[k]):+5.1f}")

    # ---- 4d: save the MLP models and the results ----
    for r in mlp_runs:
        torch.save(r["model"].state_dict(), CKPT_DIR / f"mlp_best_seed{r['seed']}.pt")

    with open(RESULTS_DIR / "q22_final.json", "w") as f:
        json.dump({"config": best_config, "seeds": SEEDS, "n_params": mlp_runs[0]["n_params"],
                   "test_acc": [r["test_acc"] for r in mlp_runs],
                   "val_acc": [r["best_val_acc"] for r in mlp_runs],
                   "train_acc_at_best": [r["train_acc_at_best"] for r in mlp_runs],
                   "best_epoch": [r["best_epoch"] for r in mlp_runs],
                   "linear_test_acc": [r["test_acc"] for r in lin_runs]}, f, indent=1)
    print("saved", RESULTS_DIR / "q22_final.json")


if __name__ == "__main__":
    main()
