"""Q2.5: comparison of the linear model, the MLP and the CNN.

Parameters, training accuracy after 50 epochs, validation and test accuracy (mean ± std over seeds 0-2), and for the
MLP and the CNN the accuracies after retraining on permuted pixels. All three models are trained on the same machine
(the linear runs are the ones of Q2.4). Everything is read from the saved results; only the linear runs are trained
if q24_weights.py has not been run yet.
Reads results/q23_runs.json, q24_linear_runs.json, q24_permutation_mlp.json and q25_cnn_runs.json.
    python q25_compare.py
"""
import json

from config import RESULTS_DIR, SEEDS
from train import count_parameters
from common import make_linear_model
from training import STUDY_BASE, runs_of, fmt_ms, make_base_mlp
from inductive_bias import get_linear_runs
from cnn import make_cnn, run_cnn, BEST_CNN_LR


def main():
    linear_runs = get_linear_runs()
    perm_runs = json.load(open(RESULTS_DIR / "q24_permutation_mlp.json"))["runs"]   # MLP on permuted pixels (Q2.4)
    cnn_runs = [run_cnn(BEST_CNN_LR, s) for s in SEEDS]                             # saved, not retrained
    perm_cnn_runs = [run_cnn(BEST_CNN_LR, s, permuted=True) for s in SEEDS]

    models = {
        "linear":    (count_parameters(make_linear_model()), linear_runs, None),
        "MLP 2x256": (count_parameters(make_base_mlp()), runs_of(STUDY_BASE), perm_runs),
        "CNN":       (count_parameters(make_cnn()), cnn_runs, perm_cnn_runs),
    }
    print(f"{'model':<10} | {'params':>10} | {'train@50':>13} | {'val acc':>13} | {'test acc':>13} | "
          f"{'perm. val':>13} | {'perm. test':>13}")
    for name, (n_params, model_runs, prm) in models.items():
        line = (f"{name:<10} | {n_params:>10,} | {fmt_ms([r['train_acc'][-1] for r in model_runs]):>13} | "
                f"{fmt_ms([r['best_val_acc'] for r in model_runs]):>13} | {fmt_ms([r['test_acc'] for r in model_runs]):>13}")
        if prm is not None:
            line += f" | {fmt_ms([r['best_val_acc'] for r in prm]):>13} | {fmt_ms([r['test_acc'] for r in prm]):>13}"
        print(line)


if __name__ == "__main__":
    main()
