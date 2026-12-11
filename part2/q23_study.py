"""Q2.3 A rigorous empirical study: all runs, summary table and LaTeX rows.

Design:
  * Baseline: the MLP selected in Q2.2 (2x256, ReLU, Adam with lr 1e-5, no dropout, normalized inputs, no augmentation).
  * One factor at a time: every run changes exactly one value with respect to the baseline.
  * Same budget: every run trains for exactly 50 epochs without early stopping (Q2.2 used patience 10); the parameters
    of the epoch with the best validation accuracy are restored at the end.
  * 3 seeds (0, 1, 2) for every value.
Factors: learning rate (1e-6, 3e-6, 1e-5*, 3e-5, 1e-4, 3e-4), dropout (0*, 0.2, 0.5, 0.8), input normalization (on*,
off), data augmentation with horizontal flips (off*, on); * = baseline. The first grids were 3e-6 ... 3e-4 and
dropout 0 ... 0.5; since 3e-6 and 0.5 did not underfit, we added 1e-6 and 0.8.

9 different configurations x 3 seeds = 33 runs (about 25 minutes on a laptop CPU the first time). Every run is saved
to results/q23_runs.json as soon as it finishes and is not repeated, so afterwards this script takes a few seconds.

Summary table (mean ± std over the 3 seeds):
  * train@best: training accuracy at the restored (best-validation) epoch; it varies a lot across seeds;
  * train@50: training accuracy after the full 50-epoch budget (used in the report for under- and overfitting);
  * val acc / test acc: accuracy of the restored model;
  * Δ val / Δ test: difference of the means to the baseline, in points; * = the per-seed results do not overlap
    with those of the baseline (all three above or all three below): only these differences count as meaningful;
  * best epochs: the restored epoch per seed; values close to 50 mean that the model was still learning.
    python q23_study.py
"""
from config import SEEDS
from common import mean_std
from training import STUDY_BASE, STUDY, run_study, runs_of, fmt_ms, compare


def run_all():
    # test run first: one baseline run, seed 0. It must give the same best epoch and validation accuracy as the
    # control run (epoch 14, 0.372), since the first 14 epochs are identical with and without early stopping.
    print(STUDY_BASE)
    r = run_study(STUDY_BASE, seed=0)
    print(f"test run | best epoch {r['best_epoch']} | train acc {r['train_acc_at_best']:.4f} | "
          f"val acc {r['best_val_acc']:.4f} | test acc {r['test_acc']:.4f}")

    for factor, options in STUDY.items():
        print(f"=== {factor}")
        for option in options:
            cfg = {**STUDY_BASE, **option}
            for seed in SEEDS:
                r = run_study(cfg, seed)
                print(f"{str(option):<22} seed {seed} | best epoch {r['best_epoch']:2d} | "
                      f"train {r['train_acc_at_best']:.4f} | val {r['best_val_acc']:.4f} | test {r['test_acc']:.4f}")


def summary_table():
    base_runs = runs_of(STUDY_BASE)
    base_val  = [r["best_val_acc"] for r in base_runs]
    base_test = [r["test_acc"] for r in base_runs]

    table = []
    for factor, options in STUDY.items():
        print(f"\n=== {factor}")
        print(f"{'value':<24} | {'train@best':>13} | {'train@50':>13} | {'val acc':>13} | {'Δ val':>7} | "
              f"{'test acc':>13} | {'Δ test':>7} | best epochs")
        for option in options:
            cfg = {**STUDY_BASE, **option}
            rs = runs_of(cfg)
            train_acc = [r["train_acc_at_best"] for r in rs]   # at the restored (best-validation) epoch
            train_end = [r["train_acc"][-1] for r in rs]       # after the full 50-epoch budget
            val_acc   = [r["best_val_acc"] for r in rs]
            test_acc  = [r["test_acc"] for r in rs]
            epochs    = [r["best_epoch"] for r in rs]
            is_base = cfg == STUDY_BASE
            label = ", ".join(f"{k}={v}" for k, v in option.items()) + ("  (base)" if is_base else "")
            print(f"{label:<24} | {fmt_ms(train_acc):>13} | {fmt_ms(train_end):>13} | {fmt_ms(val_acc):>13} | "
                  f"{compare(val_acc, base_val):>7} | {fmt_ms(test_acc):>13} | {compare(test_acc, base_test):>7} | {epochs}")
            table.append({"factor": factor, "option": option, "is_base": is_base,
                          "train": train_acc, "train_end": train_end, "val": val_acc, "test": test_acc,
                          "epochs": epochs})
    print("\n* = per-seed results do not overlap with the baseline (difference larger than the seed noise)")
    return table


# ---- Table rows for LaTeX: train@50, validation and test accuracy; baseline marked with *, \midrule between factors
def latex_ms(values):
    m, s = mean_std(values)
    return f"${100 * m:.2f} \\pm {100 * s:.2f}$"


def latex_label(option):
    (key, value), = option.items()                       # each option changes exactly one key
    if key == "lr":        return f"lr {value:.0e}"
    if key == "dropout":   return f"dropout {value}"
    if key == "normalize": return "normalization " + ("on" if value else "off")
    if key == "flip":      return "flip " + ("on" if value else "off")


def latex_rows(table):
    print("\n---- LaTeX rows of Table Q2.3 ----")
    previous = None
    for row in table:
        if row["factor"] != previous and previous is not None:
            print("\\midrule")
        previous = row["factor"]
        label = latex_label(row["option"]) + ("$^\\ast$" if row["is_base"] else "")
        print(f"{label} & {latex_ms(row['train_end'])} & {latex_ms(row['val'])} & {latex_ms(row['test'])} \\\\")


def main():
    run_all()
    latex_rows(summary_table())


if __name__ == "__main__":
    main()
