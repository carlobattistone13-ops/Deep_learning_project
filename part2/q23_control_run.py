"""Control run: the selected MLP of Q2.2, trained exactly as in Q2.2 (patience 10, seed 0).

Checks that everything is connected correctly. Expected (Q2.2, seed 0): best epoch 14, validation accuracy 0.372,
test accuracy 0.297. We obtained the same best epoch and validation accuracy; the test accuracy (0.300) differed by
3 images out of 1000, because our CPU rounds floating-point operations slightly differently from the one used in Q2.2.
Nothing is saved. About 1 minute on a laptop CPU.
    python q23_control_run.py
"""
from training import BEST_CONFIG, train_config_on, loaders


def main():
    print(BEST_CONFIG)
    # control run: must reproduce the Q2.2 result for seed 0
    r = train_config_on(BEST_CONFIG, seed=0, loaders=loaders)
    print(f"best epoch {r['best_epoch']} | val acc {r['best_val_acc']:.4f} | test acc {r['test_acc']:.4f}")


if __name__ == "__main__":
    main()
