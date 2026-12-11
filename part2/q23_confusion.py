"""Q2.3: per-class accuracy and confusion matrix of the best model.

No variant beats the baseline beyond the seed noise on the validation set, so the baseline is our best model (only the
validation set is used for this choice). Reads the saved test predictions of the 3 baseline runs (q23_runs.json);
nothing is trained.
  * Per-class accuracy: for each class, the fraction of its 100 test images classified correctly, mean ± std over seeds.
  * Confusion matrix: row = true class, column = predicted class, summed over the 3 seeds (each row: 3 x 100 = 300
    test images); saved to figures/q23_confusion.png.
  * Most frequent confusions: the largest entries outside the diagonal.
  * How often each class is predicted (column sums): an unbiased model would predict every class about 300 times out
    of 3000. The model predicts "cat" 554 times and "horse" only 189 times; only about a quarter of the "cat"
    predictions are correct (133 of 554), so a high per-class accuracy can be misleading.
    python q23_confusion.py
"""
import torch
import matplotlib.pyplot as plt

from config import FIGURES_DIR
from load_data import CLASSES
from metrics import confusion_matrix, per_class_accuracy
from common import data
from training import STUDY_BASE, runs_of


def main():
    base_runs = runs_of(STUDY_BASE)
    test_labels = data["test"]["labels"]
    preds = [torch.tensor(r["test_preds"]) for r in base_runs]      # one tensor of 1000 predictions per seed

    # per-class test accuracy, mean ± std over the 3 seeds
    pc = torch.stack([per_class_accuracy(p, test_labels) for p in preds])   # shape (3 seeds, 10 classes)
    print("per-class test accuracy (%):")
    for k, name in enumerate(CLASSES):
        print(f"{name:>11}: {100 * pc[:, k].mean():5.1f} ± {100 * pc[:, k].std():4.1f}")

    # confusion matrix summed over the 3 seeds: each row has 3 x 100 = 300 test images
    cm = sum(confusion_matrix(p, test_labels) for p in preds)

    # the most frequent confusions (largest off-diagonal entries)
    off = cm.clone()
    off.fill_diagonal_(0)                       # ignore correct predictions
    values, positions = off.flatten().topk(8)
    print("\nmost frequent confusions (true -> predicted, out of 300):")
    for v, pos in zip(values, positions):
        true, pred = divmod(pos.item(), len(CLASSES))
        print(f"{CLASSES[true]:>11} -> {CLASSES[pred]:<11}: {v.item()}")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="predicted class", ylabel="true class",
           title="MLP 2x256: test confusion matrix (sum over 3 seeds)")
    for i in range(len(CLASSES)):                    # write the count in every cell
        for j in range(len(CLASSES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q23_confusion.png", dpi=150)
    plt.close(fig)
    print("\nsaved", FIGURES_DIR / "q23_confusion.png")

    # how often each class is predicted
    print("\nhow often each class is predicted (out of 3000 test predictions; 300 = unbiased):")
    for name, n in zip(CLASSES, cm.sum(dim=0).tolist()):     # column sums = number of predictions per class
        print(f"{name:>11}: {n}")


if __name__ == "__main__":
    main()
