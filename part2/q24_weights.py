"""Q2.4 Inductive biases of MLPs, experiment 1: first-layer weights as images.

* Loads the three baseline MLPs of Q2.3 (saved by run_study). Check: their test accuracies must equal those of
  Table Q2.3 (0.300, 0.297, 0.292).
* Retrains the linear model of Q2.1 (Q2.1 settings, 3 seeds; once, then saved). For seed 0 the restored epoch was 22
  and the test accuracy 26.3%, against epoch 30 and 27.1% in Q2.1: the validation curve of the linear model is flat and
  noisy, so tiny floating-point differences between machines change which epoch is the best. The difference is within
  the seed-to-seed standard deviation of Q2.1 (0.83 points).
* Each first-layer unit has one weight per input value (3 x 64 x 64 = 12,288). Reshaped to (3, 64, 64), each weight
  sits at the position of the pixel (and colour channel) it multiplies, so the weights can be drawn as an image
  (grey = 0, brighter = positive weight on that colour at that pixel, darker = negative).
  (i) Linear model: row k of W (10 x 12288) is the template of class k.
  (ii) MLP: W1 (256 x 12288), one row per hidden unit; we show the 16 units with the largest weights. Only the first
  layer can be drawn as images, because only it is connected to the pixels.
* Learned change W - W_init: training changes the weights only a little (about 26% for the linear model and 22% for the
  MLP of the norm of the random initial weights), so the raw images mostly show the random initialization. Rebuilding
  the exact initial weights from the seed and subtracting them leaves only what the model has learned: smooth colour
  blobs at fixed positions, and no edges or local patterns reused at different positions. These are the report images.
Writes figures/q24_linear_templates.png, q24_mlp_units.png, q24_linear_templates_delta.png, q24_mlp_units_delta.png.
    python q24_weights.py        (about 3 minutes the first time, for the linear runs; then a few seconds)
"""
import matplotlib.pyplot as plt

from config import FIGURES_DIR, SEEDS
from load_data import CLASSES
from common import evaluate, make_linear_model
from training import load_base_mlp, make_base_mlp, test_loader
from inductive_bias import get_linear_runs, load_linear, weights_to_image, initial_weights


def class_templates(W, title, fname):
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
    for k, ax in enumerate(axes.flat):
        ax.imshow(weights_to_image(W[k]))
        ax.set_title(CLASSES[k])
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close(fig)
    print("saved", FIGURES_DIR / fname)


def unit_images(W, units, title, fname):
    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    for u, ax in zip(units, axes.flat):
        ax.imshow(weights_to_image(W[u]))
        ax.set_title(f"unit {u.item()}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close(fig)
    print("saved", FIGURES_DIR / fname)


def main():
    mlp_models = [load_base_mlp(seed) for seed in SEEDS]
    # check: must give the test accuracies of the baseline in Q2.3 (0.300, 0.297, 0.292)
    print("baseline MLPs, test acc:", [round(evaluate(m, test_loader)["acc"], 4) for m in mlp_models])

    linear_runs = get_linear_runs()
    for r in linear_runs:
        print(f"linear seed {r['seed']} | best epoch {r['best_epoch']} | test acc {r['test_acc']:.4f}")
    linear_model = load_linear(0)                 # seed 0, for the class templates

    # raw weights: (i) linear model, one template per class (rows of W); (ii) MLP, 16 first-layer units (seed 0)
    W = linear_model[1].weight.detach().cpu()     # shape (10, 12288)
    class_templates(W, "Linear model: class templates (rows of W)", "q24_linear_templates.png")
    W1 = mlp_models[0][1].weight.detach().cpu()   # shape (256, 12288)
    units = W1.norm(dim=1).topk(16).indices       # the 16 units with the largest weights
    unit_images(W1, units, "MLP 2x256: first-layer weights of 16 hidden units", "q24_mlp_units.png")

    # learned change W - W_init
    W_lin, W0_lin = W, initial_weights(make_linear_model, seed=0)
    W_mlp, W0_mlp = W1, initial_weights(make_base_mlp, seed=0)
    # how much did training change the weights, relative to their random initial values?
    print(f"linear: |W - W0| / |W0| = {(W_lin - W0_lin).norm() / W0_lin.norm():.3f}")
    print(f"MLP:    |W - W0| / |W0| = {(W_mlp - W0_mlp).norm() / W0_mlp.norm():.3f}")

    D_lin = W_lin - W0_lin
    class_templates(D_lin, "Linear model: learned change of the class templates (W - W_init)",
                    "q24_linear_templates_delta.png")
    D_mlp = W_mlp - W0_mlp
    units = D_mlp.norm(dim=1).topk(16).indices    # the 16 first-layer units that changed the most
    unit_images(D_mlp, units, "MLP 2x256: learned change of the first-layer weights (W - W_init)",
                "q24_mlp_units_delta.png")


if __name__ == "__main__":
    main()
