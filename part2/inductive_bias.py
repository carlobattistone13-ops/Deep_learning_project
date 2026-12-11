"""Shared code of Q2.4 and Q2.5: linear baseline, weight images, shifts and pixel permutation.

The functions work for any model that takes images of shape (3, 64, 64), so Q2.5 reuses them for the CNN.

* get_linear_runs(): the linear model of Q2.1 retrained with the Q2.1 settings (make_linear_model, plain SGD, lr 3e-4,
  50 epochs) for the three seeds. Its weights were not saved in Q2.1. Seed 0 is used for the class templates, and
  all three seeds are reused in the comparison of Q2.5, so that the three models are trained on the same machine.
  (In the notebook these runs were repeated in every session; here they are trained once and saved to
  results/q24_linear_runs.json and checkpoints/q24_linear_seed<s>.pt.)
* weights_to_image: the 12,288 input weights of one unit -> a (64, 64, 3) image. Grey = weight 0; brighter in a
  colour channel = positive weight on that colour at that pixel; darker = negative weight.
* initial_weights: the first-layer weights BEFORE training. set_seed(seed) followed by the same make_model() gives
  the same random weights as at the start of training, so W - W_init leaves only what the model has learned.
* Shifts: torch.roll shifts CIRCULARLY (pixels that leave the image on one side come back on the other), which is
  exactly the cyclic shift operator S of Q1.1. dims=3 shifts to the right (horizontal), dims=2 down (vertical).
  shift_curve returns the mean and std over the models of the three seeds, for every shift in SHIFTS.
* Permutation: torch.randperm(4096) draws ONE fixed permutation of the 64 x 64 pixel positions with its own random
  generator (seed 123), so it is always the same and does not disturb the training seeds. permute_pixels reorders the
  pixel positions of every image in the same way (the three colour channels of a pixel move together);
  make_permuted_loaders builds loaders whose training, validation AND test images are all permuted in the same way.
"""
import json

import torch

from config import device, RESULTS_DIR, CKPT_DIR, SEEDS
from train import set_seed
from common import mean, std, make_linear_model
from training import train_on, loaders, make_loaders

# ---------------------------------------------------------------------------------------------------------------
# Linear baseline (Q2.1), retrained
# ---------------------------------------------------------------------------------------------------------------
LINEAR_FILE = RESULTS_DIR / "q24_linear_runs.json"
LINEAR_KEYS = ["seed", "best_epoch", "best_val_acc", "train_acc_at_best", "test_acc", "train_acc", "val_acc"]


def get_linear_runs(verbose=True):
    """Numbers of the 3 linear runs; trained once (about 1 minute per seed on a CPU), then read from LINEAR_FILE."""
    if LINEAR_FILE.exists() and all((CKPT_DIR / f"q24_linear_seed{s}.pt").exists() for s in SEEDS):
        return json.load(open(LINEAR_FILE))
    # linear model = MLP with no hidden layer, trained with the Q2.1 settings
    linear_runs = [train_on(make_model=make_linear_model,
                            make_optimizer=lambda m: torch.optim.SGD(m.parameters(), lr=3e-4),
                            seed=s, epochs=50, loaders=loaders) for s in SEEDS]
    for r in linear_runs:
        torch.save(r["model"].state_dict(), CKPT_DIR / f"q24_linear_seed{r['seed']}.pt")
        if verbose:
            print(f"seed {r['seed']} | best epoch {r['best_epoch']} | test acc {r['test_acc']:.4f}")
    numbers = [{k: r[k] for k in LINEAR_KEYS} for r in linear_runs]
    with open(LINEAR_FILE, "w") as f:
        json.dump(numbers, f, indent=1)
    return numbers


def load_linear(seed):
    """A retrained linear model (see get_linear_runs), ready for evaluation."""
    model = make_linear_model()
    model.load_state_dict(torch.load(CKPT_DIR / f"q24_linear_seed{seed}.pt", map_location="cpu"))
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------------------------------------------
# First-layer weights as images
# ---------------------------------------------------------------------------------------------------------------
def weights_to_image(w):
    """The 12,288 input weights of one unit -> a (64, 64, 3) image for imshow.
    Grey = weight 0; brighter in a channel = positive weight, darker = negative."""
    img = w.detach().cpu().view(3, 64, 64)            # same layout as the input image
    img = img / (2 * img.abs().max()) + 0.5           # symmetric scaling: 0 -> 0.5 (grey)
    return img.permute(1, 2, 0)                       # (3, 64, 64) -> (64, 64, 3) for matplotlib


def initial_weights(make_model, seed):
    """First-layer weights BEFORE training: same seed and same model -> same random initialization."""
    set_seed(seed)
    return make_model()[1].weight.detach().clone()


# ---------------------------------------------------------------------------------------------------------------
# Shifted test images
# ---------------------------------------------------------------------------------------------------------------
SHIFTS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


@torch.no_grad()
def shifted_accuracy(model, loader, shift, dims=3):
    """Test accuracy when every image is shifted circularly by `shift` pixels:
    dims=3 -> to the right (horizontal), dims=2 -> down (vertical)."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images = torch.roll(images, shifts=shift, dims=dims)
        preds = model(images.to(device)).argmax(dim=1).cpu()
        correct += (preds == labels).sum().item()
        total += len(labels)
    return correct / total


def shift_curve(models, loader, dims=3):
    """Mean and std over the models (one per seed) of the shifted test accuracy, for every shift in SHIFTS."""
    accs = torch.tensor([[shifted_accuracy(m, loader, s, dims) for s in SHIFTS] for m in models])   # (seeds, shifts)
    return accs.mean(dim=0), accs.std(dim=0)


# ---------------------------------------------------------------------------------------------------------------
# Pixel permutation
# ---------------------------------------------------------------------------------------------------------------
PERM_SEED = 123
g = torch.Generator().manual_seed(PERM_SEED)            # separate generator: does not disturb the training seeds
perm = torch.randperm(64 * 64, generator=g)             # ONE fixed permutation of the 4096 pixel positions


def permute_pixels(images):
    """Apply the same permutation of the 64x64 pixel positions to every image; the 3 channels of a pixel move together."""
    return images.flatten(2)[:, :, perm].view_as(images)    # (N, 3, 64, 64) -> (N, 3, 4096) -> reorder -> back


def make_permuted_loaders():
    """Normal loaders whose train, validation AND test images are all permuted in the same way."""
    perm_loaders = make_loaders()
    for loader in perm_loaders:
        loader.dataset.images = permute_pixels(loader.dataset.images)
    return perm_loaders


def to_displayable(img):
    """Undo the normalization of one image (3, 64, 64) for imshow."""
    return (img * std.view(3, 1, 1) + mean.view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0)
