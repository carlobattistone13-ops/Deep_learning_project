"""Shared code of Q2.1 and Q2.2 (also reused by Q2.3-Q2.5), copied unchanged from the Part 2 notebook.

  * data, mean, std (training-set statistics), BATCH_SIZE = 64, EPOCHS = 50,
    train_loader, val_loader, test_loader (normalized with the training statistics)   (Q2.1)
  * make_linear_model: Flatten + Linear(12288, 10)                                     (Q2.1)
  * loss_fn (cross-entropy) and evaluate (accuracy, loss, predictions)                  (Q2.1)
  * mean_std: mean and sample standard deviation of a list of numbers                  (Q2.1)
  * make_mlp(depth, width, activation, dropout), ACTIVATIONS                            (Q2.2)
  * train_model: one training run with any model, optimizer, scheduler, number of epochs and
    early-stopping patience; it also records the validation loss and the training accuracy and loss
    (measured on the training images in eval mode, not shuffled) after every epoch           (Q2.2)
  * make_optimizer_from(cfg, model), make_scheduler_from(cfg, optimizer), train_config(cfg, seed) (Q2.2)
Nothing is trained when this module is imported.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import device
from torch.utils.data import DataLoader

from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from metrics import accuracy
from train import train, set_seed, count_parameters

# ---- data (Q2.1) ----
data = load_coco_dominant10()                          # first run downloads ~80 MB into data/
mean, std = channel_stats(data["train"]["images"])     # training set only
BATCH_SIZE = 64
EPOCHS = 50
train_loader, val_loader, test_loader = image_loaders(data, batch_size=BATCH_SIZE, mean=mean, std=std)


# ---- linear model (Q2.1) ----
def make_linear_model():
    return nn.Sequential(
        nn.Flatten(),                         # (B, 3, 64, 64) -> (B, 12288)
        nn.Linear(3 * 64 * 64, len(CLASSES)), # (B, 12288)     -> (B, 10)
    )


# ---- loss and evaluation (Q2.1) ----
def loss_fn(model, batch):
    images, labels = batch
    return F.cross_entropy(model(images), labels)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        all_logits.append(model(images.to(device)).cpu())
        all_labels.append(labels)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    preds = logits.argmax(dim=1)              # predicted class = highest score
    return {"acc": accuracy(preds, labels),
            "loss": F.cross_entropy(logits, labels).item(),
            "preds": preds}


def mean_std(values):
    t = torch.tensor(values, dtype=torch.float64)
    return t.mean().item(), t.std().item()


# ---- MLP and optimizers (Q2.2) ----
def make_mlp(depth, width, activation=nn.ReLU, dropout=0.0):
    layers = [nn.Flatten()]                       # (B, 3, 64, 64) -> (B, 12288)
    in_size = 3 * 64 * 64
    for _ in range(depth):                        # one hidden layer per iteration
        layers.append(nn.Linear(in_size, width))
        layers.append(activation())
        layers.append(nn.Dropout(dropout))
        in_size = width                           # the next layer receives `width` numbers
    layers.append(nn.Linear(in_size, len(CLASSES)))   # output layer: 10 scores
    return nn.Sequential(*layers)                 # * passes the list items as separate arguments


ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


def make_optimizer_from(cfg, model):
    p, lr = model.parameters(), cfg["lr"]
    if cfg["optimizer"] == "adam":         return torch.optim.Adam(p, lr=lr)
    if cfg["optimizer"] == "adamw":        return torch.optim.AdamW(p, lr=lr, weight_decay=0.01)
    if cfg["optimizer"] == "rmsprop":      return torch.optim.RMSprop(p, lr=lr)
    if cfg["optimizer"] == "sgd":          return torch.optim.SGD(p, lr=lr)
    if cfg["optimizer"] == "sgd_momentum": return torch.optim.SGD(p, lr=lr, momentum=0.9)
    raise ValueError(cfg["optimizer"])


def make_scheduler_from(cfg, optimizer):
    if cfg["schedule"] == "none":   return None
    if cfg["schedule"] == "cosine": return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    if cfg["schedule"] == "step":   return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    raise ValueError(cfg["schedule"])


# ---- general training function (Q2.2) ----
# the training images, not shuffled: only used to *measure* training accuracy/loss
train_eval_loader = DataLoader(train_loader.dataset, batch_size=256, shuffle=False)


def train_model(make_model, make_optimizer, seed, epochs, patience=None, make_scheduler=None, verbose=False):
    set_seed(seed)                            # fixes the initial weights, the shuffling order and dropout
    model = make_model()
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer) if make_scheduler is not None else None

    log = {"val_loss": [], "train_acc": [], "train_eval_loss": []}
    def val_score_fn(model):                  # called by train() after every epoch, in eval mode
        val = evaluate(model, val_loader)
        tr = evaluate(model, train_eval_loader)
        log["val_loss"].append(val["loss"])
        log["train_acc"].append(tr["acc"])
        log["train_eval_loss"].append(tr["loss"])
        return val["acc"]                     # train() keeps the epoch with the highest value

    history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                    epochs=epochs, scheduler=scheduler, patience=patience, device=device, verbose=verbose)

    # here the model holds the parameters of the best validation epoch
    best = history["best_epoch"]
    test = evaluate(model, test_loader)
    return {"seed": seed, "model": model, "n_params": count_parameters(model),
            "train_loss": history["train_loss"],         # per epoch, averaged during training
            "train_eval_loss": log["train_eval_loss"],   # per epoch, eval mode
            "train_acc": log["train_acc"],               # per epoch, eval mode
            "val_loss": log["val_loss"],                 # per epoch
            "val_acc": history["val_score"],             # per epoch
            "epochs_run": len(history["train_loss"]),
            "best_epoch": best,
            "best_val_acc": history["val_score"][best - 1],
            "train_acc_at_best": log["train_acc"][best - 1],
            "test_acc": test["acc"],
            "test_preds": test["preds"]}


def train_config(cfg, seed):
    """Train the MLP described by the configuration cfg (with its schedule and patience) with one seed."""
    return train_model(
        make_model=lambda: make_mlp(cfg["depth"], cfg["width"], ACTIVATIONS[cfg["activation"]], cfg["dropout"]),
        make_optimizer=lambda model: make_optimizer_from(cfg, model),
        make_scheduler=lambda optimizer: make_scheduler_from(cfg, optimizer),
        seed=seed, epochs=cfg["epochs"], patience=cfg["patience"])
