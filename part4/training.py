"""Section 6 of the notebook: training (plain model, used by the search of Section 6.1).

We use the skeleton's train() loop and only write loss_fn (token-level cross-entropy with teacher forcing, ignoring
<pad>) and val_score_fn (minus the validation loss, so train() does early stopping on the validation loss and restores
the best epoch). Optimisation: AdamW with betas (0.9, 0.98) and weight decay (not on biases, LayerNorm/BatchNorm
parameters and position embeddings); linear warm-up during the first epochs, then cosine decay, stepped once per epoch;
gradient clipping at norm 1.0. perplexity = exp(loss per token) over the non-padded positions, as for the RNN.
The final model is trained with the regularisers of regularisation.py (run_reg).
"""
import math

import torch
import torch.nn.functional as F

from config import device
from data_prep import V, MAX_LEN, PAD, train_loader, val_loader
from model import TransformerCaptioner
from train import train as train_loop, set_seed


def loss_fn(model, batch):
    images, caps = batch                                     # already on the device (train() moves them)
    logits = model(images, caps[:, :-1])                     # teacher forcing
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), caps[:, 1:].reshape(-1), ignore_index=PAD)


@torch.no_grad()
def eval_loss(model, loader):
    # cross-entropy per non-pad token over a whole split
    model.eval()
    total, n = 0.0, 0
    for images, caps in loader:
        images, caps = images.to(device), caps.to(device)
        logits = model(images, caps[:, :-1])
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), caps[:, 1:].reshape(-1),
                                 ignore_index=PAD, reduction="sum").item()
        n += (caps[:, 1:] != PAD).sum().item()
    return total / n


def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.dim() < 2 or "pos" in name else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.98))


def warmup_cosine(optimizer, warmup, epochs):
    # multiplier of the learning rate at epoch e (0-based), stepped once per epoch
    f = lambda e: min(1.0, (e + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * e / epochs))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def run(cfg, seed, verbose=True):
    # build, train and return (model, history) for one configuration and one seed
    set_seed(seed)
    model = TransformerCaptioner(V, cfg["d"], cfg["layers"], cfg["heads"], MAX_LEN, cfg["dropout"]).to(device)
    opt = make_optimizer(model, cfg["lr"], cfg["wd"])
    sched = warmup_cosine(opt, cfg["warmup"], cfg["epochs"])
    val_losses = []

    def val_score_fn(model):
        l = eval_loss(model, val_loader)
        val_losses.append(l)
        return -l

    history = train_loop(model, opt, loss_fn, train_loader, val_score_fn, epochs=cfg["epochs"],
                         scheduler=sched, patience=cfg["patience"], grad_clip=1.0, device=device, verbose=verbose)
    history["val_loss"] = val_losses
    history["train_time_s"] = sum(history["seconds"])
    history["best_val_loss"] = val_losses[history["best_epoch"] - 1]
    return model, history
