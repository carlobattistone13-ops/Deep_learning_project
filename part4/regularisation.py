"""Section 6.2 of the notebook (and the run bookkeeping of Section 9): regularisation of the Q4.1 captioner.

The Transformer of 6.1 overfits after about 9 epochs. Five regularisers, all acting only during training:
  * horizontal flips (flip=True of the skeleton's ImageDataset);
  * label smoothing 0.1 (target 0.9 on the true next word, 0.1 spread over the vocabulary);
  * auxiliary class loss 0.3: a linear head on the mean of the 64 image tokens predicts the image's class
    (loss = caption loss + 0.3 * class loss);
  * word dropout 0.1: 10% of the input words (not <bos>, not padding) are replaced by <unk>;
  * image-token dropout 0.1: 10% of the 64 image tokens are zeroed (rescaled by 1/0.9).
RegCaptioner is TransformerCaptioner with image-token dropout and the optional class head; LabelledCaptions wraps the
skeleton's CaptionDataset to also return the image's class; make_reg_loss builds the regularised loss; run_reg is run of
Section 6 with this loss and loader (same optimiser, schedule, clipping and early stopping on the plain validation loss).
After every epoch it also records the plain loss on a fixed subset of the training set (first 1,000 images, no flips),
which can be compared with the validation loss to measure overfitting.
get_run trains and validates one configuration with one seed, or loads it if it was saved before
(part4_outputs/q41_reg_results.json, checkpoints/q41reg_<id>_seed<s>.pt).
Run it directly for the sanity check (loss at initialisation with every regulariser ~ ln V + 0.3 ln 10):
    python regularisation.py
"""
import math
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn.utils.rnn import pad_sequence

from config import device, OUT_DIR, CKPT_DIR, cfg_id     # first: puts the skeleton code on the import path
from data import ImageDataset, CaptionDataset, PadCollate
from data_prep import data, mean, std, tokenize, encode_trunc, V, MAX_LEN, PAD, BOS, UNK, BATCH, val_loader, val_img_loader
from model import TransformerCaptioner
from train import train as train_loop, set_seed, count_parameters
from training import eval_loss, make_optimizer, warmup_cosine
from decoding import generate
from evaluation import caption_metrics
import metrics


class RegCaptioner(TransformerCaptioner):
    """Q4.1 captioner + image-token dropout + optional class head (both used in training only)."""

    def __init__(self, vocab_size, d=256, n_layers=3, n_heads=4, max_len=MAX_LEN, dropout=0.2,
                 img_drop=0.0, aux=False, n_classes=10):
        super().__init__(vocab_size, d, n_layers, n_heads, max_len, dropout)
        self.img_drop = img_drop
        self.cls_head = nn.Linear(d, n_classes) if aux else None

    def image_tokens(self, images):
        memory = self.encoder(images)                                        # (B, 64, d)
        if self.training and self.img_drop > 0:                              # drop whole image tokens
            keep = (torch.rand(memory.shape[:2] + (1,), device=memory.device) > self.img_drop).float()
            memory = memory * keep / (1 - self.img_drop)
        return memory

    def forward(self, images, tokens, return_class=False):
        memory = self.image_tokens(images)
        logits = self.decode(tokens, memory)[0]
        if return_class:
            return logits, self.cls_head(memory.mean(dim=1))                 # class from the average image token
        return logits


class LabelledCaptions(Dataset):
    """The skeleton's CaptionDataset, returning also the class of the image: (image, caption ids, label)."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, p):
        image, caption = self.base[p]
        return image, caption, self.base.image_dataset.labels[self.base.pairs[p][0]]


def collate_labelled(batch):
    images, captions, labels = zip(*batch)
    return torch.stack(images), pad_sequence(captions, batch_first=True, padding_value=PAD), torch.stack(labels)


_TRAIN_IMAGES = {f: ImageDataset(data["train"]["images"], data["train"]["labels"], mean, std, flip=f)
                 for f in [False, True]}                                    # built once (as image_datasets does)

def make_train_loader(flip):
    pairs = LabelledCaptions(CaptionDataset(_TRAIN_IMAGES[flip], data["train"]["captions"], encode_trunc))
    return DataLoader(pairs, batch_size=BATCH, shuffle=True, collate_fn=collate_labelled)


def make_reg_loss(cfg):
    def loss_fn_reg(model, batch):
        images, caps, labels = batch
        inp, tgt = caps[:, :-1], caps[:, 1:]                                 # teacher forcing
        if cfg["word_drop"] > 0:                                             # word dropout on the INPUT only
            drop = (torch.rand(inp.shape, device=inp.device) < cfg["word_drop"]) & (inp != PAD) & (inp != BOS)
            inp = inp.masked_fill(drop, UNK)
        if cfg["aux"] > 0:
            logits, cls = model(images, inp, return_class=True)
        else:
            logits = model(images, inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                               ignore_index=PAD, label_smoothing=cfg["ls"])
        if cfg["aux"] > 0:
            loss = loss + cfg["aux"] * F.cross_entropy(cls, labels)
        return loss
    return loss_fn_reg


# fixed subset of the TRAINING set (first 1,000 images, no flips) to measure overfitting
_train_plain = _TRAIN_IMAGES[False]
train_eval_loader = DataLoader(Subset(CaptionDataset(_train_plain, data["train"]["captions"], encode_trunc), range(5000)),
                               batch_size=512, collate_fn=PadCollate(PAD))
train_img_loader = DataLoader(Subset(_train_plain, range(1000)), batch_size=250)
TRAIN_REFS = [[tokenize(c) for c in caps] for caps in data["train"]["captions"][:1000]]


def build_reg(cfg):
    return RegCaptioner(V, cfg["d"], cfg["layers"], cfg["heads"], MAX_LEN, cfg["dropout"],
                        img_drop=cfg["img_drop"], aux=cfg["aux"] > 0).to(device)

def run_reg(cfg, seed, verbose=True):
    set_seed(seed)
    model = build_reg(cfg)
    opt = make_optimizer(model, cfg["lr"], cfg["wd"])
    sched = warmup_cosine(opt, cfg["warmup"], cfg["epochs"])
    loader = make_train_loader(cfg["flip"])
    val_losses, train_losses = [], []

    def val_score_fn(model):
        l = eval_loss(model, val_loader)
        val_losses.append(l)
        train_losses.append(eval_loss(model, train_eval_loader))           # plain loss on the training subset
        return -l

    history = train_loop(model, opt, make_reg_loss(cfg), loader, val_score_fn, epochs=cfg["epochs"],
                         scheduler=sched, patience=cfg["patience"], grad_clip=1.0, device=device, verbose=verbose)
    history["val_loss"] = val_losses
    history["train_eval_loss"] = train_losses
    history["train_time_s"] = sum(history["seconds"])
    history["best_val_loss"] = val_losses[history["best_epoch"] - 1]
    return model, history


# ---- saved runs of Section 9 ----
REG_FILE = OUT_DIR / "q41_reg_results.json"
REG = json.load(open(REG_FILE)) if REG_FILE.exists() else {}

def train_bleu(model):
    return float(metrics.bleu4(generate(model, train_img_loader), TRAIN_REFS))

def evaluate_val(model, h):
    b = h["best_epoch"]
    res = {"best_epoch": b, "epochs_run": len(h["train_loss"]), "train_time_min": h["train_time_s"] / 60,
           "sec_per_epoch": h["train_time_s"] / len(h["train_loss"]),
           "val_loss": h["val_loss"][b - 1], "val_ppl": math.exp(h["val_loss"][b - 1]),
           "train_eval_loss": h["train_eval_loss"][b - 1],
           "val_greedy": caption_metrics(generate(model, val_img_loader), "validation"),
           "train_bleu4": train_bleu(model)}
    res["loss_gap"] = res["val_loss"] - res["train_eval_loss"]
    res["bleu_gap"] = res["train_bleu4"] - res["val_greedy"]["bleu4"]
    return res

def get_run(name, cfg, seed):
    """Train + validate one configuration and seed, or load it if it was saved before."""
    key, path = f"{cfg_id(cfg)}|{seed}", CKPT_DIR / f"q41reg_{cfg_id(cfg)}_seed{seed}.pt"
    if key in REG and path.exists():
        model = build_reg(cfg)
        model.load_state_dict(torch.load(path, map_location=device))
        return model, REG[key]
    print(f"\n========== {name}, seed {seed} ==========")
    model, h = run_reg(cfg, seed)
    REG[key] = {"name": name, "cfg": cfg, "seed": seed, "history": h, "val": evaluate_val(model, h)}
    torch.save(model.state_dict(), path)
    with open(REG_FILE, "w") as f:
        json.dump(REG, f, indent=1)
    return model, REG[key]


if __name__ == "__main__":
    # sanity check: one labelled batch, the loss of every regulariser at initialisation
    _b = next(iter(make_train_loader(True)))
    print("batch:", tuple(_b[0].shape), tuple(_b[1].shape), tuple(_b[2].shape), "| labels", _b[2][:8].tolist())
    _m = RegCaptioner(V, img_drop=0.1, aux=True).to(device).train()
    _cfg = {"word_drop": 0.1, "ls": 0.1, "aux": 0.3}
    print(f"training loss at initialisation (all regularisers): {make_reg_loss(_cfg)(_m, [t.to(device) for t in _b]).item():.3f}"
          f"  (≈ ln V + 0.3 ln 10 = {math.log(V) + 0.3 * math.log(10):.3f})")
    print(f"class head parameters: {count_parameters(_m.cls_head):,} (not used to generate captions)")
    del _m, _b
