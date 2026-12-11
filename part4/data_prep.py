"""Sections 2-4 of the notebook: data, tokenizer and vocabulary, maximum length and data loaders.

Importing this module loads the dataset, builds the vocabulary and creates the loaders, so that every script uses exactly
the same data, vocabulary and loaders.
  * Data: images (N, 3, 64, 64) uint8, labels in 0..9, 5 captions per image; the per-channel mean and std are computed on
    the training set only and passed to the loaders, which standardise the images.
  * Tokenizer and vocabulary (same preprocessing as Q3.1): lowercase, punctuation marks as separate tokens, split on
    whitespace; vocabulary from the training captions only, words seen fewer than MIN_FREQ = 5 times become <unk>;
    <pad> = 0, <bos> = 1, <eos> = 2, <unk> = 3. encode: caption -> [<bos>, w1, ..., wn, <eos>]; decode: ids -> words.
  * MAX_LEN = 24 (the table of learned position embeddings needs a fixed size); longer captions are truncated, keeping <eos>.
  * caption_loaders: one item per (image, caption) pair, right-padded with <pad> per mini-batch; image_loaders: one item per
    image (used to generate captions). Teacher forcing: input = caption[:, :-1], target = caption[:, 1:].
Run it directly for the checks printed in the notebook:
    python data_prep.py
"""
import re
from collections import Counter

import torch
import matplotlib.pyplot as plt

from config import DATA_DIR, OUT_DIR
from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, caption_loaders, image_loaders

# ---- 2. Data ----
data = load_coco_dominant10(root=str(DATA_DIR))     # downloads once into DATA_DIR, then uses that copy
mean, std = channel_stats(data["train"]["images"])

# ---- 3. Tokenizer and vocabulary ----
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")

def tokenize(text):
    return TOKEN_RE.findall(text.lower())

MIN_FREQ = 5                                 # same threshold as in Q3.1
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

counts = Counter(t for caps in data["train"]["captions"] for c in caps for t in tokenize(c))
itos = SPECIALS + sorted(w for w, n in counts.items() if n >= MIN_FREQ)    # id -> word
stoi = {w: i for i, w in enumerate(itos)}                                 # word -> id
V = len(itos)

def encode(caption):
    return [BOS] + [stoi.get(t, UNK) for t in tokenize(caption)] + [EOS]

def decode(ids):
    words = []
    for i in ids:
        if i == EOS:
            break
        if i not in (PAD, BOS):
            words.append(itos[i])
    return words

# ---- 4. Maximum length and data loaders ----
MAX_LEN = 24

def encode_trunc(caption):
    ids = encode(caption)
    return ids if len(ids) <= MAX_LEN else ids[:MAX_LEN - 1] + [EOS]

BATCH = 128
train_loader, val_loader, test_loader = caption_loaders(data, encode_trunc, PAD, batch_size=BATCH, mean=mean, std=std)
# one item per image, in dataset order: used to generate captions
_, val_img_loader, test_img_loader = image_loaders(data, batch_size=250, mean=mean, std=std)


def summary():
    # the checks printed in Sections 2-4 of the notebook
    for split in ["train", "validation", "test"]:
        d = data[split]
        print(f"{split:10s} images {tuple(d['images'].shape)} | labels {tuple(d['labels'].shape)} | "
              f"captions {len(d['captions'])} x {len(d['captions'][0])}")

    print("mean", mean, "| std", std)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, i in zip(axes, [0, 1500, 3000, 4500]):
        ax.imshow(data["train"]["images"][i].permute(1, 2, 0))
        ax.set_title(CLASSES[data["train"]["labels"][i]]); ax.axis("off")
    plt.savefig(OUT_DIR / "data_examples.png", dpi=120); plt.close(fig)
    for c in data["train"]["captions"][0]:
        print("-", c)
    val_tok = [t for caps in data["validation"]["captions"] for c in caps for t in encode(c)[1:-1]]
    print(f"distinct training words {len(counts)} | vocabulary size V = {V} | "
          f"<unk> rate on validation {100 * sum(t == UNK for t in val_tok) / len(val_tok):.2f}%")
    ex = data["train"]["captions"][0][0]
    print(encode(ex)); print(decode(encode(ex)))
    lengths = torch.tensor([len(encode(c)) for caps in data["train"]["captions"] for c in caps]).float()
    for q in [0.5, 0.95, 0.99, 1.0]:
        print(f"{int(q * 100):3d}% of training captions have <= {int(lengths.quantile(q))} tokens (incl. <bos>/<eos>)")

    print(f"captions longer than MAX_LEN = {MAX_LEN}: {100 * (lengths > MAX_LEN).float().mean():.2f}% (truncated)")
    images, captions = next(iter(train_loader))
    print("pairs per epoch", len(train_loader.dataset), "| batches", len(train_loader),
          "| images", tuple(images.shape), "| captions", tuple(captions.shape))
    print("input :", [itos[i] for i in captions[0, :-1].tolist()])
    print("target:", [itos[i] for i in captions[0, 1:].tolist()])
    print("non-pad target tokens:", (captions[:, 1:] != PAD).sum().item(), "of", captions[:, 1:].numel())


if __name__ == "__main__":
    summary()
