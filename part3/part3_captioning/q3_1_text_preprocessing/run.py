import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch
import matplotlib.pyplot as plt

import common
from common import FIGURES_DIR
from load_data import load_coco_dominant10
from data import channel_stats, caption_loaders
from part3_captioning.captioning.tokenizer import count_words, tokenize, build_vocab, encode, PAD, EOS, BOS, UNK

data = load_coco_dominant10()

word_to_number = build_vocab(count_words(data["train"]["captions"], min_freq=5))
print("vocabulary size", len(word_to_number))

encoder_fn = lambda cpt: encode(cpt, word_to_number)
mean, std = channel_stats(data["train"]["images"])
train_loader, _, _ = caption_loaders(data, encoder_fn, pad_id=word_to_number[PAD], batch_size=4, mean=mean, std=std)
images, captions = next(iter(train_loader))
print("one batch", tuple(images.shape), tuple(captions.shape))
print(captions)

unk = 0
words = 0
for caption in data["validation"]["captions"]:
    for cpt in caption:
        for x in encode(cpt, word_to_number):
            if x == word_to_number[EOS] or x == word_to_number[BOS]:
                continue
            words += 1
            if x == word_to_number[UNK]:
                unk += 1
print(f"unk in validation {100 * unk / words:.2f}% ({unk} of {words} words)")

lengths = []
for caption in data["train"]["captions"]:
    for cpt in caption:
        lengths.append(len(tokenize(cpt)))

lengths_tensor = torch.tensor(lengths, dtype=torch.float)
print("length mean", lengths_tensor.mean().item(), "median", lengths_tensor.median().item(),
      "min", min(lengths), "max", max(lengths))
print(f"captions with at most 15 tokens {(lengths_tensor <= 15).float().mean().item() * 100:.1f}%")

plt.hist(lengths, bins=range(min(lengths), max(lengths) + 2))
plt.xlabel("caption length (tokens)")
plt.ylabel("number of captions")
plt.title("Caption lengths (training set)")
plt.savefig(os.path.join(FIGURES_DIR, "q31_caption_lengths.png"))
