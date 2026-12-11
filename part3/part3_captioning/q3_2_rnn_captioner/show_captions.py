import os
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch
import matplotlib.pyplot as plt

import common
from common import CKPT_DIR, FIGURES_DIR
from common.models import make_cnn, Encoder
from train import get_device
from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from part3_captioning.captioning.tokenizer import count_words, build_vocab, BOS, EOS
from part3_captioning.captioning.models import Captioner
from part3_captioning.captioning.decoding import greedy_decode
from part3_captioning.captioning.evaluate import ids_to_words

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0

data = load_coco_dominant10()
word_to_number = build_vocab(count_words(data["train"]["captions"], min_freq=5))
number_to_word = {number: word for word, number in word_to_number.items()}

mean, std = channel_stats(data["train"]["images"])
_, _, test_images = image_loaders(data, 12, mean=mean, std=std)

model = Captioner(Encoder(make_cnn()), vocab_size=len(word_to_number)).to(get_device())
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"q3_2_rnn_seed{SEED}.pt"), map_location="cpu")["model"])

images, labels = next(iter(test_images))
generated = greedy_decode(model, images.to(get_device()), word_to_number[BOS], word_to_number[EOS])

for i in range(12):
    caption = " ".join(ids_to_words(generated[i].tolist(), word_to_number, number_to_word))
    print(f"{i:2d} [{CLASSES[labels[i]]}] {caption}")

GOOD = [3, 4, 6, 10]
BAD = [0, 1, 8, 11]
fig, axes = plt.subplots(2, 4, figsize=(16, 10.5), layout="constrained")
for ax, i in zip(axes.flat, GOOD + BAD):
    caption = " ".join(ids_to_words(generated[i].tolist(), word_to_number, number_to_word))
    ax.imshow(data["test"]["images"][i].permute(1, 2, 0))
    ax.set_title(f"[{CLASSES[labels[i]]}]\n" + "\n".join(textwrap.wrap(caption, 30)), fontsize=15)
    ax.axis("off")
fig.savefig(os.path.join(FIGURES_DIR, f"q32_captions_seed{SEED}.png"), dpi=110)
