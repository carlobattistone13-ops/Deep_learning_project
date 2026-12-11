import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch

import common
from common import CKPT_DIR
from common.models import make_cnn, make_mlp, Encoder
from train import get_device
from load_data import load_coco_dominant10
from data import channel_stats, image_loaders
from metrics import bleu4, class_mention_accuracy
from part3_captioning.captioning.tokenizer import count_words, build_vocab
from part3_captioning.captioning.models import Captioner
from part3_captioning.captioning.evaluate import generate_captions, reference_tokens

data = load_coco_dominant10()
word_to_number = build_vocab(count_words(data["train"]["captions"], min_freq=5))

mean, std = channel_stats(data["train"]["images"])
_, val_images, test_images = image_loaders(data, 128, mean=mean, std=std)


def build_model(encoder_name):
    if encoder_name == "cnn":
        classifier = make_cnn()
    else:
        classifier = make_mlp(2, 256)
    return Captioner(Encoder(classifier), vocab_size=len(word_to_number))


RUNS = [('cnn', 'joint'), ('mlp','joint'), ('cnn', 'frozen'), ('mlp','frozen')]

for encoder, mode in RUNS:
    val_bleu = []
    test_bleu = []
    mention = []
    for seed in range(3):
        model = build_model(encoder).to(get_device())
        model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"q3_3_{encoder}_{mode}_seed{seed}.pt"), map_location="cpu")["model"])
        captions = generate_captions(model, val_images, word_to_number)
        val = bleu4(captions, reference_tokens(data, "validation"))
        val_bleu.append(val)
        test_captions = generate_captions(model, test_images, word_to_number)
        test_bleu.append(bleu4(test_captions, reference_tokens(data, "test")))
        mention.append(class_mention_accuracy(test_captions, data["test"]["labels"]))

    val_bleu = torch.tensor(val_bleu)
    test_bleu = torch.tensor(test_bleu)
    mention = torch.tensor(mention)
    print(encoder, mode)
    print(f"val BLEU {val_bleu.mean():.2f} +- {val_bleu.std():.2f}")
    print(f"test BLEU {test_bleu.mean():.2f} +- {test_bleu.std():.2f}")
    print(f"mention {mention.mean():.2f} +- {mention.std():.2f}")
