import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch

import common
from common import CKPT_DIR
from common.models import make_cnn, Encoder
from train import get_device
from load_data import load_coco_dominant10
from data import channel_stats, image_loaders
from metrics import bleu4, distinct_ngrams
from part3_captioning.captioning.tokenizer import count_words, build_vocab
from part3_captioning.captioning.models import Captioner
from part3_captioning.captioning.evaluate import generate_captions_beam, reference_tokens

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0

data = load_coco_dominant10()
word_to_number = build_vocab(count_words(data["train"]["captions"], min_freq=5))

mean, std = channel_stats(data["train"]["images"])
_, _, test_images = image_loaders(data, 128, mean=mean, std=std)

model = Captioner(Encoder(make_cnn()), vocab_size=len(word_to_number)).to(get_device())
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"q3_3_cnn_frozen_seed{SEED}.pt"), map_location="cpu")["model"])

references = reference_tokens(data, "test")

for beam_size in [1, 3, 5]:
    for normalize in [False, True]:
        captions = generate_captions_beam(model, test_images, word_to_number, beam_size, normalize)
        bleu = bleu4(captions, references)
        length = sum(len(c) for c in captions) / len(captions)
        print(beam_size, normalize, f"BLEU {bleu:.2f}", f"length {length:.2f}",
              "words", distinct_ngrams(captions, 1), "bigrams", distinct_ngrams(captions, 2))
