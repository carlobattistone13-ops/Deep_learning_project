import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch

import common
from common import CKPT_DIR
from common.models import make_cnn, Encoder
from load_data import load_coco_dominant10
from data import channel_stats, caption_loaders
from train import train, set_seed
from part3_captioning.captioning.tokenizer import count_words, build_vocab, encode, PAD
from part3_captioning.captioning.models import Captioner
from part3_captioning.captioning.losses import caption_loss, average_loss

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0

data = load_coco_dominant10()
word_to_number = build_vocab(count_words(data["train"]["captions"], min_freq=5))
pad_id = word_to_number[PAD]
encoder_fn = lambda cpt: encode(cpt, word_to_number)

mean, std = channel_stats(data["train"]["images"])
train_loader, val_loader, test_loader = caption_loaders(data, encoder_fn, pad_id, 64, mean=mean, std=std)

set_seed(SEED)
model = Captioner(Encoder(make_cnn()), vocab_size=len(word_to_number))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

val_losses = []


def val_score_fn(model):
    loss = average_loss(model, val_loader, pad_id)
    val_losses.append(loss)
    return -loss


history = train(model, optimizer,
                loss_fn=lambda model, batch: caption_loss(model, batch, pad_id),
                train_loader=train_loader,
                val_score_fn=val_score_fn,
                epochs=20, patience=3, grad_clip=5.0)

torch.save({"model": model.state_dict(),
            "train_losses": history["train_loss"],
            "val_losses": val_losses,
            "best_epoch": history["best_epoch"],
            "seconds": history["seconds"]},
           os.path.join(CKPT_DIR, f"q3_2_rnn_seed{SEED}.pt"))
