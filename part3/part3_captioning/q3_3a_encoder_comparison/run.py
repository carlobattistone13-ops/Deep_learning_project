import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch

import common
from common import CKPT_DIR
from common.models import make_cnn, make_mlp, Encoder
from load_data import load_coco_dominant10
from data import channel_stats, caption_loaders
from train import train, set_seed
from part3_captioning.captioning.tokenizer import count_words, build_vocab, encode, PAD
from part3_captioning.captioning.models import Captioner
from part3_captioning.captioning.losses import caption_loss, average_loss

ENCODER = sys.argv[1]
MODE = sys.argv[2]
SEED = int(sys.argv[3])
CLASSIFIER_FILE = {"cnn": f"q25_cnn_lr0.003_seed{SEED}.pt", "mlp": f"q3_3_mlp_classifier_seed{SEED}.pt"}

data = load_coco_dominant10()
word_to_number = build_vocab(count_words(data["train"]["captions"], min_freq=5))
pad_id = word_to_number[PAD]
encoder_fn = lambda cpt: encode(cpt, word_to_number)

mean, std = channel_stats(data["train"]["images"])
train_loader, val_loader, test_loader = caption_loaders(data, encoder_fn, pad_id, 64, mean=mean, std=std)

set_seed(SEED)
if ENCODER == "cnn":
    classifier = make_cnn()
else:
    classifier = make_mlp(2, 256)
if MODE == "frozen":
    classifier.load_state_dict(torch.load(os.path.join(CKPT_DIR, CLASSIFIER_FILE[ENCODER]), map_location="cpu"))
encoder = Encoder(classifier)
if MODE == 'frozen':
    for p in encoder.parameters():
        p.requires_grad = False
model = Captioner(encoder, vocab_size=len(word_to_number))
if MODE == "frozen":
    optimizer = torch.optim.Adam(model.decoder.parameters(), lr=1e-3)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

val_losses = []
def val_score_fn(model):
    loss = average_loss(model, val_loader, pad_id)
    val_losses.append(loss)
    return -loss

def loss_fn(model, batch):
    if MODE == "frozen":
        model.encoder.eval()
    return caption_loss(model, batch, pad_id)

history = train(model, optimizer,
                loss_fn=loss_fn,
                train_loader=train_loader,
                val_score_fn=val_score_fn,
                epochs=20, patience=3, grad_clip=5.0)

torch.save({"model": model.state_dict(),
            "train_losses": history["train_loss"],
            "val_losses": val_losses,
            "best_epoch": history["best_epoch"],
            "seconds": history["seconds"]},
           os.path.join(CKPT_DIR, f"q3_3_{ENCODER}_{MODE}_seed{SEED}.pt"))

