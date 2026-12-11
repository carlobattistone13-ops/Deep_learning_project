import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

import common
from common import CKPT_DIR
from common.models import make_mlp
from load_data import load_coco_dominant10
from data import channel_stats, image_loaders
from train import train, set_seed

data = load_coco_dominant10()
mean, std = channel_stats(data["train"]["images"])
train_loader, val_loader, test_loader = image_loaders(data, 64, mean=mean, std=std)


def loss_fn(model, batch):
    images, labels = batch
    return F.cross_entropy(model(images), labels)


@torch.no_grad()
def accuracy_on(model, loader):
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    for images, labels in loader:
        preds = model(images.to(device)).argmax(dim=1)
        correct += (preds.cpu() == labels).sum().item()
    return correct / len(loader.dataset)


for seed in range(3):
    set_seed(seed)
    classifier = make_mlp(2, 256)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-5)

    train(classifier, optimizer, loss_fn, train_loader,
          val_score_fn=lambda model: accuracy_on(model, val_loader),
          epochs=50, patience=10)

    print(seed, "test accuracy", accuracy_on(classifier, test_loader))
    torch.save(classifier.state_dict(), os.path.join(CKPT_DIR, f"q3_3_mlp_classifier_seed{seed}.pt"))
