import torch
import torch.nn.functional as F


def caption_loss(model, batch, pad_id):
    images, captions = batch
    inputs = captions[:, :-1]
    targets = captions[:, 1:]
    scores = model(images, inputs)
    return F.cross_entropy(scores.reshape(-1, scores.size(-1)),
                           targets.reshape(-1),
                           ignore_index=pad_id)


@torch.no_grad()
def average_loss(model, loader, pad_id):
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    for images, captions in loader:
        images, captions = images.to(device), captions.to(device)
        inputs = captions[:, :-1]
        targets = captions[:, 1:]
        scores = model(images, inputs)
        total_loss += F.cross_entropy(scores.reshape(-1, scores.size(-1)),targets.reshape(-1),ignore_index=pad_id, reduction="sum").item()
        total_tokens += (targets != pad_id).sum().item()
    return total_loss / total_tokens
