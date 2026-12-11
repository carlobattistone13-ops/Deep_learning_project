"""Q4.2, Sections 13-14 of the notebook: the pretrained encoder and its training function.

ResNetGrid replaces CNNGrid of Q4.1 and returns the same output: 64 image tokens of dimension D_MODEL, one per cell of an
8x8 grid, so the decoder, the attention plots and all other code stay unchanged.
  * Backbone: ResNet-18 with its ImageNet weights (1.2M images, 1000 classes), without its global average pooling and
    classification layer; it reduces the resolution 32 times.
  * Input size: our 64x64 images are upsampled to 256x256 (bilinear), which gives an 8x8 feature map (256 / 32 = 8).
  * Normalisation: the loaders' standardisation (our training-set statistics) is undone and ImageNet's is applied.
  * Head: as in CNNGrid, a 1x1 convolution 512 -> D_MODEL, a learned position embedding per cell, a LayerNorm.
  * Frozen (finetune=False): the ResNet weights are not trained, no gradients are computed through it, and its BatchNorm
    layers stay in eval mode (they keep ImageNet's statistics). Fine-tuned: the ResNet is trained with a smaller lr.
PretrainedCaptioner is the RegCaptioner of Q4.1 (optional class head, image-token dropout) with its encoder replaced.
make_optimizer_pre: AdamW as in Q4.1; the frozen ResNet is not given to the optimizer, and a fine-tuned ResNet gets its own
parameter group with a 10x smaller learning rate (otherwise the noisy gradients of the first epochs would destroy the
pretrained features). run_pre is run_reg of Q4.1 with the pretrained encoder (same loss, loader, schedule, clipping and
early stopping on the validation loss).
Run it directly for the sanity checks (shape of the image tokens, trainable vs. total parameters, loss at initialisation):
    python q42_model.py
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights   # Q4.2: pretrained encoder (torchvision)

from config import device
from data_prep import mean, std, V, MAX_LEN, PAD, train_loader, val_loader
from train import train as train_loop, set_seed, count_parameters
from training import eval_loss, warmup_cosine
from regularisation import RegCaptioner, make_reg_loss, make_train_loader


# ---- 13. The pretrained encoder ----
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406])     # statistics ResNet was trained with (ImageNet)
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225])

class ResNetGrid(nn.Module):
    """ImageNet-pretrained ResNet-18 -> 8x8 grid of d-dim vectors = 64 image tokens (same output as CNNGrid)."""

    def __init__(self, d, finetune=False, size=256):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)           # downloads the weights once
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])        # drop avgpool and fc: (B, 512, size/32, size/32)
        self.finetune, self.size = finetune, size
        if not finetune:
            for p in self.backbone.parameters():
                p.requires_grad = False                                     # frozen: never updated
        # to convert our standardised images back to [0, 1], then to ImageNet's normalisation
        self.register_buffer("data_mean", torch.as_tensor(mean).float().view(1, 3, 1, 1))
        self.register_buffer("data_std", torch.as_tensor(std).float().view(1, 3, 1, 1))
        self.register_buffer("in_mean", IMNET_MEAN.view(1, 3, 1, 1))
        self.register_buffer("in_std", IMNET_STD.view(1, 3, 1, 1))
        # the same head as CNNGrid: 1x1 conv to d, position embedding per grid cell, LayerNorm
        self.proj = nn.Conv2d(512, d, kernel_size=1)
        self.pos = nn.Parameter(torch.randn(1, (size // 32) ** 2, d) * 0.02)
        self.ln = nn.LayerNorm(d)

    def train(self, mode=True):
        super().train(mode)
        if not self.finetune:
            self.backbone.eval()             # frozen: keep ImageNet's BatchNorm statistics, also during training
        return self

    def forward(self, x):                                     # x: (B, 3, 64, 64), standardised with OUR mean/std
        x = x * self.data_std + self.data_mean                # back to [0, 1]
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)   # 64x64 -> 256x256
        x = (x - self.in_mean) / self.in_std                  # ImageNet normalisation
        with torch.set_grad_enabled(self.finetune and self.training):
            f = self.backbone(x)                              # (B, 512, 8, 8)
        f = self.proj(f).flatten(2).transpose(1, 2)           # (B, 64, d)
        return self.ln(f + self.pos)


class PretrainedCaptioner(RegCaptioner):
    """The captioner of Q4.1 with the CNN encoder replaced by a pretrained ResNet-18; the decoder is unchanged."""

    def __init__(self, vocab_size, d=256, n_layers=3, n_heads=4, max_len=MAX_LEN, dropout=0.2, finetune=False,
                 img_drop=0.0, aux=False):
        super().__init__(vocab_size, d, n_layers, n_heads, max_len, dropout, img_drop=img_drop, aux=aux)
        self.encoder = ResNetGrid(d, finetune=finetune)      # replaces CNNGrid


def count_all(model):
    return sum(p.numel() for p in model.parameters())


# ---- 14. Training ----
def make_optimizer_pre(model, lr, wd, backbone_lr_factor=0.1):
    """AdamW as in Q4.1; a fine-tuned ResNet gets a smaller learning rate (lr * backbone_lr_factor)."""
    decay, no_decay, backbone = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue                                        # frozen ResNet: not given to the optimizer
        if name.startswith("encoder.backbone."):
            backbone.append(p)
        elif p.dim() < 2 or "pos" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": wd},
              {"params": no_decay, "weight_decay": 0.0}]
    if backbone:
        groups.append({"params": backbone, "weight_decay": 0.0, "lr": lr * backbone_lr_factor})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98))


def run_pre(cfg, seed, verbose=True):
    """Like run() of Q4.1, but with the pretrained encoder: returns (model, history)."""
    set_seed(seed)
    model = PretrainedCaptioner(V, cfg["d"], cfg["layers"], cfg["heads"], MAX_LEN, cfg["dropout"],
                                finetune=cfg["finetune"], img_drop=cfg["img_drop"], aux=cfg["aux"] > 0).to(device)
    opt = make_optimizer_pre(model, cfg["lr"], cfg["wd"], cfg.get("backbone_lr_factor", 0.1))
    sched = warmup_cosine(opt, cfg["warmup"], cfg["epochs"])
    val_losses = []

    def val_score_fn(model):
        l = eval_loss(model, val_loader)
        val_losses.append(l)
        return -l

    history = train_loop(model, opt, make_reg_loss(cfg), make_train_loader(cfg["flip"]), val_score_fn, epochs=cfg["epochs"],
                         scheduler=sched, patience=cfg["patience"], grad_clip=1.0, device=device, verbose=verbose)
    history["val_loss"] = val_losses
    history["train_time_s"] = sum(history["seconds"])
    history["best_val_loss"] = val_losses[history["best_epoch"] - 1]
    return model, history


if __name__ == "__main__":
    images, captions = next(iter(train_loader))
    # sanity check
    for ft in [False, True]:
        m = PretrainedCaptioner(V, finetune=ft).to(device)
        print(f"finetune={ft}: parameters total {count_all(m):,} | trainable {count_parameters(m):,} | "
              f"ResNet backbone {count_all(m.encoder.backbone):,}")
        with torch.no_grad():
            m.eval()
            x, y = images.to(device), captions.to(device)
            print("  image tokens", tuple(m.encoder(x).shape))
            logits = m(x, y[:, :-1])
            l0 = F.cross_entropy(logits.reshape(-1, V), y[:, 1:].reshape(-1), ignore_index=PAD)
        print(f"  loss at initialisation {l0.item():.3f} vs ln V = {math.log(V):.3f}")
        del m
