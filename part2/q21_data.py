"""Q2.1, Step 1: the data and its normalization.

* Split sizes and class distribution: torch.bincount(labels, minlength=10) counts how many images have each label
  (torch, since numpy is not allowed). Every class has exactly 650 / 100 / 100 images, so the classes are balanced.
* Normalization statistics: channel_stats scales the pixels to [0, 1] and computes one mean and one standard deviation
  per colour channel (R, G, B), on the TRAINING set only, so that no information from the validation or test set is
  used.
* Normalized loaders: image_loaders normalizes every pixel of channel c as x' = (x/255 - mean_c) / std_c with the
  training statistics for all three splits. Check: after normalization the training images have mean ~0 and std ~1
  per channel.
Nothing is trained or saved.
    python q21_data.py
"""
import torch

import config                      # first: puts the skeleton code on the import path
from load_data import CLASSES
from common import data, mean, std, train_loader


def main():
    for split in ["train", "validation", "test"]:
        labels = data[split]["labels"]
        counts = torch.bincount(labels, minlength=len(CLASSES))
        print(f"{split:>10}: {len(labels)} images, per class: {counts.tolist()}")

    print("mean (R, G, B):", [round(v, 4) for v in mean.tolist()])
    print("std  (R, G, B):", [round(v, 4) for v in std.tolist()])

    images, labels = next(iter(train_loader))
    print("one batch:", tuple(images.shape), tuple(labels.shape))

    x = train_loader.dataset.images        # all normalized training images
    print("normalized train mean:", [round(v, 3) for v in x.mean(dim=(0, 2, 3)).tolist()])
    print("normalized train std: ", [round(v, 3) for v in x.std(dim=(0, 2, 3)).tolist()])


if __name__ == "__main__":
    main()
