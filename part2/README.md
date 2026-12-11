# Part 2: Image classification with MLPs and CNNs (Q2.1–Q2.5)

**Deep Learning 2026-27, course project, Part 2, Group 29.**

Python scripts that reproduce every table and figure of Part 2 of the report. They contain the code of our Part 2
notebook, split into separate files; the code is unchanged, except that the figures are saved to files instead of being
shown, and that the steps are separate scripts which read each other's results from `results/`.

| Question | What we do | Script |
|---|---|---|
| Q2.1 | data: split sizes, class distribution, normalization statistics | `q21_data.py` |
| Q2.1 | linear classifier: learning rate, learning curves, test and per-class accuracy | `q21_linear.py` |
| Q2.2 | configurable MLP and stage-wise search on the validation set | `q22_search.py` |
| Q2.2 | selected MLP with 3 seeds: learning curves, test accuracy, comparison with the linear model | `q22_final.py` |
| Q2.3 | one-factor-at-a-time study around the selected MLP (learning rate, dropout, normalization, flips), 3 seeds | `q23_study.py` |
| Q2.3 | per-class accuracy, confusion matrix, how often each class is predicted | `q23_confusion.py` |
| Q2.4 | first-layer weights as images (linear model and MLP), raw and learned change W − W_init | `q24_weights.py` |
| Q2.4 | accuracy of the MLP on shifted test images | `q24_shift.py` |
| Q2.4 | MLP retrained on images with permuted pixels | `q24_permutation.py` |
| Q2.5 | CNN: learning-rate selection, 3 seeds, retrained on permuted pixels | `q25_train.py` |
| Q2.5 | CNN vs. MLP on shifted test images; check "shift modulo 8" | `q25_shift.py` |
| Q2.5 | comparison of the linear model, the MLP and the CNN | `q25_compare.py` |

Only `torch`, `matplotlib` and the skeleton code are used (no numpy, scikit-learn, `torchvision.models` or pretrained
weights). Every selection decision is made on the validation set; the test set is used only for the final numbers.
Seeds 0, 1 and 2 are used everywhere.

---

## How to run

### 1. Requirements

`pip install torch matplotlib pyarrow pillow` (`pyarrow` and `pillow` are used by `load_data.py` to read the dataset).
Internet is needed once, to download the dataset (≈ 80 MB) into `data/`.

All reported numbers of Part 2 were obtained **on a laptop CPU**. To use a GPU, set the environment variable
`USE_GPU=1` (the numbers can then differ very slightly).

### 2. Folder layout

The skeleton code (unchanged) is in the repository root and the scripts are in `part2/`. Everything the scripts produce
goes to folders in the repository root, which are not part of the submission:

```
load_data.py, data.py, train.py, metrics.py   skeleton code (unchanged)
data/                                         dataset cache (downloaded on the first run)
results/                                      numbers (JSON)
figures/                                      plots
checkpoints/                                  trained models
part2/                                        these scripts
```

Run the scripts from the repository root (`python part2/q21_data.py`) or from `part2/` (`python q21_data.py`).
To use other folders, set the environment variables `PART2_DIR` (the folder for `data/`, `results/`, `figures/`,
`checkpoints/`) or `SKELETON_DIR` (the skeleton files).

### 3. Order

| Step | Command | What it does | Time (laptop CPU), first run → afterwards |
|---|---|---|---|
| 1 | `python q21_data.py` | Q2.1: split sizes, class distribution, normalization statistics | seconds |
| 2 | `python q21_linear.py` | Q2.1: 5 learning rates × 3 seeds, curves, test accuracy (`--check`: one run) | ≈ 15 min |
| 3 | `python q22_search.py` | Q2.2: parameter counts and the stage-wise search (`--test-run`: one run) | ≈ 15 min |
| 4 | `python q22_final.py` | Q2.2: selected MLP (the reported configuration, see below), 3 seeds, curves, comparison; writes `results/q22_final.json` | ≈ 3 min |
| 5 (optional) | `python q23_control_run.py` | checks that the selected MLP of Q2.2 is reproduced (seed 0) | ≈ 1 min |
| 6 | `python q23_study.py` | Q2.3: 33 MLP runs, summary table, LaTeX rows | ≈ 25 min → seconds |
| 7 | `python q23_confusion.py` | Q2.3: per-class accuracy, confusion matrix | seconds |
| 8 | `python q24_weights.py` | Q2.4: weight images (retrains the linear model once) | ≈ 3 min → seconds |
| 9 | `python q24_shift.py` | Q2.4: MLP under shifts | ≈ 1 min |
| 10 | `python q24_permutation.py` | Q2.4: MLP retrained on permuted pixels (not cached) | ≈ 4 min |
| 11 (optional) | `python cnn.py` | prints the CNN and the parameter counts | seconds |
| 12 | `python q25_train.py` | Q2.5: 11 CNN runs (`--speed-test`: time per epoch only) | ≈ 70 min → seconds |
| 13 | `python q25_shift.py` | Q2.5: CNN vs. MLP under shifts, shift-modulo-8 check | ≈ 2 min |
| 14 | `python q25_compare.py` | Q2.5: linear vs. MLP vs. CNN | seconds |

Q2.3–Q2.5 need `results/q22_final.json`, written by step 4.

**Reproducibility of the search.** The stages of the Q2.2 search are decided by differences of a few tenths of a point,
smaller than the seed-to-seed noise, so on another machine tiny floating-point differences can make it select a different,
equally good configuration (on one laptop CPU it selected dropout 0.2 with a cosine schedule: 37.83 ± 0.25% validation
accuracy vs. 37.50 ± 0.52% for the reported configuration, within the noise). To reproduce the numbers of the report,
`q22_final.py` therefore trains the configuration **reported in Q2.2** (2×256 ReLU, Adam lr 10⁻⁵, no dropout, no schedule,
patience 10), which Q2.3–Q2.5 then read; `python q22_final.py --from-search` uses the configuration selected on your machine
instead. Q2.1 and every training run with a fixed configuration are reproduced exactly with the same seed and hardware,
and up to small floating-point differences on other hardware. The long training runs of Q2.3 and Q2.5 are saved to
`results/` (and their models to `checkpoints/`) as soon as they finish, and runs that are already saved are skipped:
an interrupted script continues where it stopped. To train a run again, delete its entry (or the file) in `results/`.

---

## Files

### Shared code (imported by the scripts)

| File | Content |
|---|---|
| `config.py` | paths, skeleton code on the import path, device (CPU by default), `SEEDS = [0, 1, 2]` |
| `common.py` | shared code of Q2.1 and Q2.2: data, `mean`, `std`, loaders, `make_linear_model`, `loss_fn`, `evaluate`, `mean_std`, `make_mlp`, `ACTIVATIONS`, `make_optimizer_from`, `make_scheduler_from`, `train_model`, `train_config` |
| `training.py` | `make_loaders`, `train_on`, `BEST_CONFIG`, `train_config_on`, `STUDY_BASE`, `STUDY`, `run_study`, `runs_of`, `fmt_ms`, `compare`, `load_base_mlp` |
| `inductive_bias.py` | linear baseline (`get_linear_runs`), `weights_to_image`, `initial_weights`, `SHIFTS`, `shifted_accuracy`, `shift_curve`, `permute_pixels`, `make_permuted_loaders` |
| `cnn.py` | `make_cnn`, `run_cnn`, `load_cnn`, `CNN_LRS`, `BEST_CNN_LR` |

### Notebook sections → files

| Notebook section | File |
|---|---|
| Q2.1 Step 1: load the data, split sizes, class distribution, normalization, loaders | `common.py`, `q21_data.py` |
| Q2.1 Steps 2–3: linear model, loss and evaluation, one training run, learning rate, curves, test accuracy | `common.py`, `q21_linear.py` |
| Q2.2 Steps 1–3: configurable MLP, `train_model`, the stage-wise search | `common.py`, `q22_search.py` |
| Q2.2 Step 4: selected MLP with 3 seeds, curves, comparison with the linear model | `q22_final.py` |
| Data loaders with and without flips and normalization; training function `train_on` | `training.py` |
| The selected MLP of Q2.2 and a control run | `training.py`, `q23_control_run.py` |
| Q2.3: design, running and saving, all runs, summary table, LaTeX rows | `training.py`, `q23_study.py` |
| Q2.3: per-class accuracy, confusion matrix, how often each class is predicted | `q23_confusion.py` |
| Q2.4: load the baseline MLPs, linear baseline retrained, weights as images, W − W_init | `q24_weights.py`, `inductive_bias.py` |
| Q2.4: shifted test images | `q24_shift.py`, `inductive_bias.py` |
| Q2.4: pixel permutation, retraining the MLP | `q24_permutation.py`, `inductive_bias.py` |
| Q2.5: the CNN; running and saving the CNN runs | `cnn.py` |
| Q2.5: speed test, learning-rate selection, pixel permutation with the CNN | `q25_train.py` |
| Q2.5: shift experiment with the CNN, figure, shift-modulo-8 check | `q25_shift.py` |
| Q2.5: comparison of the linear model, MLP and CNN | `q25_compare.py` |

---

## What the code does

### Q2.1 Data and a linear baseline (`q21_data.py`, `q21_linear.py`)

* **Data.** `load_coco_dominant10()` returns the splits `train`, `validation` and `test`, each with uint8 images
  `(N, 3, 64, 64)`, labels in `{0, …, 9}` and 5 captions per image. `torch.bincount` gives the class distribution:
  6500 / 1000 / 1000 images, exactly 650 / 100 / 100 per class, so the classes are balanced.
* **Normalization.** `channel_stats` scales the pixels to [0, 1] and computes one mean and one standard deviation per
  colour channel, on the **training set only**; `image_loaders` normalizes all three splits with them,
  x' = (x/255 − mean_c)/std_c. Check: the normalized training images have mean ≈ 0 and std ≈ 1 per channel.
* **Model.** A linear classifier is an MLP with no hidden layer: `Flatten` (12,288 numbers) and `Linear(12288, 10)`,
  122,890 parameters (multinomial logistic regression; the softmax is inside the cross-entropy loss).
* **Training.** Plain mini-batch SGD (no momentum, no weight decay), batch size 64, a fixed budget of 50 epochs, with the
  skeleton's `train()`, which restores the parameters of the epoch with the best validation accuracy. `set_seed(seed)` is
  called before the model is built, so it fixes the initial weights and the shuffling order.
* **Learning rate.** 1e-4, 3e-4, 1e-3, 1e-2 and 1e-1, each with seeds 0, 1, 2; the one with the highest mean
  best-validation accuracy is chosen. The script then draws the learning curves (training and validation loss,
  validation accuracy, star at the restored epoch), reports the test accuracy (mean ± std over the 3 seeds) and the
  per-class accuracy, and saves the 3 models (used in Q2.2 for the comparison).

### Q2.2 MLP (`q22_search.py`, `q22_final.py`)

* **Model.** `make_mlp(depth, width, activation, dropout)` stacks `depth` hidden layers [Linear → activation → Dropout]
  between `Flatten` and the output layer. A hidden layer `Linear(n_in, n_out)` has n_in·n_out + n_out parameters, so
  almost all parameters are in the first layer (12,288 × width).
* **Training function.** `train_model` works with any model, optimizer, learning-rate schedule, number of epochs and
  early-stopping patience. After every epoch it also records the validation loss and the training accuracy and loss,
  measured in eval mode on the (unshuffled) training images.
* **Search.** One design choice at a time (a greedy, stage-wise search), all with seed 0 and at most 50 epochs:
  (1) learning rate with Adam, (2) optimizer (Adam, AdamW, RMSprop; SGD and SGD with momentum with their own learning
  rates), (3) depth × width, (4) activation (ReLU, Tanh, GELU), (5) dropout, (6) learning-rate schedule (none, cosine,
  step), (7) early-stopping patience. In stages 3–7, among the options within 0.5 points of the best validation
  accuracy, the first one listed (the simplest) is kept. Stage 8 reruns the 3 best configurations with seeds 1 and 2
  and selects, among those within 0.5 points of the best mean, the one with the fewest parameters.
* **Selected MLP.** The configuration reported in Q2.2 (see "Reproducibility of the search" above) is trained with seeds
  0, 1, 2; the script draws its learning curves, compares it with the linear
  model (parameters, training, validation and test accuracy, per-class test accuracy) and saves the configuration and
  its results to `results/q22_final.json`, which Q2.3–Q2.5 read.

### Shared training code (`training.py`)

* **`make_loaders(flip, normalize)`** returns the (train, validation, test) loaders, with the training-set statistics
  `mean` and `std` of Q2.1. `flip=True` flips each **training** image horizontally with probability 1/2 every time it is
  read (data augmentation, implemented in the skeleton's `image_loaders`); validation and test images are never flipped.
  `normalize=False` only scales the pixels to [0, 1].
* **`train_on`** is the function `train_model` of Q2.2 with two changes:
  1. **The loaders are an argument**: the normal loaders, the loaders with flips (Q2.3) or with permuted pixels (Q2.4, Q2.5).
  2. **The training accuracy is measured on a separate copy of the training images** (`TensorDataset`): normalized,
     never flipped and not shuffled. With the flipping dataset the training accuracy would be measured on randomly
     flipped images, so it would change from one measurement to the next; and every random flip draws a number from
     PyTorch's random number generator, so runs with the same seed would no longer be comparable. The training accuracy
     is only a diagnostic: it does not influence training, model selection or the test accuracy, and the flips still act
     on every training update.

  The learning-rate scheduler of Q2.2 is removed, since the selected configuration does not use one. `set_seed(seed)`
  is called before the model is built, so the seed fixes the initial weights, the shuffling order, the dropout masks and
  the flips: the same seed gives exactly the same run.
* **The selected MLP of Q2.2** is read from `results/q22_final.json` (not typed by hand). The **control run**
  (`q23_control_run.py`) trains it exactly as in Q2.2 (patience 10, seed 0). Expected: best epoch 14, validation
  accuracy 0.372, test accuracy 0.297. We obtain the same best epoch and validation accuracy; the test accuracy (0.300)
  differs by 3 images out of 1000, because this CPU rounds floating-point operations slightly differently.

### Q2.3 A rigorous empirical study (`q23_study.py`, `q23_confusion.py`)

**Design.**
* **Baseline:** the MLP selected in Q2.2 (2×256, ReLU, Adam with lr 1e-5, no dropout, normalized inputs, no augmentation).
* **One factor at a time:** every run changes exactly one value with respect to the baseline; everything else stays fixed.
* **Same budget:** every run trains for exactly **50 epochs without early stopping** (Q2.2 used patience 10); the
  parameters of the epoch with the best validation accuracy are restored at the end.
* **3 seeds** (0, 1, 2) for every value.

| Factor | Values | Why |
|---|---|---|
| learning rate (Adam fixed) | 1e-6, 3e-6, **1e-5**, 3e-5, 1e-4, 3e-4 | the most influential hyperparameter; Q2.2 chose it with one seed on a 1×256 MLP |
| dropout | **0**, 0.2, 0.5, 0.8 | regularization that constrains the network |
| input normalization | **on**, off | changes the conditioning of the optimization, not the capacity of the model |
| data augmentation (horizontal flips) | **off**, on | regularization that gives the model more varied training images |

Bold: baseline. The learning rate uses a log grid (factor about 3) centred on the Q2.2 value. The first grids were
3e-6 … 3e-4 and dropout 0 … 0.5; since 3e-6 and 0.5 did not underfit, we added 1e-6 and 0.8. Depth and width are not
revisited: in Q2.2 their effects were within the seed-to-seed noise.

**Running and saving.** `run_study(cfg, seed)` trains one configuration with one seed and saves the numbers to
`results/q23_runs.json` after every run. Runs that are already saved are not repeated: the baseline appears in all four
factors but is trained only once (9 different configurations × 3 seeds = 33 runs). For each run we save the final
numbers, the per-epoch curves and the 1000 test predictions (for the confusion matrix). The three baseline models are
saved in `checkpoints/`, since Q2.4 uses them. A first baseline run (seed 0) must give the same best epoch and
validation accuracy as the control run (epoch 14, 0.372), since the first 14 epochs are identical with and without
early stopping.

**Summary table** (mean ± std over the 3 seeds):
* **train@best:** training accuracy at the restored epoch. It depends on when the noisy validation curve peaks, so it
  varies a lot across seeds (47.9–64.5% for the baseline).
* **train@50:** training accuracy after the full 50-epoch budget. Since all runs have the same budget, this is a
  cleaner measure of how much a setting can fit the training set; we use it in the report for under- and overfitting.
* **val acc / test acc:** accuracy of the restored model.
* **Δ val / Δ test:** difference of the means to the baseline, in points. A `*` means that the per-seed results **do not
  overlap** with those of the baseline (all three above or all three below): we count only these differences as
  meaningful. With three seeds a formal statistical test would have little power, so we use this simple, conservative rule.
* **best epochs:** the restored epoch per seed; values close to 50 mean that the model was still learning.

The script also prints the rows of Table Q2.3 for LaTeX (train@50, validation and test accuracy), so that no number is
copied by hand.

**Best model, per-class accuracy and confusion matrix** (`q23_confusion.py`). No variant beats the baseline beyond the
seed noise on the validation set, so the **baseline** is our best model (only the validation set is used for this choice).
* **Per-class accuracy:** for each class, the fraction of its 100 test images classified correctly, mean ± std over seeds.
* **Confusion matrix:** row = true class, column = predicted class, summed over the 3 seeds (each row: 300 test images).
* **Most frequent confusions:** the largest entries outside the diagonal.
* **How often each class is predicted** (column sums): many images of other classes are predicted as *cat*, so a high
  per-class accuracy can be misleading. An unbiased model would predict every class about 300 times out of 3000; the
  model predicts *cat* 554 times and *horse* only 189 times, and only about a quarter of the *cat* predictions are correct
  (133 of 554).

### Q2.4 Inductive biases of MLPs (`q24_weights.py`, `q24_shift.py`, `q24_permutation.py`)

Three experiments ask what an MLP assumes about images. The functions work for any model that takes images of shape
(3, 64, 64), so Q2.5 reuses them for the CNN. The three baseline MLPs of Q2.3 are loaded from `checkpoints/`; their test
accuracies must equal those of Table Q2.3 (0.300, 0.297, 0.292).

**Linear baseline, retrained.** The weights of the linear model of Q2.1 were not saved, so we retrain it with the Q2.1
settings (`make_linear_model`, plain SGD, lr 3e-4, 50 epochs) for the three seeds. Seed 0 is used for the class
templates, and all three seeds are reused in the comparison of Q2.5, so that the three models are trained on the same
machine. For seed 0 the restored epoch is 22 and the test accuracy 26.3%, against epoch 30 and 27.1% in Q2.1: the
validation curve of the linear model is flat and noisy, so tiny floating-point differences between machines change
which epoch is the best. The difference is within the seed-to-seed standard deviation of Q2.1 (0.83 points).

**1. First-layer weights as images.** Each unit of the first layer has one weight per input value
(3 × 64 × 64 = 12,288). Reshaped to (3, 64, 64), each weight sits at the position of the pixel (and colour channel) it
multiplies, so the weights can be drawn as an image: **grey** = weight 0, **brighter** = positive weight on that colour at
that pixel, **darker** = negative weight.
* **Linear model:** row *k* of `W` (10 × 12288) is the **template of class k**: the score of class *k* is the sum of
  (weight × pixel), so the template shows which colours at which positions raise the score of that class.
* **MLP:** `W1` (256 × 12288) has one row per hidden unit; we show the 16 units with the largest weights. Only the first
  layer can be drawn as images, because only it is connected to the pixels.
* **Learned change W − W_init.** The raw weights look like noise: training changes them only by about **26% (linear)**
  and **22% (MLP)** of the norm of the random initial weights. Since we know the seed, `set_seed(seed)` followed by the
  same `make_model()` rebuilds the exact initial weights; subtracting them leaves only **what the model has learned**:
  smooth colour blobs at fixed positions (blue sky at the top, green grass at the bottom, a blob in the centre where the
  object usually is), and no edges or local patterns reused at different positions. These are the images in the report.

**2. Shifted test images.** The trained models are evaluated (no retraining) on test images shifted by `shift` pixels.
`torch.roll` shifts **circularly** (pixels that leave the image on one side come back on the other): this is exactly the
cyclic shift operator *S* of Q1.1, so the CNN results of Q2.5 can be compared directly with the theory. `dims=3` shifts
to the right (horizontal), `dims=2` down (vertical). `shift_curve` returns the mean and std over the three seeds, for
every shift in `SHIFTS` (dense for small shifts, then up to 32 pixels, half of the image). Check: at shift 0 the
accuracy equals the baseline test accuracy, 29.63%.

**3. Pixel permutation.** `torch.randperm(4096)` draws **one fixed permutation** of the 64 × 64 pixel positions with its
own random generator (seed 123), so the permutation is always the same and does not disturb the training seeds.
`permute_pixels` reorders the pixel positions of every image in the same way (the three colour channels of a pixel move
together), and `make_permuted_loaders` builds loaders whose **training, validation and test** images are all permuted
in the same way. The baseline MLP (same configuration, 50 epochs, seeds 0–2) is trained **from scratch** on the permuted
images. Result: validation 37.43 ± 0.47% against 37.50 ± 0.52%, test 30.30 ± 0.50% against 29.63 ± 0.40%, no `*`: the
permutation does not change anything for the MLP. The first layer computes the sum of (weight × pixel) over all pixels,
and the order of the terms does not matter, so permuting the pixels is equivalent to permuting the weights.

### Q2.5 From MLPs to CNNs (`cnn.py`, `q25_train.py`, `q25_shift.py`, `q25_compare.py`)

**The CNN.** Three blocks of **[3×3 convolution → ReLU → 2×2 max-pooling]** with 16, 32 and 64 channels, then
**global average pooling** and a linear layer to the 10 classes.
* `padding=1` keeps the size of the feature map at each convolution; each max-pooling halves it: 64 → 32 → 16 → 8.
* `padding_mode="circular"`: the border wraps around (indices mod *n*), exactly as in Q1.1. Together with the circular
  shifts of `torch.roll`, this makes the convolutions exactly equivariant to the shifts we test.
* **Global average pooling** (`AdaptiveAvgPool2d(1)`) averages each of the 64 channels over all positions: this is the
  function *g(x)* of Q1.1(b), which is translation invariant.
* **24,234 parameters**, 133 times fewer than the MLP (3,214,346) and 5 times fewer than the linear model (122,890),
  so the condition "comparable to or smaller" is met.

**Running and saving the CNN runs.** `run_cnn(lr, seed, permuted)` is the same as `run_study` of Q2.3: it trains the CNN
with Adam, 50 epochs and no early stopping (the protocol of Q2.3), saves the numbers to `results/q25_cnn_runs.json` and
the model to `checkpoints/`, and skips runs that are already saved. All models are saved because the shift experiment
needs them (about 100 KB each). One epoch takes about 7.7 s on a laptop CPU (about 6.5 minutes per 50-epoch run).

**Choosing the learning rate on the validation set.** "The same protocol" means the same budget (50 epochs), optimizer
(Adam), batch size and seeds, and a learning rate **selected on the validation set**, as in Q2.2; it does not mean the
same learning rate. The MLP needs a very small learning rate (1e-5): each first-layer unit has 12,288 inputs, so small
changes of all its weights add up to a large change of its output. A CNN filter has only 3 × 3 × 3 = 27 inputs, so the
CNN needs larger steps. For Adam on CNNs about 1e-3 is a usual value; we try one step (factor 3) below and above it,
with seed 0. 1e-3 and 3e-3 were tied with seed 0 (57.1%), we must not decide on the test set, and the best value lay at
the upper end of the grid. We therefore
* **(a)** tried one larger learning rate, 1e-2 (seed 0): clearly worse (41.0%), so the optimum lies inside the grid;
* **(b)** reran the two tied values with seeds 1 and 2: **3e-3** has the best mean validation accuracy
  (58.20 ± 1.05% against 55.87 ± 1.10% for 1e-3), so the tie with seed 0 was a coincidence.

**Shifts.** *Prediction from Q1.1:* convolutions with circular padding and ReLU are equivariant to every circular shift,
but a 2×2 max-pooling with stride 2 is equivariant only to even shifts, which it halves. After three poolings, only shifts
that are multiples of 2³ = 8 reach the last 8×8 feature map as an exact circular shift, and global average pooling then
removes it. The accuracy at shifts 8, 16, 24 and 32 must therefore be **exactly** the accuracy without a shift.
The three selected CNNs are loaded from `checkpoints/` (check: their test accuracies must equal the saved ones) and the
shift experiment of Q2.4 is repeated with the same functions. Figure: horizontal (left) and vertical (right) shifts;
grey vertical lines at the multiples of 8. **Check:** a shift of 10 pixels is a shift of 2 followed by a shift of 8,
which does not change the output of the CNN, so shifts that differ by 8 (2 and 10, 6 and 14) must give **identical**
accuracies for every seed.

**Pixel permutation with the CNN.** The selected CNN (lr 3e-3) is trained from scratch on the permuted images of Q2.4
(same permutation, seed 123), seeds 0–2. A 3×3 filter combines neighbouring pixels to detect edges and textures; after
the permutation the nine pixels under a filter come from unrelated places in the image, so we expect the CNN to lose
most of its advantage.

**Comparison** (`q25_compare.py`): parameters, training accuracy after 50 epochs, validation and test accuracy (mean ±
std over seeds 0–2) of the linear model, the MLP and the CNN, and for the MLP and the CNN the accuracies after retraining
on permuted pixels. All three models are trained on the same machine (the linear runs are the ones of Q2.4).

---

## Outputs

| File | Content | Used in |
|---|---|---|
| `results/q21_linear.json`, `figures/q21_linear_curves.png` | linear classifier: all runs, chosen learning rate, curves | Q2.1 |
| `results/q22_search.json` | all runs of the MLP search and the selected configuration | Q2.2 |
| `results/q22_final.json`, `figures/q22_mlp_curves.png` | selected MLP: configuration, results, curves | Q2.2 |
| `results/q23_runs.json` | all 33 runs of the study (numbers, curves, test predictions) | Q2.3 |
| `figures/q23_confusion.png` | confusion matrix of the baseline MLP | Q2.3 |
| `results/q24_linear_runs.json` | the retrained linear model, 3 seeds | Q2.4, Q2.5 |
| `figures/q24_linear_templates.png`, `figures/q24_mlp_units.png` | raw first-layer weights | Q2.4 |
| `figures/q24_linear_templates_delta.png`, `figures/q24_mlp_units_delta.png` | learned change W − W_init | Q2.4 |
| `results/q24_shift_mlp.json`, `figures/q24_shift.png` | MLP under shifts | Q2.4 |
| `results/q24_permutation_mlp.json`, `figures/q24_permuted_example.png` | MLP on permuted pixels | Q2.4 |
| `results/q25_cnn_runs.json` | all CNN runs (learning-rate selection, seeds, permuted pixels) | Q2.5 |
| `results/q25_shift_cnn.json`, `figures/q25_shift.png` | MLP and CNN under shifts | Q2.4, Q2.5 |
| `checkpoints/` | trained models (not submitted) | Q2.4, Q2.5 |
