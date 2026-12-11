# Part 4 (bonus): Transformer captioner and pretrained models (Q4.1–Q4.2)

**Deep Learning 2026-27, course project, Part 4, Group 29.**

Python scripts that reproduce every table and figure of Part 4 of the report. They contain the code of our Part 4 notebook,
split into separate files; the code is unchanged, except that the figures are saved to files instead of being shown, the
steps are separate scripts which read each other's results from `part4_outputs/`, and the Kaggle/Colab set-up of the notebook
is removed (the scripts run on a local machine).

* **Q4.1:** we replace the RNN decoder of Part 3 with a small **GPT-2-style Transformer decoder** trained from scratch, with
  **causal self-attention** over the caption and **cross-attention to an 8×8 grid of CNN features**. We select the
  regularisers and the beam size on the validation set, compare it with our best RNN captioner (caption metrics, number of
  parameters, training time) and visualise the cross-attention over image regions.
* **Q4.2:** we keep the decoder (and its training recipe and beam size) and replace the CNN encoder with a **ResNet-18
  pretrained on ImageNet**, **frozen** or **fine-tuned** with a 10× smaller learning rate, and compare them with Q4.1.

| Requirement | File |
|---|---|
| Q4.1: small Transformer decoder trained from scratch (tiny GPT-2) | `model.py`, `training.py` |
| Q4.1: causal self-attention over the caption; cross-attention to a grid of CNN features | `model.py` (`DecoderBlock`, `CNNGrid`) |
| Q4.1: only `nn.MultiheadAttention`; decoder blocks written by hand (no `nn.TransformerDecoderLayer`) | `model.py` |
| Q4.1: regularisation against overfitting, selected on the validation set | `regularisation.py`, `q41_regularisation.py` |
| Q4.1: beam size selected on the validation set; caption metrics, parameters, training time (3 seeds) | `q41_final.py` |
| Q4.1: comparison with the best RNN captioner | `q41_compare_rnn.py` |
| Q4.1: attention over image regions for a few generated words | `q41_final.py`, `attention_plot.py` |
| Q4.2: pretrained image encoder giving the same 8×8 grid of image tokens | `q42_model.py` |
| Q4.2: frozen and fine-tuned variants, same decoder and hyper-parameters as Q4.1 | `q42_train.py` |
| Q4.2: comparison with Q4.1 (caption metrics, parameters, training time, 3 seeds) | `q42_compare.py` |
| Q4.2: cross-attention over image regions | `q42_attention.py` |

Part 4 uses `torch`, `matplotlib`, the skeleton code and, for Q4.2 only, the ImageNet-pretrained ResNet-18 of
`torchvision.models`, as allowed by the assignment.

---

## How to run

### 1. Requirements

`pip install torch torchvision matplotlib pyarrow pillow` (`pyarrow` and `pillow` are used by `load_data.py`). Internet is
needed once, to download the dataset (≈ 30 MB) into `data/` and the ResNet-18 weights (≈ 45 MB) into torchvision's cache.

A **GPU is strongly recommended** (CUDA, or Apple-silicon `mps`, chosen automatically). The reported Q4.1 models were trained
on a **Tesla T4** (one run takes about 10 minutes, 32 s per epoch), the Q4.2 models on an **RTX 5070 Laptop GPU** (31 s per
epoch frozen, 70 s fine-tuned), and the RNN in Part 3. On a CPU, training is many times
slower; use `--seeds 0` for a quick test.

### 2. Folder layout

The skeleton code (unchanged) is in the repository root and the scripts are in `part4/`. Everything the scripts produce goes to
folders in the repository root, which are not part of the submission:

```
load_data.py, data.py, train.py, metrics.py   skeleton code (unchanged)
data/                                         dataset cache (downloaded on the first run)
part4_outputs/                                results JSON files and figures
checkpoints/                                  trained models
part4/                                        these scripts
```

Run the scripts from the repository root (`python part4/q41_final.py`) or from `part4/`. To use other folders, set the
environment variables `PART4_DIR` (the folder for `data/`, `part4_outputs/`, `checkpoints/`) or `SKELETON_DIR`.

### 3. Order

| Step | Command | What it does | Time (GPU) |
|---|---|---|---|
| 0 (optional) | `python data_prep.py`, `python model.py`, `python regularisation.py` | checks of the data, the model and the regularised loss | < 1 min each |
| 1 (optional) | `python q41_search.py` | 6.1: dropout and learning rate on validation (5 runs) | ≈ 40 min |
| 2 (optional) | `python q41_regularisation.py` | 9.1: regularisers one at a time, then together (6–7 runs) | ≈ 1.5 h |
| 3 | `python q41_final.py` | 9.2–9.6, 11: 3 seeds, test results with beam 5, figures, attention (`--beam-sweep`: also select the beam size) | ≈ 45 min |
| 4 | `python q41_compare_rnn.py` | 10: RNN of Part 3 (loaded, or trained with the Q3.2 settings), comparison table | ≈ 5 min if loaded |
| 5 (optional) | `python q42_model.py` | Q4.2 checks (image tokens, parameters, loss at initialisation) | < 1 min |
| 6 | `python q42_train.py` | Q4.2: frozen and fine-tuned, 3 seeds each (`--variants frozen --seeds 0` first) | ≈ 2–3 h |
| 7 | `python q42_compare.py` | Q4.2: Q4.1 vs. frozen vs. fine-tuned table | seconds |
| 8 | `python q42_attention.py` | Q4.2 attention maps (`--variant finetune` for the other variant) | < 1 min |

**Our final run** (the numbers in the report) skips the searches and the beam sweep: steps 1 and 2 are not run, so the later
scripts use the selections made earlier on the GPU (Q4.1 configuration: d = 256, 3 layers, 4 heads, dropout 0.2, lr 10⁻³;
regularisers: flips + label smoothing 0.1 + class loss 0.3), and the beam size is fixed to **5** (the size selected on the
validation set in the earlier sweep). Run steps 1 and 2, and `q41_final.py --beam-sweep`, to repeat these selections.
Every training run of steps 2, 3 and 6 is saved (results in `part4_outputs/`, models in `checkpoints/`) as soon as it
finishes and is loaded instead of repeated, so an interrupted script continues where it stopped.
**`q41_final.py` overwrites `part4_results.json` and the Q4.1 figures.**

**RNN models for step 4.** `q41_compare_rnn.py` loads `checkpoints/q4_rnn_seed{0,1,2}.pt` if they exist, and otherwise trains
the RNN with the settings of Q3.2. For the report we used the models trained in Part 3 (`q3_2_rnn_seed{0,1,2}.pt`, saved by
Part 3's `q3_2_rnn_captioner/run.py`), converted to this format (one extra field, the device) with, from the repository root:

```bash
python -c "import torch; [torch.save({**torch.load(f'part3/checkpoints/q3_2_rnn_seed{s}.pt', map_location='cpu'), 'device': 'Part 3 run'}, f'checkpoints/q4_rnn_seed{s}.pt') for s in range(3)]"
```

**Part 3 code for step 4.** `q41_compare_rnn.py` imports the Part 3 code unchanged, as the packages `common` (with
`common/models.py`, the CNN encoder) and `part3_captioning` (with `captioning/`, `q3_1_text_preprocessing/`,
`q3_2_rnn_captioner/`), which are in the repository's `part3/` folder and are found there automatically (the environment
variable `RNN_ROOT` can point to another folder that contains them).

---

## Files

### Shared code (imported by the scripts)

| File | Notebook section | Content |
|---|---|---|
| `config.py` | 1 | paths, skeleton code on the import path, device, `SEEDS`, `cfg_id` |
| `data_prep.py` | 2–4 | dataset, tokenizer and vocabulary, `MAX_LEN = 24`, data loaders |
| `model.py` | 5 | `CNNGrid`, `DecoderBlock`, `TransformerCaptioner` |
| `training.py` | 6 | `loss_fn`, `eval_loss`, `make_optimizer`, `warmup_cosine`, `run` |
| `regularisation.py` | 6.2, 9 | `RegCaptioner`, `LabelledCaptions`, `make_train_loader`, `make_reg_loss`, `build_reg`, `run_reg`, `get_run` |
| `decoding.py` | 7 | `greedy_decode`, `beam_decode`, `generate` |
| `evaluation.py` | 8 | `caption_metrics`, `evaluate` |
| `attention_plot.py` | 11, 16 | `plot_attention` |
| `q42_model.py` | 13–14 | `ResNetGrid`, `PretrainedCaptioner`, `count_all`, `make_optimizer_pre`, `run_pre` |

### Scripts

| File | Notebook section | Writes (in `part4_outputs/`) |
|---|---|---|
| `q41_search.py` | 6.1 | `q41_search.json` |
| `q41_regularisation.py` | 9.1 | `q41_reg_results.json`, `q41_reg_selection.json`, `q41_reg_curves.png` |
| `q41_final.py` | 9.2–9.6, 11 (beam size fixed to 5) | `part4_results.json`, `q41_curves.png`, `q41_examples.png`, `q41_attention.png` |
| `q41_compare_rnn.py` | 10 | `q4_rnn_results.json` |
| `q42_train.py` | 14 | `q42_results.json` |
| `q42_compare.py` | 15 | – (prints the table) |
| `q42_attention.py` | 16 | `q42_attention.png` (frozen) or `q42_attention_finetune.png` |

---

## What the code does

### Data (`data_prep.py`)
* `load_coco_dominant10()` gives the splits `train`, `validation`, `test`: uint8 images `(N, 3, 64, 64)`, labels in `{0, …, 9}`
  and 5 captions per image. The per-channel mean and std are computed **on the training set only**.
* **Tokenizer and vocabulary** (same as Q3.1, so both captioners predict over the same vocabulary): lowercase, punctuation as
  separate tokens, split on whitespace; vocabulary from the training captions only, words seen fewer than 5 times become
  `<unk>`; `<pad>` = 0 (ignored by the loss), `<bos>` = 1, `<eos>` = 2, `<unk>` = 3.
* **Maximum length** `MAX_LEN = 24`: the table of learned position embeddings needs a fixed size; the rare longer captions are
  truncated, keeping `<eos>`.
* **Loaders:** one item per (image, caption) pair (32,500 per epoch), right-padded per mini-batch; one item per image for
  generation. **Teacher forcing:** `input = caption[:, :-1]`, `target = caption[:, 1:]`.

### Model (`model.py`)
```
image ──► CNN ──► 8×8 grid ──► 64 image tokens (B, 64, d) ─────────────────────┐ keys / values
                                                                                ▼
caption ids ──► word emb. + position emb. ──► [ decoder block ] × L ──► LayerNorm ──► Linear ──► logits (B, T, V)
```
* **`CNNGrid`:** three stages [conv 3×3 – BatchNorm – ReLU] × 2 + max-pool (32, 64, 128 channels), 64×64 → 8×8, without global
  average pooling so that the decoder can look at different regions for different words; a 1×1 convolution to `D_MODEL = 256`;
  64 tokens with a learned position embedding per grid cell.
* **`DecoderBlock`, written by hand** around `nn.MultiheadAttention` (4 heads): masked (causal) self-attention over the
  caption, cross-attention from the words to the 64 image tokens, MLP (d → 4d → GELU → d); each sub-layer used as
  `x = x + Dropout(SubLayer(LayerNorm(x)))` (pre-LayerNorm, as in GPT-2). The causal mask stops position *t* from attending
  to later positions, so teacher forcing trains all positions in parallel.
* **`TransformerCaptioner`:** 3 blocks, final LayerNorm, output layer tied to the word embedding, GPT-2 initialisation;
  4.07M parameters. Sanity check: at initialisation the loss is close to ln V.

### Training and regularisation (`training.py`, `regularisation.py`, `q41_search.py`, `q41_regularisation.py`)
* The skeleton's `train()` loop with the token-level cross-entropy (teacher forcing, `<pad>` ignored) and **early stopping
  on the validation loss**; AdamW (β = (0.9, 0.98), weight decay not on biases, norms and position embeddings), linear
  warm-up then cosine decay, gradient clipping at 1.0.
* **Search (6.1):** dropout 0.1 / 0.2 / 0.3 and learning rate 3·10⁻⁴ / 5·10⁻⁴ / 10⁻³, one at a time, seed 0, validation
  loss only.
* **Regularisation (6.2, 9.1):** the model of 6.1 overfits after about 9 epochs. Five regularisers, all acting only during
  training: horizontal flips, label smoothing 0.1, an auxiliary class loss 0.3 (a linear head on the mean of the 64 image
  tokens predicts the image's class), word dropout 0.1 and image-token dropout 0.1. Each one is added to the base
  configuration (seed 0), then all those that raised the validation BLEU-4 together; the best validation BLEU-4 (greedy) is
  selected. `run_reg` also records the plain loss on a fixed subset of the training set, so that the train–validation gap
  measures overfitting.

### Decoding and metrics (`decoding.py`, `evaluation.py`)
* **Greedy decoding** (whole batch; with `return_attn=True` also the cross-attention of the last block for every word) and
  **beam search** with length normalisation (as in Q3.4); `<pad>` and `<bos>` are never generated.
* **Metrics** of `metrics.py`: BLEU-4, class mention accuracy, distinct words and bigrams, average length.

### Final runs, beam size and comparison (`q41_final.py`, `q41_compare_rnn.py`)
* The selected configuration is trained with seeds 0, 1, 2. The **beam size** is 5, the size selected on the validation set
  among 1, 3, 5, 8, 12 (the smallest within 0.2 BLEU of the best mean; `--beam-sweep` repeats this selection). The 3 models
  are evaluated once on the test set with greedy decoding and beam 5.
* **Comparison with the RNN (Section 10):** the Part 3 RNN (CNN encoder + GRU, settings of Q3.2) is trained on the same GPU and
  evaluated with the same metrics, after re-tokenizing its words with the tokenizer above, so both models are scored against
  identical references.
* **Attention maps:** for every generated word, the cross-attention of the last block averaged over the heads, reshaped to
  8×8 and overlaid on the image. Attention shows where information is read from, not what caused the word.

### Q4.2: pretrained encoder (`q42_model.py`, `q42_train.py`, `q42_compare.py`, `q42_attention.py`)
* **`ResNetGrid`:** ResNet-18 with its ImageNet weights, without its pooling and classification layers; our images are
  upsampled to 256×256 so that it gives an 8×8 map (it reduces the resolution 32 times); our standardisation is undone and
  ImageNet's applied; the same head as `CNNGrid` (1×1 convolution 512 → 256, position embedding, LayerNorm).
* **Frozen:** the ResNet is not trained, no gradients flow through it and its BatchNorm layers keep ImageNet's statistics.
  **Fine-tuned:** the ResNet is trained with a 10× smaller learning rate than the decoder, so that the noisy gradients of the
  first epochs do not destroy its pretrained features.
* `PretrainedCaptioner` is the regularised captioner of Q4.1 with this encoder; the decoder configuration, the regularisers
  and the beam size are read from `part4_results.json`, so **only the encoder changes**. `q42_compare.py` prints trainable and
  total parameters, time per epoch, perplexities and the caption metrics of the three captioners.

---

## Outputs (`part4_outputs/`)

* `q41_search.json`, `q41_reg_results.json`, `q41_reg_selection.json`: the searches of 6.1 and 9.1
* `part4_results.json`: final configuration, beam size, device, seeds, searches, beam-size table, per-seed results, histories
* `q4_rnn_results.json`: the RNN of Section 10
* `q42_results.json`: configuration, per-seed results and histories of both pretrained variants
* `q41_reg_curves.png`, `q41_curves.png`, `q41_examples.png`, `q41_attention.png`, `q42_attention.png`: figures

The trained models in `checkpoints/` and the dataset in `data/` are not part of the submission.
