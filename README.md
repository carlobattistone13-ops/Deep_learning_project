# Deep Learning 2026-27 course project (IST), Group 29

**From image classification to image captioning** on COCO-Dominant10-64 (64×64 RGB images, 10 classes, 5 captions per
image).

This repository contains all the code needed to reproduce every table and figure of our report, as Python scripts.
Each part has its own folder and its own README, which explains what each script does, in which order to run the
scripts, how long they take, and which files they produce.

## Repository layout

| Path | Content |
|---|---|
| `load_data.py`, `data.py`, `train.py`, `metrics.py` | Course skeleton code, **unchanged** |
| `requirements.txt` | Python packages |
| `part2/` | Part 2, image classification with MLPs and CNNs (Q2.1–Q2.5): scripts and [README](part2/README.md) |
| `part3/` | Part 3, image captioning with an RNN decoder (Q3.1–Q3.4): scripts and README |
| `part4/` | Part 4 (bonus), Transformer captioner and pretrained models (Q4.1–Q4.2): scripts and README |
| `report/` | Report (LaTeX source and figures) |

Not in the repository and not in the submission: the dataset (`data/`, downloaded automatically on the first run),
trained models (`checkpoints/`), and the folders that the scripts regenerate (`results/`, `figures/`,
`part4_outputs/`).

## Setup

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The first run downloads the dataset (~80 MB) from Hugging Face into `data/`, so it needs an internet connection.
All scripts find the skeleton code in the repository root, and can be run from the repository root
(e.g. `python part2/q21_data.py`) or from their own folder.

| Part | Hardware used for the reported numbers |
|---|---|
| Part 2 | laptop CPU |
| Part 3 | see `part3/README.md` |
| Part 4 | GPU (see `part4/README.md`) |

## Rules followed

* Parts 2 and 3 use only `torch`, `matplotlib`, `tqdm` and the skeleton code: no numpy, scikit-learn,
  `torchvision.models`, Hugging Face `transformers`, pretrained weights or pretrained tokenizers.
* Part 4 additionally uses the ImageNet-pretrained ResNet-18 of `torchvision.models` (Q4.2), as allowed by the
  assignment. The Transformer decoder blocks are written by hand; only `nn.MultiheadAttention` is used.
* Every model selection decision is made on the validation set; the test set is used only for the final numbers.
* Results are reported as mean ± standard deviation over seeds 0, 1 and 2.

## Compiling the report

Open `report/report.tex` on Overleaf or compile it locally from inside `report/` (so that `figures/` is found):

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```
