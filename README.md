# Deep Learning 2026-27 course project (IST), Group 29

From image classification to image captioning on COCO-Dominant10-64 (64×64 RGB images, 10 classes, 5 captions each).

**Status:** Part 2, Q2.1 (linear baseline) and Q2.2 (MLP) are done; Q2.3–Q2.5 and Part 3 are in progress.

## Repository layout

| Path | Content |
|---|---|
| `deep-learning.ipynb` | Part 2 code: Q2.1 linear classifier and Q2.2 MLP (search, final runs, figures). |
| `load_data.py`, `data.py`, `train.py`, `metrics.py` | Course skeleton code, **unchanged**. The notebook also rewrites these files with `%%writefile`, so it runs on its own. |
| `requirements.txt` | Python packages. |
| `report/report.tex` | Report (course LaTeX template). |
| `report/figures/` | Figures used in the report, as produced by the notebook. |

Not in the repository (see `.gitignore`): the dataset (`data/`), trained models (`checkpoints/`), and the
`figures/` and `results/` folders that the notebook regenerates.

## How to run

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
jupyter notebook deep-learning.ipynb       # then Kernel > Restart & Run All
# or, without opening Jupyter:
jupyter nbconvert --to notebook --execute --inplace deep-learning.ipynb
```

- The first run downloads the dataset (~80 MB) from Hugging Face into `data/`, so it needs an internet connection.
- Everything runs on the **CPU** (`USE_GPU = False` in Q2.1, Step 2a), as in the runs reported in the report.
  The whole notebook takes about 35 minutes on a laptop CPU.
- Seeds 0, 1 and 2 are used everywhere; with the same seed and hardware, the results are identical.

### What each part of the notebook produces

| Section | Output | Report |
|---|---|---|
| Q2.1, Step 1 | split sizes, class counts, normalization statistics | Q2.1, Data |
| Q2.1, Step 3 | learning-rate table, `figures/q21_linear_curves.png`, test and per-class accuracy | Q2.1 learning-rate table and figure |
| Q2.2, Step 3 | greedy search (stages 1–8), `results/q22_search.json` | Q2.2 search tables and appendix table |
| Q2.2, Step 4 | `figures/q22_mlp_curves.png`, linear vs. MLP comparison, `results/q22_final.json` | Q2.2 figure and comparison table |

## Rules followed

Only `torch`, `torchvision.transforms`, `matplotlib`, `tqdm` and the skeleton code are used (no numpy,
scikit-learn, or pretrained models). Every selection decision is made on the validation set; the test set is
used only for the final numbers.

## Compiling the report

Open `report/report.tex` on Overleaf or compile it locally from inside `report/` (so that `figures/` is found):

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```

The template also expects a `references.bib` file next to `report.tex`.
