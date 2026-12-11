# Q3.2 — RNN captioner

Q2.5 CNN encoder (16/32/64 channels, 64-dimensional features) trained jointly with a GRU decoder (embedding 256, hidden 512), Adam 1e-3, batch 64, grad clip 5, early stopping on validation loss (patience 3), greedy decoding. 2,926,129 parameters.

| | mean ± std (seeds 0, 1, 2) |
|---|---|
| best epoch | 4, 4, 4 |
| validation perplexity | 11.67 ± 0.02 |
| validation BLEU-4 | 12.58 ± 0.18 |
| test BLEU-4 | 12.28 ± 0.37 |
| training time | 67 ± 2 s (about 9.5 s/epoch, RTX 2060) |

Figures in `figures/`: `q32_curves_seed*.png` (loss and perplexity), `q32_captions_seed0.png` (8 of the first 12 test images; all 12 captions are printed).
