# Q3.3(a) — Encoder comparison

- Encoders: the Q2.5 CNN (`make_cnn`) and the Q2.2 MLP (`make_mlp(2, 256)`).
- Frozen classifiers: `checkpoints/q25_cnn_lr0.003_seed*.pt` are the Part 2 (Q2.5) checkpoints; `train_classifier.py` retrains the Q2.2 MLP (Adam 1e-5, 50 epochs, patience 10, selected on validation accuracy) into `checkpoints/q3_3_mlp_classifier_seed*.pt`.
- `run.py`: trains a captioner; frozen = load the classifier, drop its last layer, `requires_grad=False`, encoder kept in eval mode, only the decoder optimized.
- `evaluate.py`: BLEU-4 and class mention accuracy for all setups.

Greedy decoding, mean ± std over seeds 0, 1, 2:

| Encoder | Training | Params (total / trainable) | Classifier test acc. | Val BLEU-4 | Test BLEU-4 |
|---|---|---|---|---|---|
| MLP | joint | 6,213,009 / 6,213,009 | — | 9.48 ± 0.52 | 8.88 ± 0.41 |
| MLP | frozen | 6,213,009 / 3,001,233 | 30.1 ± 0.5 % | 9.76 ± 0.50 | 8.86 ± 0.72 |
| CNN | joint | 2,926,129 / 2,926,129 | — | 12.58 ± 0.18 | 12.28 ± 0.37 |
| CNN | frozen | 2,926,129 / 2,902,545 | 55.2 ± 0.6 % | 13.21 ± 0.88 | 12.60 ± 0.80 |
