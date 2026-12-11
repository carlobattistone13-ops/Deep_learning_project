# Q3.3(b) — Class mention accuracy

No new code or training. The numbers come from the Q3.3(a) scripts:

- classification accuracy: Part 2 (CNN, Q2.5) and `q3_3a_encoder_comparison/train_classifier.py` (MLP)
- class mention accuracy and BLEU-4: `q3_3a_encoder_comparison/evaluate.py`

Test set, mean ± std over 3 seeds, greedy decoding, `CLASS_SYNONYMS` not extended.

| Encoder | Training | Classifier test acc. | Class mention | Test BLEU-4 |
|---|---|---|---|---|
| MLP | joint | — | 0.28 ± 0.02 | 8.88 ± 0.41 |
| MLP | frozen | 30.1 ± 0.5 % | 0.28 ± 0.00 | 8.86 ± 0.72 |
| CNN | joint | — | 0.45 ± 0.02 | 12.28 ± 0.37 |
| CNN | frozen | 55.2 ± 0.6 % | 0.53 ± 0.01 | 12.60 ± 0.80 |
