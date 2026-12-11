# Q3.4(a) — Beam search

Code: `captioning/decoding.py` (`beam_search`), `captioning/evaluate.py` (`generate_captions_beam`), `run.py` here.
Run: `python part3/part3_captioning/q3_4a_beam_search/run.py <seed>`

CNN frozen captioner, test set, mean ± std over seeds 0, 1, 2.

| Beam | Ranking | BLEU-4 | Avg. length | Distinct words | Distinct bigrams |
|---|---|---|---|---|---|
| 1 (= greedy) | — | 12.60 ± 0.80 | 10.75 ± 0.16 | 197 ± 13 | 552 ± 45 |
| 3 | raw | 14.71 ± 0.43 | 10.06 ± 0.13 | 183 ± 6 | 498 ± 12 |
| 3 | normalized | 14.45 ± 0.53 | 10.55 ± 0.11 | 189 ± 6 | 525 ± 8 |
| 5 | raw | 15.04 ± 0.13 | 9.91 ± 0.12 | 177 ± 7 | 461 ± 28 |
| 5 | normalized | 14.78 ± 0.18 | 10.55 ± 0.09 | 184 ± 5 | 490 ± 15 |
