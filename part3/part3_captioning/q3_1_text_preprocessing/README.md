# Q3.1 — Text preprocessing

Run: `python part3/part3_captioning/q3_1_text_preprocessing/run.py`

- vocabulary: 2193 tokens (training captions, words seen at least 5 times, plus `<pad>`, `<bos>`, `<eos>`, `<unk>`)
- `<unk>` in the validation captions: 2.41% (1325 of 55027 words)
- caption length (training, tokens): mean 11.1, median 11, min 7, max 53; 95.8% have at most 15 tokens
- histogram: `figures/q31_caption_lengths.png`
