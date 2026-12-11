# Part 3 — Image captioning with an RNN decoder (Q3.1–Q3.4)

Run every command from the repository root (each script can also be run from its own folder).
The skeleton code and the dataset are found in the repository root; trained models are written to `checkpoints/` and
figures to `figures/` (both in the repository root, not submitted). Seeds: 0, 1, 2.

| Folder | Contents |
|---|---|
| `common/models.py` | `make_cnn` (the Q2.5 CNN), `make_mlp` (the Q2.2 MLP), `Encoder` (a classifier without its last layer); `CNN` is only used by `part4/q41_compare_rnn.py` |
| `part3_captioning/captioning/` | `tokenizer.py` (Q3.1), `models.py` (GRU decoder, captioner), `losses.py`, `decoding.py` (greedy, beam search), `evaluate.py` |
| `part3_captioning/q3_*/` | one folder per question, with the scripts and a README with the results |

Commands, in order:

    python part3/part3_captioning/q3_1_text_preprocessing/run.py
    python part3/part3_captioning/q3_2_rnn_captioner/run.py <seed>
    python part3/part3_captioning/q3_2_rnn_captioner/plot_curves.py <seed>
    python part3/part3_captioning/q3_2_rnn_captioner/bleu.py <seed>
    python part3/part3_captioning/q3_2_rnn_captioner/show_captions.py 0
    python part3/part3_captioning/q3_3a_encoder_comparison/train_classifier.py
    python part3/part3_captioning/q3_3a_encoder_comparison/run.py mlp|cnn joint|frozen <seed>
    python part3/part3_captioning/q3_3a_encoder_comparison/evaluate.py
    python part3/part3_captioning/q3_4a_beam_search/run.py <seed>

* The frozen CNN loads the Q2.5 checkpoints `checkpoints/q25_cnn_lr0.003_seed<s>.pt` (run `part2/q25_train.py` first).
* `train_classifier.py` retrains the Q2.2 MLP with its selected configuration into `checkpoints/q3_3_mlp_classifier_seed<s>.pt`.
* The CNN-joint runs of Q3.3 are the Q3.2 runs: copy `q3_2_rnn_seed<s>.pt` to `q3_3_cnn_joint_seed<s>.pt`
  (or train them with `run.py cnn joint <s>`, which uses the same settings).
* Figures of the report: `figures/q32_curves_seed0.png` and `figures/q32_captions_seed0.png`.

Hardware: NVIDIA RTX 2060 (CUDA). One captioner takes about 70 s (about 9.5 s per epoch); evaluate.py and beam search
take a few minutes. Every script also runs on the CPU (slower).
