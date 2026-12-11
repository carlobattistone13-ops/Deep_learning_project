"""Q4.1, Section 10 of the notebook: comparison with the best RNN captioner of Part 3, on the same GPU.

The RNN is the code of Q3.1 (tokenizer and vocabulary) and Q3.2 (CNN encoder + GRU decoder, training settings), imported
from our Part 3 code and used unchanged:
  10.1 trains the RNN with exactly the settings of q3_2_rnn_captioner/run.py (batch 64, Adam lr 1e-3, at most 20 epochs,
       early stopping with patience 3, gradient clipping at 5) for the seeds 0, 1, 2, or loads checkpoints/q4_rnn_seed<s>.pt;
  10.2 evaluates it with the same metrics as the Transformer (greedy = Part 3's generate_captions; beam search with the beam
       size selected in 9.3, length-normalised), after re-tokenizing the RNN's words with the tokenizer of Section 3, so both
       models are scored against identical references; prints the comparison table and saves q4_rnn_results.json.
The Part 3 code must be found as the folders common/ (with common/models.py) and part3_captioning/ (with captioning/,
q3_1_text_preprocessing/, q3_2_rnn_captioner/), by default in the repository's part3/ folder, or under the folder given by
the environment variable RNN_ROOT. If it is not found, the script stops with a message. Reads part4_results.json (run q41_final.py first).
    python q41_compare_rnn.py
"""
import os
import sys
import json
import math
import time
from pathlib import Path

from config import device, OUT_DIR, CKPT_DIR, WORK_DIR, SEEDS, cfg_id     # first: skeleton import path
import torch
import torch.nn.functional as F

import metrics
from load_data import CLASSES
from data import caption_loaders
from train import train as train_loop, set_seed, count_parameters
from data_prep import data, mean, std, tokenize, V, val_img_loader, test_img_loader
from evaluation import caption_metrics


def main():
    # ---- 10.1 The RNN captioner of Part 3 (Q3.1 + Q3.2) ----
    def find_rnn_root():
        """Folder that contains common/ and part3_captioning/: RNN_ROOT, else the repository's part3/ folder."""
        if "RNN_ROOT" in os.environ:
            return Path(os.environ["RNN_ROOT"])
        if (WORK_DIR / "part3" / "common").is_dir() and (WORK_DIR / "part3" / "part3_captioning").is_dir():
            return WORK_DIR / "part3"
        return WORK_DIR

    RNN_ROOT = find_rnn_root()
    RNN_AVAILABLE = all((RNN_ROOT / sub).is_file()
                                    for sub in ["common/models.py", "part3_captioning/captioning/models.py"])
    if not RNN_AVAILABLE:
        print("Section 10 skipped:",
              f"the Part 3 code was not found (common/models.py and part3_captioning/ under {RNN_ROOT}); "
              "set RNN_ROOT to the folder that contains them")
    else:
        for sub in ["common/models.py", "part3_captioning/captioning/models.py"]:
            if not (RNN_ROOT / sub).is_file():
                raise FileNotFoundError(f"{RNN_ROOT / sub} not found: set RNN_ROOT to the folder with common/ and part3_captioning/")
        sys.path.insert(0, str(RNN_ROOT))

        # Part 3 code, unchanged
        from common.models import make_cnn, Encoder              # the Q2.5 CNN as encoder, as in q3_2_rnn_captioner/run.py
        from part3_captioning.captioning import tokenizer as rnn_tok
        from part3_captioning.captioning.models import Captioner
        from part3_captioning.captioning.losses import caption_loss, average_loss
        from part3_captioning.captioning.evaluate import generate_captions, reference_tokens, ids_to_words

        # ---- Q3.1: vocabulary and encode ----
        rnn_w2i = rnn_tok.build_vocab(rnn_tok.count_words(data["train"]["captions"], min_freq=5))
        rnn_i2w = {i: w for w, i in rnn_w2i.items()}
        RNN_PAD, RNN_BOS, RNN_EOS = rnn_w2i[rnn_tok.PAD], rnn_w2i[rnn_tok.BOS], rnn_w2i[rnn_tok.EOS]
        rnn_encode = lambda cpt: rnn_tok.encode(cpt, rnn_w2i)
        print(f"vocabulary: RNN {len(rnn_w2i)} words | Transformer {V} words")

        # ---- Q3.2: loaders, model, training (settings of q3_2_rnn_captioner/run.py) ----
        rnn_train_loader, rnn_val_loader, rnn_test_loader = caption_loaders(data, rnn_encode, RNN_PAD, 64, mean=mean, std=std)
        RNN_CKPT_DIR = CKPT_DIR                                   # trained models (not submitted), see Section 1

        def run_rnn(seed):
            """Train the Q3.2 RNN captioner with one seed (or load it if this section saved it before)."""
            path = RNN_CKPT_DIR / f"q4_rnn_seed{seed}.pt"
            if path.exists():
                ckpt = torch.load(path, map_location=device)
                model = Captioner(Encoder(make_cnn()), vocab_size=len(rnn_w2i))
                model.load_state_dict(ckpt["model"])
                return model.to(device), ckpt
            set_seed(seed)
            model = Captioner(Encoder(make_cnn()), vocab_size=len(rnn_w2i))
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            val_losses = []

            def val_score_fn(model):
                loss = average_loss(model, rnn_val_loader, RNN_PAD)
                val_losses.append(loss)
                return -loss

            history = train_loop(model, optimizer,
                                 loss_fn=lambda model, batch: caption_loss(model, batch, RNN_PAD),
                                 train_loader=rnn_train_loader, val_score_fn=val_score_fn,
                                 epochs=20, patience=3, grad_clip=5.0, device=device)
            ckpt = {"model": model.state_dict(), "train_losses": history["train_loss"], "val_losses": val_losses,
                    "best_epoch": history["best_epoch"], "seconds": history["seconds"],
                    "device": torch.cuda.get_device_name(0) if device == "cuda" else device}
            torch.save(ckpt, path)
            return model, ckpt

        rnn_models, rnn_ckpts = {}, {}
        for seed in SEEDS:
            print(f"\n========== RNN, seed {seed} ==========")
            rnn_models[seed], rnn_ckpts[seed] = run_rnn(seed)
            c = rnn_ckpts[seed]
            print(f"best epoch {c['best_epoch']} of {len(c['train_losses'])} | {sum(c['seconds']) / len(c['seconds']):.1f} s/epoch | "
                  f"val ppl {math.exp(c['val_losses'][c['best_epoch'] - 1]):.2f} | trained on {c['device']}")
        print(f"\nRNN parameters: {count_parameters(rnn_models[SEEDS[0]]):,}")
    if not RNN_AVAILABLE:
        return

    # ---- 10.2 Evaluation and comparison table ----
    # Transformer captions of Section 9.6 (seed 0, greedy), if the seed-0 model was saved by q41_final.py
    test_hyps = None
    from q41_regularisation import load_selection
    _, _, FINAL_CFG = load_selection()
    path0 = CKPT_DIR / f"q41reg_{cfg_id(FINAL_CFG)}_seed{SEEDS[0]}.pt"
    if path0.exists():
        from regularisation import build_reg
        from decoding import generate
        model0 = build_reg(FINAL_CFG)
        model0.load_state_dict(torch.load(path0, map_location=device))
        test_hyps = generate(model0, test_img_loader)

    if not RNN_AVAILABLE:
        print("Section 10 skipped (see 10.1)")
    else:
        if not (OUT_DIR / "part4_results.json").exists():
            raise FileNotFoundError("part4_outputs/part4_results.json not found: run q41_final.py first")
        BEAM = json.load(open(OUT_DIR / "part4_results.json")).get("beam", 3)      # beam size selected in 9.3
        print("beam size for both models:", BEAM)


        @torch.no_grad()
        def rnn_beam_decode(model, image, beam=3, max_len=20):
            """Beam search for the Part 3 GRU captioner, ranked by log-probability / length (as beam_decode of Section 7)."""
            model.eval()
            hidden = model.decoder.init_hidden_state(model.encoder.features(image[None]))     # (1, 1, H)
            beams, finished = [([RNN_BOS], 0.0, hidden)], []
            for _ in range(max_len):
                tokens = torch.tensor([b[0][-1] for b in beams], device=image.device)          # last token of each beam
                hidden = torch.cat([b[2] for b in beams], dim=1)                               # (1, n_beams, H)
                scores, hidden = model.decoder.step(tokens, hidden)
                logp = F.log_softmax(scores, dim=-1)
                logp[:, RNN_PAD] = logp[:, RNN_BOS] = -float("inf")
                total = torch.tensor([b[1] for b in beams], device=image.device)[:, None] + logp
                top_s, top_i = total.view(-1).topk(2 * beam)
                new = []
                for s, idx in zip(top_s.tolist(), top_i.tolist()):
                    b, w = divmod(idx, logp.size(1))
                    cand = (beams[b][0] + [w], s, hidden[:, b:b + 1])
                    (finished if w == RNN_EOS else new).append(cand)
                    if len(new) == beam:
                        break
                beams = new
                if len(finished) >= beam or not beams:
                    break
            pool = finished or beams
            return max(pool, key=lambda c: c[1] / (len(c[0]) - 1))[0]


        def to_common_tokens(words):
            """RNN words -> tokens of the Section 3 tokenizer (so both models are scored on the same references)."""
            return [t for w in words for t in ([w] if w == rnn_tok.UNK else tokenize(w))]


        def evaluate_rnn(model, ckpt):
            best = ckpt["best_epoch"]
            res = {"params": count_parameters(model), "best_epoch": best, "epochs_run": len(ckpt["train_losses"]),
                   "train_time_min": sum(ckpt["seconds"]) / 60, "sec_per_epoch": sum(ckpt["seconds"]) / len(ckpt["seconds"]),
                   "val_loss": ckpt["val_losses"][best - 1], "val_ppl": math.exp(ckpt["val_losses"][best - 1]),
                   "test_loss": average_loss(model, rnn_test_loader, RNN_PAD), "device": ckpt["device"]}
            res["test_ppl"] = math.exp(res["test_loss"])
            for split, loader in [("validation", val_img_loader), ("test", test_img_loader)]:
                t0 = time.time()
                words = generate_captions(model, loader, rnn_w2i)                   # Part 3 greedy decoding
                res[f"{split}_beam1"] = {**caption_metrics([to_common_tokens(w) for w in words], split),
                                         "decode_s": time.time() - t0,
                                         "bleu4_part3": float(metrics.bleu4(words, reference_tokens(data, split)))}
                t0 = time.time()
                words = [ids_to_words(rnn_beam_decode(model, img.to(device), beam=BEAM)[1:], rnn_w2i, rnn_i2w)
                         for images, _ in loader for img in images]
                res[f"{split}_beam{BEAM}"] = {**caption_metrics([to_common_tokens(w) for w in words], split),
                                         "decode_s": time.time() - t0}
            return res


        rnn_results = {seed: evaluate_rnn(rnn_models[seed], rnn_ckpts[seed]) for seed in SEEDS}
        tr_results = list(json.load(open(OUT_DIR / "part4_results.json"))["results"].values())   # Section 9


        def ms10(vals):
            t = torch.tensor(vals, dtype=torch.float64)
            return f"{t.mean():.2f} ± {t.std():.2f}" if len(vals) > 1 else f"{t.mean():.2f}"

        def col(rs, key, sub=None):
            return [r[key][sub] if sub else r[key] for r in rs]

        rows = [("parameters", "params", None), ("seconds / epoch", "sec_per_epoch", None),
                ("training time (min)", "train_time_min", None), ("best epoch", "best_epoch", None),
                ("validation perplexity", "val_ppl", None), ("test perplexity", "test_ppl", None)]
        rows += [(f"test {b} {m}", f"test_{b}", m) for b in ["beam1", f"beam{BEAM}"]
                 for m in ["bleu4", "class_mention", "avg_len", "distinct_1", "distinct_2", "decode_s"]]

        R = list(rnn_results.values())
        table = {}
        print(f"{'':30s} {'RNN (Q3.2)':>18s} {'Transformer (Q4.1)':>20s}")
        for label, key, sub in rows:
            table[label] = {"rnn": ms10(col(R, key, sub)), "transformer": ms10(col(tr_results, key, sub))}
            print(f"{label:30s} {table[label]['rnn']:>18s} {table[label]['transformer']:>20s}")
        for split in ["validation", "test"]:
            print(f"{split + ' BLEU-4, Part 3 tokenizer':30s} {ms10(col(R, split + '_beam1', 'bleu4_part3')):>18s}")
        print("\ntrained on:  RNN", sorted({r["device"] for r in R}), "| Transformer", json.load(open(OUT_DIR / "part4_results.json")).get("device"))

        with open(OUT_DIR / "q4_rnn_results.json", "w") as f:
            json.dump({"rnn_per_seed": rnn_results, "table": table}, f, indent=1)

        # the same 8 test images as Section 9.6: RNN (seed 0) vs Transformer (seed 0), greedy
        rnn_words = generate_captions(rnn_models[SEEDS[0]], test_img_loader, rnn_w2i)
        for i in range(0, 1000, 125):
            print(f"\n[{CLASSES[int(data['test']['labels'][i])]}] REF: {data['test']['captions'][i][0]}")
            print(f"  RNN        : {' '.join(rnn_words[i])}")
            if test_hyps is not None:                          # Transformer captions of Section 9.6 (seed 0, greedy)
                print(f"  Transformer: {' '.join(test_hyps[i])}")


if __name__ == "__main__":
    main()
