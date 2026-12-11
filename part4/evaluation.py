"""Section 8 of the notebook: evaluation metrics.

The functions of metrics.py take captions as lists of tokens; the references are tokenized with our own tokenizer.
  * BLEU-4 (corpus level, 0-100); class mention accuracy (% of captions naming the class or a synonym);
    diversity (distinct words and bigrams over all generated captions); average length.
  * evaluate(model, history, beams): parameters (the class head of the auxiliary loss is not counted), training time,
    validation and test perplexity, and the caption metrics on the validation and test sets for every beam size.
"""
import math
import time

import config                     # first: puts the skeleton code on the import path
import metrics
from data_prep import data, tokenize, test_loader, val_img_loader, test_img_loader
from train import count_parameters
from training import eval_loss
from decoding import generate


REFS = {s: [[tokenize(c) for c in caps] for caps in data[s]["captions"]] for s in ["validation", "test"]}

def caption_metrics(hyps, split):
    return {"bleu4": float(metrics.bleu4(hyps, REFS[split])),
            "class_mention": 100 * float(metrics.class_mention_accuracy(hyps, data[split]["labels"])),
            "distinct_1": int(metrics.distinct_ngrams(hyps, 1)),
            "distinct_2": int(metrics.distinct_ngrams(hyps, 2)),
            "avg_len": sum(len(h) for h in hyps) / len(hyps)}

def evaluate(model, history, beams=(1,)):
    # the class head of the auxiliary loss (Section 6.2) is used only in training: not counted
    n_cls = count_parameters(model.cls_head) if getattr(model, "cls_head", None) is not None else 0
    res = {"params": count_parameters(model) - n_cls, "params_encoder": count_parameters(model.encoder),
           "best_epoch": history["best_epoch"], "epochs_run": len(history["train_loss"]),
           "train_time_min": history["train_time_s"] / 60,
           "sec_per_epoch": history["train_time_s"] / len(history["train_loss"]),
           "val_loss": history["best_val_loss"], "val_ppl": math.exp(history["best_val_loss"]),
           "test_loss": eval_loss(model, test_loader)}
    res["test_ppl"] = math.exp(res["test_loss"])
    for k in beams:
        for split, loader in [("validation", val_img_loader), ("test", test_img_loader)]:
            t0 = time.time()
            hyps = generate(model, loader, beam=k)
            res[f"{split}_beam{k}"] = {**caption_metrics(hyps, split), "decode_s": time.time() - t0}
    return res
