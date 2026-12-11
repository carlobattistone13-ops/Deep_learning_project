"""Q4.2, Section 15 of the notebook: comparison Q4.1 (CNN from scratch) vs. pretrained ResNet-18.

Mean ± std over the seeds of every metric, for the three captioners, all trained on the same GPU with the same data,
vocabulary, decoder, training procedure and metrics; only the image encoder differs.
  * trainable parameters: what the optimizer updates; total parameters also counts the frozen ResNet;
  * seconds / epoch and training time: the computational cost of each variant;
  * perplexity, BLEU-4, class mention, average length and distinct words / bigrams: caption quality, with greedy decoding
    (beam1) and beam search with the beam size of Q4.1.
Reads part4_results.json and q42_results.json; nothing is trained and the dataset is not loaded.
    python q42_compare.py
"""
import json

from config import OUT_DIR, SEEDS, cfg_id
import torch


def ms(vals):
    t = torch.tensor(vals, dtype=torch.float64)
    return f"{t.mean():8.2f} ± {t.std():5.2f}"

def collect(results, key, sub=None):
    return [r[key][sub] if sub else r[key] for r in results]


def main():
    Q41 = json.load(open(OUT_DIR / "part4_results.json"))
    q42 = json.load(open(OUT_DIR / "q42_results.json"))
    BEAM = Q41["beam"]
    FROZEN   = {**Q41["config"], "finetune": False}
    FINETUNE = {**Q41["config"], "finetune": True, "backbone_lr_factor": 0.1}

    runs = {"Q4.1 (CNN, scratch)": list(Q41["results"].values()),
            "Q4.2 frozen ResNet":  [q42[f"frozen | {cfg_id(FROZEN)} | seed {s}"]["results"] for s in SEEDS],
            "Q4.2 fine-tuned":     [q42[f"finetune | {cfg_id(FINETUNE)} | seed {s}"]["results"] for s in SEEDS]}

    rows = [("trainable parameters", "params", None), ("seconds / epoch", "sec_per_epoch", None),
            ("training time (min)", "train_time_min", None), ("best epoch", "best_epoch", None),
            ("validation perplexity", "val_ppl", None), ("test perplexity", "test_ppl", None)]
    rows += [(f"test {b} {m}", f"test_{b}", m) for b in ["beam1", f"beam{BEAM}"]
             for m in ["bleu4", "class_mention", "avg_len", "distinct_1", "distinct_2"]]

    print(f"{'':28s}" + "".join(f"{n:>24s}" for n in runs))
    for label, key, sub in rows:
        print(f"{label:28s}" + "".join(f"{ms(collect(rs, key, sub)):>24s}" for rs in runs.values()))
    print(f"{'total parameters':28s}{'':>24s}" +
          "".join(f"{ms(collect(rs, 'params_total')):>24s}" for rs in list(runs.values())[1:]))


if __name__ == "__main__":
    main()
