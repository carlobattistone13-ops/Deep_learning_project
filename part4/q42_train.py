"""Q4.2, Section 14 of the notebook: training runs of the two pretrained variants.

* The decoder configuration (width, layers, heads, dropout, learning rate, weight decay, schedule, patience), the
  regularisers and the beam size are read from the results of Q4.1 (part4_results.json), so only the encoder changes;
  they are not tuned again.
* run_and_evaluate(name, cfg, seed) trains and evaluates one variant with one seed (validation and test, greedy decoding
  and the beam size of Q4.1), saves the results to part4_outputs/q42_results.json and the model to checkpoints/ after every
  run, and skips runs that are already saved (with the same configuration: the key contains cfg_id(cfg)).
* evaluate is the function of Q4.1: its params counts the trainable parameters; we add params_total, which also counts the
  frozen ResNet.
First run: start with the frozen variant and seed 0 to check that everything works and to measure the time per epoch, then
add the other seeds and the fine-tuned variant (saved runs are not repeated). If fine-tuning stops with "CUDA out of
memory", the 256x256 images and batch size 128 do not fit in the GPU memory with gradients through the ResNet.
    python q42_train.py --variants frozen --seeds 0
    python q42_train.py                               (both variants, seeds 0 1 2)
"""
import argparse
import json

from config import OUT_DIR, CKPT_DIR, SEEDS, cfg_id     # first: skeleton import path
import torch

from evaluation import evaluate
from q42_model import run_pre, count_all

Q42_FILE = OUT_DIR / "q42_results.json"
q42 = json.load(open(Q42_FILE)) if Q42_FILE.exists() else {}

def run_and_evaluate(name, cfg, seed):
    """Train + evaluate one variant with one seed; saved after every run, skipped if already saved."""
    key = f"{name} | {cfg_id(cfg)} | seed {seed}"
    if key not in q42:
        model, h = run_pre(cfg, seed)
        res = evaluate(model, h, beams=(1, BEAM))          # Q4.1's evaluate: params = TRAINABLE parameters
        res["params_total"] = count_all(model) - (count_all(model.cls_head) if model.cls_head is not None else 0)
        q42[key] = {"config": cfg, "seed": seed, "results": res, "history": h}
        with open(Q42_FILE, "w") as f:
            json.dump(q42, f, indent=1)
        torch.save(model.state_dict(), CKPT_DIR / f"q42_{name}_{cfg_id(cfg)}_seed{seed}.pt")
    return q42[key]


# the decoder configuration selected in Q4.1, so that ONLY the encoder changes
Q41 = json.load(open(OUT_DIR / "part4_results.json"))
Q41_CFG = Q41["config"]                               # includes the regularisers of 9.1
BEAM = Q41["beam"]                                    # beam size selected in 9.3
FROZEN   = {**Q41_CFG, "finetune": False}
FINETUNE = {**Q41_CFG, "finetune": True, "backbone_lr_factor": 0.1}
VARIANTS = {"frozen": FROZEN, "finetune": FINETUNE}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    print("Q4.1 configuration:", Q41_CFG, "| beam size", BEAM)
    print("Q4.1 was run on:", Q41["device"], "| seeds:", Q41["seeds"])

    for name in args.variants:
        cfg = VARIANTS[name]
        for seed in args.seeds:
            print(f"\n========== {name}, seed {seed} ==========")
            r = run_and_evaluate(name, cfg, seed)["results"]
            print(f"best epoch {r['best_epoch']} | {r['sec_per_epoch']:.1f} s/epoch | val ppl {r['val_ppl']:.2f} | "
                  f"test BLEU-4 (greedy) {r['test_beam1']['bleu4']:.2f} | class mention {r['test_beam1']['class_mention']:.1f}%")


if __name__ == "__main__":
    main()
