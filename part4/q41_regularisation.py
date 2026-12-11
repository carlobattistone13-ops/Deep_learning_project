"""Q4.1, Section 9.1 of the notebook: regularisers, one at a time (seed 0, validation set).

Starting from the configuration of 6.1 (base, every regulariser off), we train base + each regulariser of regularisation.py
with the same budget (at most 30 epochs, patience 5), then base + every regulariser that raised the validation BLEU-4,
together. The configuration with the best validation BLEU-4 (greedy) is selected; differences below ~0.5 BLEU (the
seed-to-seed std) are within noise. Each run is evaluated on the validation set only: perplexity, greedy BLEU-4 / class
mention / diversity, and the train-validation gaps (plain loss on the training subset vs. validation loss; BLEU-4 on 1,000
training images vs. validation), which measure overfitting. The script also prints the train-validation loss gap per epoch
for base and the selected configuration and draws part4_outputs/q41_reg_curves.png.
Every run is saved (q41_reg_results.json, checkpoints/q41reg_*.pt) and not repeated. The selection is written to
part4_outputs/q41_reg_selection.json. If this script is not run, the later scripts use the selection of our GPU run:
flips + label smoothing 0.1 + class loss 0.3.
    python q41_regularisation.py      (6-7 training runs, about 1.5 hours on a Tesla T4)
"""
import json

from config import OUT_DIR
from q41_search import load_search

SELECTION_FILE = OUT_DIR / "q41_reg_selection.json"
_, CFG = load_search()

# the configuration selected in 6.1, with every regulariser off
BASE_REG = {**CFG, "flip": False, "ls": 0.0, "aux": 0.0, "word_drop": 0.0, "img_drop": 0.0}
CHANGES = {"+ flips": {"flip": True},
           "+ label smoothing 0.1": {"ls": 0.1},
           "+ class loss 0.3": {"aux": 0.3},
           "+ word dropout 0.1": {"word_drop": 0.1},
           "+ image-token dropout 0.1": {"img_drop": 0.1}}


def load_selection():
    """(ablation results on validation, name of the selected configuration, its configuration)."""
    if SELECTION_FILE.exists():
        s = json.load(open(SELECTION_FILE))
        return s["ablation"], s["best_name"], s["final_cfg"]
    return {}, "selected in our GPU run", {**BASE_REG, "flip": True, "ls": 0.1, "aux": 0.3}


def main():
    import matplotlib.pyplot as plt
    from regularisation import get_run

    ablation = {}
    ablation["base"] = get_run("base", BASE_REG, 0)[1]
    for name, change in CHANGES.items():
        ablation[name] = get_run(name, {**BASE_REG, **change}, 0)[1]

    base_bleu = ablation["base"]["val"]["val_greedy"]["bleu4"]
    helpful = [n for n in CHANGES if ablation[n]["val"]["val_greedy"]["bleu4"] > base_bleu]
    if len(helpful) > 1:
        combined = dict(BASE_REG)
        for n in helpful:
            combined.update(CHANGES[n])
        ablation["combined (" + ", ".join(n[2:] for n in helpful) + ")"] = get_run("combined", combined, 0)[1]

    print(f"\n{'seed 0, validation':44s} {'val ppl':>8s} {'BLEU-4':>7s} {'Δ':>6s} {'class%':>7s} {'words':>6s} "
          f"{'epoch':>6s} {'loss gap':>9s} {'BLEU gap':>9s} {'s/ep':>6s}")
    for name, r in ablation.items():
        v = r["val"]
        print(f"{name:44s} {v['val_ppl']:8.2f} {v['val_greedy']['bleu4']:7.2f} {v['val_greedy']['bleu4'] - base_bleu:+6.2f} "
              f"{v['val_greedy']['class_mention']:7.1f} {v['val_greedy']['distinct_1']:6d} {v['best_epoch']:6d} "
              f"{v['loss_gap']:9.3f} {v['bleu_gap']:9.2f} {v['sec_per_epoch']:6.1f}")
    best_name = max(ablation, key=lambda n: ablation[n]["val"]["val_greedy"]["bleu4"])
    FINAL_CFG = ablation[best_name]["cfg"]
    print("\nselected on validation BLEU-4:", best_name, "|",
          {k: FINAL_CFG[k] for k in ["flip", "ls", "aux", "word_drop", "img_drop"]})

    # overfitting at the SAME epoch (the gap grows with training, and the selected model stops later)
    if "base" in ablation and best_name in ablation and best_name != "base":
        hb, hs = ablation["base"]["history"], ablation[best_name]["history"]
        print("\ntrain-validation loss gap at the same epoch (seed 0):  epoch | base | selected")
        for e in range(min(len(hb["val_loss"]), len(hs["val_loss"]))):
            print(f"{e + 1:5d} | {hb['val_loss'][e] - hb['train_eval_loss'][e]:.3f} | {hs['val_loss'][e] - hs['train_eval_loss'][e]:.3f}")

        from matplotlib.ticker import MaxNLocator
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        for a, (title, h) in zip(ax, [("base (no regularisation)", hb), ("selected: " + best_name, hs)]):
            ep = range(1, len(h["val_loss"]) + 1)
            a.plot(ep, h["train_eval_loss"], label="training subset (plain loss)")
            a.plot(ep, h["val_loss"], "--", label="validation")
            a.axvline(ablation["base" if h is hb else best_name]["history"]["best_epoch"], color="gray", ls=":", lw=0.8)
            a.set_title(title, fontsize=9); a.set_xlabel("epoch"); a.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax[0].set_ylabel("cross-entropy per token"); ax[0].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(OUT_DIR / "q41_reg_curves.png", dpi=150); plt.close(fig)
        print("saved", OUT_DIR / "q41_reg_curves.png")

    with open(SELECTION_FILE, "w") as f:
        json.dump({"ablation": {n: r["val"] for n, r in ablation.items()}, "best_name": best_name,
                   "final_cfg": FINAL_CFG}, f, indent=1)
    print("saved", SELECTION_FILE)


if __name__ == "__main__":
    main()
