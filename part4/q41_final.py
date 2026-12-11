"""Q4.1, Sections 9.2-9.6 and 11 of the notebook: final runs, beam size, test results, figures, attention.

  9.2 the selected configuration (flips + label smoothing 0.1 + class loss 0.3, see q41_regularisation.py) is trained with
      seeds 0, 1, 2, or loaded if checkpoints/q41reg_1e0d12f9_seed<s>.pt and part4_outputs/q41_reg_results.json exist;
      each model is also evaluated on the validation set, with the train-validation gaps;
  9.3 beam size: fixed to BEAM_FIXED = 5, as in our final run; with --beam-sweep it is selected on the validation set
      instead (every size in 1, 3, 5, 8, 12 with the 3 models; the smallest size within 0.2 BLEU of the best mean
      validation BLEU-4; the test set is not used);
  9.4 the 3 models are evaluated once on the test set, with greedy decoding and the selected beam size; everything is saved
      to part4_outputs/part4_results.json (configuration, beam size, device, seeds, searches, beam table, per-seed results,
      learning histories), which q41_compare_rnn.py and the Q4.2 scripts read;
  9.5 learning curves (plain loss on the training subset and validation loss, perplexities): q41_curves.png;
  9.6 generated captions for 8 test images (seed 0, greedy): q41_examples.png;
  11  cross-attention over image regions (seed 0): q41_attention.png.
GPU kernels are not fully deterministic, so results can differ slightly between reruns.
    python q41_final.py                 (3 training runs of about 10 minutes each on a Tesla T4, plus decoding)
    python q41_final.py --beam-sweep    (also selects the beam size on the validation set: slower)
    python q41_final.py --seeds 0       (quick test)
"""
import argparse
import json
import math
import time

from config import device, OUT_DIR, SEEDS as DEFAULT_SEEDS, cfg_id     # first: skeleton import path
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import metrics
from load_data import CLASSES
from data_prep import data, test_img_loader, val_img_loader
from decoding import generate
from evaluation import caption_metrics, evaluate
from regularisation import get_run, REG, REG_FILE
from attention_plot import plot_attention
from q41_search import load_search
from q41_regularisation import load_selection

BEAM_FIXED = 5                     # beam size used for the test results, the RNN comparison and Q4.2 (our run)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--beam-sweep", action="store_true",
                        help="select the beam size on the validation set (beams 1, 3, 5, 8, 12) instead of using 5")
    args = parser.parse_args()
    SEEDS, RUN_BEAM_SWEEP = args.seeds, args.beam_sweep

    search, _ = load_search()
    ablation, best_name, FINAL_CFG = load_selection()
    print("selected configuration (" + best_name + "):", FINAL_CFG)

    # ---- 9.2 Final runs: the selected configuration with 3 seeds ----
    models, histories = {}, {}
    for seed in SEEDS:
        model, r = get_run("final", FINAL_CFG, seed)
        models[seed], histories[seed] = model, r["history"]
        v = r["val"]
        print(f"seed {seed}: best epoch {v['best_epoch']} of {v['epochs_run']} | {v['sec_per_epoch']:.1f} s/epoch | "
              f"val ppl {v['val_ppl']:.2f} | val BLEU-4 (greedy) {v['val_greedy']['bleu4']:.2f} | "
              f"loss gap {v['loss_gap']:.3f} | BLEU gap {v['bleu_gap']:.2f}")
    model0 = models[SEEDS[0]]

    # ---- 9.3 Beam size: fixed to 5 (our run), or selected on the validation set with --beam-sweep ----
    def ms(vals):                                          # mean ± std over the seeds (also used in 9.4)
        t = torch.tensor(vals, dtype=torch.float64)
        return f"{t.mean():.2f} ± {t.std():.2f}" if len(vals) > 1 else f"{t.mean():.2f}"

    if RUN_BEAM_SWEEP:
        BEAMS = [1, 3, 5, 8, 12]
        TIE = 0.2

        beam_val = {}                                         # (beam, seed) -> validation metrics
        for b in BEAMS:
            for s in SEEDS:
                t0 = time.time()
                beam_val[(b, s)] = {**caption_metrics(generate(models[s], val_img_loader, beam=b), "validation"),
                                    "decode_s": time.time() - t0}

        print(f"VALIDATION (mean ± std over seeds {SEEDS})")
        print(f"{'beam':>5s} {'BLEU-4':>14s} {'class %':>14s} {'avg len':>12s} {'words':>14s} {'bigrams':>14s} {'s / 1000 img':>14s}")
        beam_table = {}
        for b in BEAMS:
            col = lambda k: [beam_val[(b, s)][k] for s in SEEDS]
            beam_table[b] = {k: ms(col(k)) for k in ["bleu4", "class_mention", "avg_len", "distinct_1", "distinct_2", "decode_s"]}
            print(f"{b:5d} " + " ".join(f"{beam_table[b][k]:>14s}" for k in beam_table[b]))

        mean_bleu = {b: sum(beam_val[(b, s)]["bleu4"] for s in SEEDS) / len(SEEDS) for b in BEAMS}
        BEAM = min(b for b in BEAMS if mean_bleu[b] >= max(mean_bleu.values()) - TIE)
        print(f"\nselected beam size: {BEAM} (mean validation BLEU-4 {mean_bleu[BEAM]:.2f}; best {max(mean_bleu.values()):.2f})")
    else:
        BEAM, beam_table = BEAM_FIXED, {}
        print(f"beam sweep skipped: beam size {BEAM} (BEAM_FIXED)")

    # ---- 9.4 Results on the test set (mean ± std over the 3 seeds) ----
    results = {}
    for seed in SEEDS:
        r = REG[f"{cfg_id(FINAL_CFG)}|{seed}"]
        key = f"eval_beams_1_{BEAM}"
        if key not in r:                                   # evaluated once, then saved
            r[key] = evaluate(models[seed], r["history"], beams=(1, BEAM))
            with open(REG_FILE, "w") as f:
                json.dump(REG, f, indent=1)
        results[seed] = r[key]

    with open(OUT_DIR / "part4_results.json", "w") as f:
        json.dump({"config": FINAL_CFG, "beam": BEAM, "device": device, "seeds": SEEDS, "search": search,
                   "regularisation": ablation,
                   "beam_sweep": {str(b): t for b, t in beam_table.items()},
                   "results": results, "histories": histories}, f, indent=1)

    def table(results):
        R = list(results.values())
        rows = [("parameters", [r["params"] for r in R]),
                ("best epoch", [r["best_epoch"] for r in R]),
                ("training time (min)", [r["train_time_min"] for r in R]),
                ("seconds / epoch", [r["sec_per_epoch"] for r in R]),
                ("validation perplexity", [r["val_ppl"] for r in R]),
                ("test perplexity", [r["test_ppl"] for r in R])]
        for key in [k for k in R[0] if k.startswith(("validation_beam", "test_beam"))]:
            for m in ["bleu4", "class_mention", "avg_len", "distinct_1", "distinct_2"]:
                rows.append((f"{key} {m}", [r[key][m] for r in R]))
        for name, vals in rows:
            print(f"{name:35s} {ms(vals)}")

    table(results)
    gaps = [REG[f"{cfg_id(FINAL_CFG)}|{s}"]["val"] for s in SEEDS]
    print(f"\ntrain-validation loss gap {ms([g['loss_gap'] for g in gaps])} | train-validation BLEU-4 gap {ms([g['bleu_gap'] for g in gaps])}"
          f" | validation-test BLEU-4 gap (greedy) {ms([r['validation_beam1']['bleu4'] - r['test_beam1']['bleu4'] for r in results.values()])}")

    # ---- 9.5 Learning curves ----
    from matplotlib.ticker import MaxNLocator
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for seed, h in histories.items():
        ep = range(1, len(h["val_loss"]) + 1)
        l, = ax[0].plot(ep, h["train_eval_loss"], label=f"training subset, seed {seed}")
        ax[0].plot(ep, h["val_loss"], "--", color=l.get_color(), label=f"validation, seed {seed}")
        ax[1].plot(ep, [math.exp(x) for x in h["train_eval_loss"]], color=l.get_color())
        ax[1].plot(ep, [math.exp(x) for x in h["val_loss"]], "--", color=l.get_color())
        for a in ax:
            a.axvline(h["best_epoch"], color=l.get_color(), ls=":", lw=0.8)
    ax[0].set_ylabel("cross-entropy per token"); ax[1].set_ylabel("perplexity")
    for a in ax:
        a.set_xlabel("epoch"); a.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT_DIR / "q41_curves.png", dpi=150); plt.close(fig)
    print("saved", OUT_DIR / "q41_curves.png")

    # ---- 9.6 Generated captions for 8 test images (seed 0, greedy) ----
    test_hyps = generate(model0, test_img_loader)
    idx = list(range(0, 1000, 125))
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    for ax, i in zip(axes.flat, idx):
        hyp, y = test_hyps[i], int(data["test"]["labels"][i])
        ok = metrics.class_mention_accuracy([hyp], [y]) == 1
        ax.imshow(data["test"]["images"][i].permute(1, 2, 0)); ax.axis("off")
        ax.set_title(f"[{CLASSES[y]}] {'✓' if ok else '✗'}\nGEN: {' '.join(hyp)}\nREF: {data['test']['captions'][i][0]}",
                     fontsize=8, loc="left", wrap=True)
    plt.tight_layout(); plt.savefig(OUT_DIR / "q41_examples.png", dpi=150); plt.close(fig)
    print("saved", OUT_DIR / "q41_examples.png")

    # ---- 11. Cross-attention over image regions ----
    plot_attention(model0, [0, 125, 250, 375])


if __name__ == "__main__":
    main()
