"""Q4.1, Section 6.1 of the notebook: model selection on the validation set (seed 0).

A small grid around a standard configuration (d = 256, 3 layers, 4 heads). With 32.5k captions and ~4M parameters the main
risk is overfitting, so we search over the dropout rate and the learning rate, changing one at a time from the default
(dropout 0.2, lr 5e-4). Every run has the same budget (at most 30 epochs, patience 5). Selection uses the best validation
loss only; the test set is not touched. Writes part4_outputs/q41_search.json ({"search": [...], "config": ...}).
If this script is not run, the later scripts use the configuration it selected in our GPU run (Tesla T4): BASE with lr 1e-3.
    python q41_search.py          (5 training runs, about 40 minutes on a Tesla T4)
"""
import json
import math

from config import OUT_DIR

BASE = dict(d=256, layers=3, heads=4, dropout=0.2, lr=5e-4, wd=0.05, warmup=2, epochs=30, patience=5)
GRID = [dict(dropout=0.1), dict(dropout=0.2), dict(dropout=0.3),
        dict(lr=3e-4), dict(lr=1e-3)]
SELECTED_IN_OUR_RUN = {**BASE, "lr": 1e-3}        # selected by the search in our GPU run (val. perplexity 11.05)
SEARCH_FILE = OUT_DIR / "q41_search.json"


def load_search():
    """(search results, selected configuration): from q41_search.json, else from an earlier part4_results.json,
    else the configuration selected in our GPU run (with no search results)."""
    if SEARCH_FILE.exists():
        s = json.load(open(SEARCH_FILE))
        return s["search"], s["config"]
    prev = OUT_DIR / "part4_results.json"
    search = json.load(open(prev)).get("search", []) if prev.exists() else []
    if [r["change"] for r in search] == GRID:
        best = min(search, key=lambda r: r["best_val_loss"])
        return search, {**BASE, **best["change"]}
    return [], dict(SELECTED_IN_OUR_RUN)


def main():
    from training import run          # imported here: loads the data only when the search is really run

    search = []
    for change in GRID:
        cfg = {**BASE, **change}
        _, h = run(cfg, seed=0, verbose=False)
        search.append({"change": change, "best_val_loss": h["best_val_loss"],
                       "val_ppl": math.exp(h["best_val_loss"]), "best_epoch": h["best_epoch"],
                       "epochs_run": len(h["train_loss"]), "minutes": h["train_time_s"] / 60})
        print(search[-1])
    best = min(search, key=lambda r: r["best_val_loss"])
    CFG = {**BASE, **best["change"]}
    print("\nselected configuration:", CFG)
    with open(SEARCH_FILE, "w") as f:
        json.dump({"search": search, "config": CFG}, f, indent=1)
    print("saved", SEARCH_FILE)


if __name__ == "__main__":
    main()
