"""Two figures for VERA's appendix, both drawn from manuscript/stats.json.

fig_budget_curve.png  harm removed against the review budget, both corpora, against the oracle ceiling
fig_auc_census.png    area under the ROC curve per candidate signal, with the shuffled control

Run with the interpreter that has matplotlib: /opt/homebrew/bin/python3.14 scripts/make_appendix_figs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS = os.path.join(ROOT, "manuscript", "stats.json")
OUT = os.path.join(ROOT, "figures")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.5)


def main():
    d = json.load(open(STATS, encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)

    # ---------------------------------------------------------------- budget curve
    # Read from the budget block (5, 10, 20%), never from the cost-ratio sweep.
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    xs = [5, 10, 20]
    for corpus, label, colour, mk in (("hx", "HateXplain", "#2e75b6", "o"),
                                      ("cc", "Civil Comments", "#c55a11", "s")):
        cells = [d["curve"][corpus][b] for b in ("0.05", "0.1", "0.2")]
        delta = [c["delta"] for c in cells]
        err_lo = [max(0.0, c["delta"] - c["ci_low"]) for c in cells]
        err_hi = [max(0.0, c["ci_high"] - c["delta"]) for c in cells]
        axes[0].errorbar(xs, delta, yerr=[err_lo, err_hi], marker=mk, ms=3.6, lw=1.2,
                         capsize=2.4, color=colour, label=label)
        axes[1].plot(xs, [100.0 * c["headroom"] for c in cells], marker=mk, ms=3.4, lw=1.2,
                     color=colour, label=label)
    axes[0].axhline(0, color="k", lw=0.7)
    axes[0].set_ylabel("Δ gain per slot vs entropy [95% CI]", fontsize=8, labelpad=3)
    axes[1].set_ylabel("gap to the oracle closed, %", fontsize=8)
    for ax in axes:
        ax.set_xlabel("review budget, % of the queue", fontsize=8)
        ax.set_xticks(xs)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.subplots_adjust(left=0.155)          # room for the full y label, which bbox_inches="tight" then keeps whole
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_budget_curve.{ext}"), dpi=300, bbox_inches="tight",
                    pad_inches=0.06)
    plt.close(fig)

    # ---------------------------------------------------------------- AUC census
    aucs = ((d.get("step0") or {}).get("killtest") or {}).get("aucs") or {}
    if not aucs:
        aucs = d["hx"].get("auc") or {}
    items = sorted(aucs.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ys = range(len(items))
    ax.barh(list(ys), [v for _, v in items], color="#2e75b6", alpha=0.85, height=0.62)
    ax.set_yticks(list(ys))
    names = {"vera_instability": "attribution instability"}
    ax.set_yticklabels([names.get(k, k.replace("_", " ")) for k, _ in items], fontsize=7.5)
    shuffled = d["hx"].get("shuffled_auc") or 0.5
    ax.axvline(shuffled, color="0.35", lw=0.9, ls=(0, (4, 3)))
    ax.text(shuffled + 0.007, len(items) - 0.4, f"shuffled {shuffled:.3f}", fontsize=7.5, color="0.35",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_xlabel("area under the ROC curve", fontsize=8.5)
    ax.set_xlim(min(0.5, min(v for _, v in items) - 0.02), max(v for _, v in items) + 0.03)
    style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_auc_census.{ext}"), dpi=300, bbox_inches="tight",
                    pad_inches=0.03)
    plt.close(fig)
    print("wrote", os.path.join(OUT, "fig_budget_curve.png"))
    print("wrote", os.path.join(OUT, "fig_auc_census.png"))


if __name__ == "__main__":
    main()
