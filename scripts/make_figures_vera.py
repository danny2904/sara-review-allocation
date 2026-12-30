#!/usr/bin/env python3
"""Build the data figures of the VERA manuscript (Figures 2-6) from manuscript/stats.json.

House conventions, copied from the sister manuscripts (CAPRA/selective-parity figures, ViHateEval_EIJ):
  * Okabe-Ito palette (colour-blind safe), Times New Roman to match the manuscript body;
  * rcParams block below (9.5 pt body, no top/right spine, grid alpha 0.25, dpi 300, tight bbox);
  * every figure is written twice, png (for the .docx) and pdf (for the production system);
  * panel titles are prefixed "A —" / "B —" and set flush left;
  * no number is typed by hand: everything is read from stats.json, which build_stats.py assembles
    from the result artefacts, and the closed form of Proposition 1 is evaluated in code.

Usage:  /opt/homebrew/bin/python3.14 scripts/make_figures_vera.py
        (matplotlib + numpy live in the Homebrew python 3.14, not in system python3)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402

HERE = Path(__file__).resolve().parent.parent
STATS = HERE / "manuscript" / "stats.json"
OUT = HERE / "figures"

S = json.loads(STATS.read_text(encoding="utf-8"))
CC, HX = S["cc"], S["hx"]
S1 = S["step1"]["deterministic"]
CC_ROWS = {b: {r["label"]: r for r in CC["rows"][b]["rows"]} for b in CC["rows"]}
HX_ROWS = {r["label"]: r for r in HX["rows"]}
CC_CONS = {r["label"]: r for r in CC["consensus_rows"]}
HX_CONS = {r["label"]: r for r in HX["consensus_rows"]}
CC_CV = CC["dev_cv"]["gains_at_10pct"]
# Gab Hate Corpus — the fifth corpus (C5 pipeline v2); the two-tier figure adds it as panel C when
# numbers/C5_GHC.json is present in stats["rev4"].
C5 = (S.get("rev4") or {}).get("c5_ghc") or {}
C5B10 = (C5.get("budgets") or {}).get("0.10") or {}
GHC_ROWS = ({}
            if not C5B10 else {
                "entropy": {"headroom": 0.0},
                "V̂ reg U+D": {"headroom": C5B10["V_reg_UD"]["headroom_closed_vs_entropy"]},
                "V̂ linear U+D": {"headroom": C5B10["V_reg_UD_linear"]["headroom_closed_vs_entropy"]},
                "Ceiling (U+D, f)": {"headroom": C5B10["ceiling_udf"]["headroom_closed_vs_entropy"]},
                "Oracle": {"headroom": 1.0},
            })

# --- palette and style ------------------------------------------------------------------------------
BLUE, ORANGE, GREEN, GREY, PURPLE, RED = "#0072B2", "#D55E00", "#009E73", "#6E6E6E", "#CC79A7", "#B22222"
SERIES = {"entropy": GREY, "V̂ reg": BLUE, "V̂ linear": GREEN, "ceiling": ORANGE, "oracle": RED}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
                     "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.bbox": "tight", "savefig.dpi": 300})

C_FN, C_FP = 10.0, 2.0            # the reported 5:1 cost matrix (Section 4.1)
FSTAR = C_FP / (C_FN + C_FP)      # f* = 1/6


def save(fig, name: str) -> None:
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote figures/{name}.png/.pdf")


def pct(x, nd=1):
    return f"{100.0 * x:.{nd}f}"


# ------------------------------------------------------------------------------------- Figure 2
def fig_value_function() -> None:
    """The two-sided review value: dL(f) for the two decisions, from the closed form of Proposition 1."""
    f = np.linspace(0, 1, 601)
    dl_keep = f * (C_FN + C_FP) * (f - FSTAR)               # pred = 0
    dl_flag = (1 - f) * (C_FN + C_FP) * (FSTAR - f)         # pred = 1

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(FSTAR, color=RED, ls="--", lw=1.0)
    ax.fill_between(f, dl_keep, 0, where=dl_keep > 0, color=BLUE, alpha=0.12)
    ax.fill_between(f, dl_flag, 0, where=dl_flag > 0, color=GREEN, alpha=0.12)
    ax.plot(f, dl_keep, color=BLUE, lw=1.6, label="review a kept item (model decided 0)")
    ax.plot(f, dl_flag, color=GREEN, lw=1.6, label="review a flagged item (model decided 1)")

    fmin = (1.0 + FSTAR) / 2.0                                   # minimum of the flagged branch
    vmin = (1.0 - fmin) * (C_FN + C_FP) * (FSTAR - fmin)
    for fx, val, col, dy, fmt in ((1.0, float(dl_keep[-1]), BLUE, -1.1, "{:+.1f}"),
                                  (0.0, float(dl_flag[0]), GREEN, 0.5, "{:+.1f}"),
                                  (fmin, vmin, GREEN, 0.5, "{:+.3f}")):
        ax.plot([fx], [val], "o", ms=4.5, color=col, zorder=5)
        if fx == 0.0:
            # the +2.0 label sits at the y axis: offset it right and up so it clears axis and curve
            ax.annotate(fmt.format(val), (fx, val), textcoords="offset points", xytext=(10, 5),
                        ha="left", fontsize=8.5, color=col)
        else:
            ax.annotate(fmt.format(val), (fx, val), textcoords="offset points", xytext=(0, -12 if dy < 0 else 7),
                        ha="center", fontsize=8.5, color=col)
    ax.annotate(f"threshold f* = {FSTAR:.3f}", (FSTAR, ax.get_ylim()[1]),
                textcoords="offset points", xytext=(6, -12), fontsize=8.5, color=RED)
    ax.set_xlabel("annotation fraction f (share of annotators calling the item harmful)")
    ax.set_ylabel("value of one review slot, ΔL")
    ax.set_title("A — the value of a review is two-sided in the annotation fraction", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
    ax.set_xlim(0, 1)
    save(fig, "fig_value_function")


# ------------------------------------------------------------------------------------- Figure 3
def fig_accounting() -> None:
    """Where the value is, and where an entropy-ranked budget goes, on both datasets.

    Stacked vertically rather than side by side: the budget-composition panel needs four categories
    with two bars each, and at half-figure width its category labels collided.
    """
    M1C = ((S.get("rev4") or {}).get("m1") or {}).get("corpora") or {}
    tgt_unb = {"Civil Comments": (M1C.get("cc") or {}).get("test_target") or {},
               "HateXplain": (M1C.get("hx") or {}).get("test_target") or {}}
    ds = [("Civil Comments", CC["pluralistic"], S1["entropy_slot_mix_10"]),
          ("HateXplain", HX["pluralistic"], HX["slot_mix_10"])]
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 5.6), gridspec_kw={"height_ratios": [1, 1.3]})

    ax = axes[0]
    ys = np.arange(len(ds))[::-1]
    for y, (name, pl, _) in zip(ys, ds):
        tg = tgt_unb[name]
        zero = tg.get("share_zero_unbiased", pl["share_zero"])
        neg = tg.get("share_neg_unbiased", pl["share_neg"])
        pos = 1.0 - zero - neg
        ax.barh(y, zero, color=GREY, alpha=0.5, height=0.8)
        ax.barh(y, neg, left=zero, color=ORANGE, alpha=0.9, height=0.8)
        ax.barh(y, pos, left=zero + neg, color=BLUE, alpha=0.9, height=0.8)
        ax.text(zero / 2, y, f"{pct(zero)}%\nno review value", ha="center", va="center", fontsize=8.5)
        ax.text(zero + neg / 2, y, f"{pct(neg)}%\nnegative-value slots", ha="center", va="center",
                fontsize=6.6, color="white")
        if pos < 0.15:
            ax.text(zero + neg + pos / 2, y, f"{pct(pos)}%\n> 0", ha="center", va="center", fontsize=7.0,
                    color="white")
        else:
            ax.text(zero + neg + pos / 2, y, f"{pct(pos)}%\nvalue > 0", ha="center", va="center", fontsize=8.5,
                    color="white")
    ax.set_yticks(ys)
    ax.set_yticklabels([d[0] for d in ds])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("share of test items (%)")
    ax.set_title("A — what one item in the queue is worth", loc="left")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    metrics = [("negative-value\nslots", "share_dL_negative", ORANGE),
               ("high-ambiguity\nslots", "share_high_ambiguity", PURPLE),
               ("model-wrong\nslots", "share_model_wrong", GREY),
               ("positive value\ncaptured", "captured_positive_value", BLUE)]
    xs = np.arange(len(metrics))
    w = 0.34
    for i, (name, _, mix) in enumerate(ds):
        vals = [100.0 * mix[k] for _, k, _ in metrics]
        bars = ax.bar(xs + (i - 0.5) * w, vals, width=w * 0.92,
                      color=[m[2] for m in metrics], alpha=0.9 if i else 0.45,
                      label=name, edgecolor=GREY if i else "none", linewidth=0.4,
                      hatch="//" if i else "")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax.set_ylim(0, 92)
    ax.set_ylabel("% of the budget's slots,\nor of the value available")
    ax.set_title("B — where an entropy-ranked 10% budget goes", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_accounting")


# ------------------------------------------------------------------------------------- Figure 4
def fig_two_tier() -> None:
    """The deployable tier against the annotation-informed ceiling at a 10% budget."""
    panels = [("Civil Comments", CC_ROWS["0.1"]), ("HateXplain", HX_ROWS)]
    if GHC_ROWS:
        panels.append(("Gab Hate Corpus", GHC_ROWS))
    labels = ["entropy", "V̂ reg\n(prereg.)", "V̂ linear", "ceiling\n(annotation)", "oracle"]
    keys_cc = ["entropy", "V̂ reg U+D", "V̂ linear U+D", "Ceiling (U+D, f)", "Oracle"]
    keys_hx = keys_cc
    colors = [SERIES["entropy"], SERIES["V̂ reg"], SERIES["V̂ linear"], SERIES["ceiling"], SERIES["oracle"]]

    if len(panels) == 3:
        fig = plt.figure(figsize=(6.8, 5.4))
        gs = fig.add_gridspec(2, 2)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    for i, (ax, (name, rows)) in enumerate(zip(axes, panels)):
        keys = keys_cc
        vals = [100.0 * (rows[k]["headroom"] or 0.0) for k in keys]
        bars = ax.bar(np.arange(len(keys)), vals, color=colors, alpha=0.85, width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.6, f"{v:.1f}", ha="center", fontsize=8.5)
        dep = 100.0 * rows[keys[1]]["headroom"]
        ceil = 100.0 * rows[keys[3]]["headroom"]
        # the arrow lives in the empty band between the two bar tops, clear of both value labels
        ax.annotate("", xy=(3, ceil - 1.5), xytext=(1, dep + 7.0),
                    arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1, shrinkA=0, shrinkB=0))
        ax.text(2.0, (dep + ceil) / 2 + 9.0, f"two-tier gap\n{ceil - dep:.1f} pts", ha="center",
                fontsize=8.5, color=RED)
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 108)
        ax.set_title(f"{'ABC'[i]} — {name}", loc="left")
    axes[0].set_ylabel("headroom closed at a 10% budget (%)")
    save(fig, "fig_two_tier")


# ------------------------------------------------------------------------------------- Figure 5
def fig_budget_and_auc() -> None:
    """The budget sweep on Civil Comments, and the divergence between ranking quality and slot value."""
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.6), gridspec_kw={"height_ratios": [1, 1.25]})

    # --- Panel A: headroom closed as the budget grows, one line per tier
    ax = axes[0]
    budgets = ["0.05", "0.1", "0.2"]
    xs = [5, 10, 20]
    series = [("entropy (reference)", "entropy", SERIES["entropy"]),
              (r"$\hat{V}$ regressor U+D (pre-registered)", "V̂ reg U+D", SERIES["V̂ reg"]),
              (r"$\hat{V}$ linear U+D (validation-selected)", "V̂ linear U+D", SERIES["V̂ linear"]),
              ("ceiling (U+D, f)", "Ceiling (U+D, f)", SERIES["ceiling"])]
    for lab, key, col in series:
        ys = [100.0 * (CC_ROWS[b][key]["headroom"] or 0.0) for b in budgets]
        ax.plot(xs, ys, "o-", color=col, lw=1.6, ms=4.8, label=lab)
    ax.axhline(100, color=SERIES["oracle"], ls=":", lw=1.1)
    ax.text(5.4, 101.0, "oracle", ha="left", fontsize=8.5, color=SERIES["oracle"])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b}%" for b in xs])
    ax.set_xlim(3.5, 21.5)
    ax.set_ylim(0, 110)
    ax.set_xlabel("review budget (% of the queue)")
    ax.set_ylabel("headroom closed (%)")
    ax.set_title("A — Civil Comments: two tiers as the budget grows", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=8.5)

    # --- Panel B: same signals sorted by AUC, lollipop of the value they buy per slot
    ax = axes[1]
    pts = [("ceiling clf", "V_clf_CEIL"), ("flip prob.", "flip_prob_ceiling"),
           (r"$\hat{V}$ linear U+D", "V_reg_UD_linear"), ("ens. mean p_max", "ens_mean_pmax_low"),
           (r"$\hat{V}$ clf U+D", "V_clf_UD"), ("ambiguity", "ambiguity_ceiling"),
           ("entropy (= margin)", "entropy"), ("MC-dropout", "mc_dropout"),
           (r"$\hat{V}$ reg U+D (pre-registered)", "V_reg_UD")]
    row_for_auc = {"V_clf_CEIL": "Ceiling classifier", "flip_prob_ceiling": "flip_prob (ceiling)",
                   "V_reg_UD_linear": "V̂ linear U+D", "ens_mean_pmax_low": "Ensemble mean p_max (AUC-best)",
                   "V_clf_UD": "V̂ clf U+D", "ambiguity_ceiling": "Ambiguity (ceiling)",
                   "entropy": "entropy", "mc_dropout": "MC-dropout", "V_reg_UD": "V̂ reg U+D"}
    ys = np.arange(len(pts))[::-1]
    for y, (lab, akey) in zip(ys, pts):
        hr = 100.0 * (CC_ROWS["0.1"][row_for_auc[akey]]["headroom"] or 0.0)
        col = BLUE if hr >= 0 else ORANGE
        ax.hlines(y, 0, hr, color=col, lw=1.6)
        ax.plot([hr], [y], "o", ms=6.0, color=col)
        ax.text(hr + (1.8 if hr >= 0 else -1.8), y, f"{hr:+.1f}", va="center",
                ha="left" if hr >= 0 else "right", fontsize=8.5, color=col)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{CC['auc'][akey]:.3f}  {lab}" for lab, akey in pts], fontsize=8.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("headroom closed at a 10% budget (%)")
    _hrs = [100.0 * (CC_ROWS["0.1"][row_for_auc[a]]["headroom"] or 0.0) for _l, a in pts]
    ax.set_xlim(min(_hrs) - 24, max(_hrs) + 16)
    ax.set_title("B — ranking quality is not slot value", loc="left")
    ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.005, "rows sorted by AUC; blue = positive slot value, orange = negative",
             fontsize=8.5, color=GREY)
    save(fig, "fig_budget_and_auc")


# ------------------------------------------------------------------------------------- Figure 6
def fig_reviewer_and_rules() -> None:
    """Reviewer-model sensitivity, and the rules a deployment already has at matched budget."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))

    ax = axes[0]
    groups = [("pluralistic", CC_ROWS["0.1"]["V̂ reg U+D"], CC_ROWS["0.1"]["Ceiling (U+D, f)"], BLUE),
              ("consensus", CC_CONS["V̂ (deployable)"], CC_CONS["Ceiling (U+D, f)"], ORANGE)]
    groups_hx = [("pluralistic", HX_ROWS["V̂ reg U+D"], HX_ROWS["Ceiling (U+D, f)"], BLUE),
                 ("consensus", HX_CONS["V̂ (deployable)"], HX_CONS["Ceiling (U+D, f)"], ORANGE)]
    xs = np.arange(8)
    vals = [100.0 * groups[0][1]["headroom"], 100.0 * groups[0][2]["headroom"],
            100.0 * groups[1][1]["headroom"], 100.0 * groups[1][2]["headroom"],
            100.0 * groups_hx[0][1]["headroom"], 100.0 * groups_hx[0][2]["headroom"],
            100.0 * groups_hx[1][1]["headroom"], 100.0 * groups_hx[1][2]["headroom"]]
    cols = [BLUE, BLUE, ORANGE, ORANGE, BLUE, BLUE, ORANGE, ORANGE]
    alphas = [0.9, 0.45, 0.9, 0.45, 0.9, 0.45, 0.9, 0.45]
    bars = ax.bar(xs, vals, color=cols, width=0.62)
    for b, v, a in zip(bars, vals, alphas):
        b.set_alpha(a)
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["dep.", "ceiling", "dep.", "ceiling", "dep.", "ceiling", "dep.", "ceiling"],
                       fontsize=8.5)
    ax.text(1.5, -12.5, "Civil Comments", ha="center", fontsize=8.5)
    ax.text(5.5, -12.5, "HateXplain", ha="center", fontsize=8.5)
    ax.set_ylabel("headroom closed at 10% (%)")
    ax.set_ylim(-16, 128)
    ax.set_xlabel("tier within reviewer model\n(dep. = deployable, ceiling = annotation-informed)",
                  fontsize=8.5)
    ax.set_title("A — the same signal, two reviewer models", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, alpha=0.9, label="pluralistic reviewer (one draw)"),
                       Patch(color=BLUE, alpha=0.45, label="consensus reviewer")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)

    ax = axes[1]
    order = ["Margin", "MC-dropout", "Ensemble mean p_max (AUC-best)", "V̂ reg U+D", "V̂ linear U+D"]
    # two-line tick labels: on a 3.3 in panel the one-line forms (MC-dropout, ens. mean p_max, V reg)
    # overlap the neighbour tick, so the short labels break at a hyphen or a space (fit from font metric)
    nice = ["margin", "MC-\ndropout", "ens. mean\np_max", r"$\hat{V}$ reg", r"$\hat{V}$ lin"]
    xs = np.arange(len(order))
    w = 0.38
    for i, (rows, name, alpha) in enumerate(((CC_ROWS["0.1"], "Civil Comments", 0.9),
                                             (HX_ROWS, "HateXplain", 0.6))):
        ds, lo, hi = [], [], []
        for k in order:
            r = rows.get(k) or {}
            ds.append(r.get("delta") or 0.0)
            if r.get("ci_low") is None:
                lo.append(0.0)
                hi.append(0.0)
            else:
                lo.append(max(0.0, (r["delta"] or 0) - r["ci_low"]))
                hi.append(max(0.0, r["ci_high"] - (r["delta"] or 0)))
        bars = ax.bar(xs + (i - 0.5) * w, ds, width=w * 0.9, yerr=[lo, hi], capsize=2.5,
                      color=[BLUE if d >= 0 else ORANGE for d in ds], alpha=alpha,
                      error_kw=dict(lw=0.8, ecolor=GREY),
                      edgecolor=GREY if i else "none", linewidth=0.4,
                      hatch="//" if i else "", label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(nice, fontsize=8.0, linespacing=1.0)
    ax.set_ylabel("Δ gain per slot vs entropy [95% CI]")
    ax.set_title("B — the rules a deployment already has, at 10%", loc="left")
    ax.legend(frameon=False, loc="upper right", title="filled = Civil Comments, hatched = HateXplain",
              title_fontsize=8.5)
    ax.set_ylim(-1.35, 1.35)
    save(fig, "fig_reviewer_and_rules")



# ------------------------------------------------------------------------------------- Figure 7 (harmonized v2)
def fig_seed_panel() -> None:
    """The five seeds of each corpus at the 10% budget against their own detectable-effect threshold.

    Source: artifacts/sara_harmonized_v2/harmonized_seed_results.csv and harmonized_summary.json.
    One panel per corpus, ordered by the harmonized verdict (positive first); each panel has its own
    x-scale so that the range of one corpus (HateXplain seed 44 at +4.10) does not flatten the others.
    """
    import csv
    harm_dir = HERE / "artifacts" / "sara_harmonized_v2"
    rows = list(csv.DictReader((harm_dir / "harmonized_seed_results.csv").open(encoding="utf-8")))
    summ = json.loads((harm_dir / "harmonized_summary.json").read_text(encoding="utf-8"))["corpora"]
    order = [("civil_comments", "Civil Comments"), ("measuring_hate_speech", "Measuring Hate Speech"),
             ("wikipedia_detox", "Wikipedia Detox"), ("hatexplain", "HateXplain"),
             ("gab_hate_corpus", "Gab Hate Corpus")]
    fig, axes = plt.subplots(len(order), 1, figsize=(6.6, 7.1))
    fig.subplots_adjust(hspace=0.85)
    handles = None
    for ax, (key, name) in zip(axes, order):
        rs = sorted([r for r in rows if r["corpus"] == key], key=lambda r: int(r["seed"]))
        n = len(rs)
        ys = list(range(n - 1, -1, -1))
        xmax = 0.0
        for y, r in zip(ys, rs):
            dl, det = float(r["delta_10"]), float(r["det_10"])
            deg = r["degenerate"].strip() == "1"
            xmax = max(xmax, dl, det)
            ax.plot([0.0, det], [y, y], color=GREY, lw=4.2, alpha=0.24, solid_capstyle="butt", zorder=1)
            ax.plot([dl], [y], marker="o", ms=6.0, zorder=3,
                    mfc="white" if deg else BLUE, mec=BLUE, mew=1.2)
        sm = summ[key]
        mean_all, sd = float(sm["mean_delta_10"]), float(sm["sd_delta_10"])
        mean_clean = float(sm["mean_delta_non_degenerate"])
        deg_seeds = sm.get("degenerate_seeds") or []
        y_mean = -1.0
        ax.plot([mean_all], [y_mean], marker="D", ms=5.4, color=RED, zorder=4, ls="none")
        if deg_seeds:
            ax.plot([mean_clean], [y_mean], marker="D", ms=4.8, mfc="white", mec=GREY, mew=1.0,
                    zorder=4, ls="none")
        ax.axvline(0.0, color=GREY, lw=0.8, ls="--", zorder=0)
        ax.set_yticks(ys + [y_mean])
        ax.set_yticklabels([r["seed"] for r in rs] + ["mean"], fontsize=8.2)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(y_mean - 0.75, n - 0.35)
        ax.set_xlim(-0.02 * xmax, 1.10 * xmax)
        ax.set_title(name, loc="left", fontsize=9.6, pad=3)
        ax.grid(axis="y", visible=False)
        pos = bool(sm.get("verdict_harmonized_positive"))
        badge = "positive" if pos else "not positive"
        n_clear = sm.get("k_clearing_det")
        n_clean = len(sm.get("non_degenerate_seeds") or [])
        ax.text(1.0, 1.035,
                f"{badge}  |  {n_clear} clear DET  |  {n_clean} clean  |  mean {mean_all:.3f} (SD {sd:.3f})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2,
                color=RED if pos else "#3d3d3d", fontweight="bold")
        if key == "hatexplain":
            top = max(rs, key=lambda r: float(r["delta_10"]))
            ax.annotate("seed 44", (float(top["delta_10"]), ys[rs.index(top)]),
                        textcoords="offset points", xytext=(-6, 7), ha="right",
                        fontsize=7.8, color=GREY)
        if handles is None:
            from matplotlib.lines import Line2D
            handles = [
                Line2D([], [], ls="none", marker="o", ms=5.5, mfc=BLUE, mec=BLUE, label="seed, non-degenerate"),
                Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=BLUE, mew=1.2,
                       label="seed, degenerate"),
                Line2D([], [], lw=4.5, alpha=0.35, color=GREY, label="seed DET (2.8 SD)"),
                Line2D([], [], ls="none", marker="D", ms=5.4, color=RED, label="mean of five seeds"),
                Line2D([], [], ls="none", marker="D", ms=4.8, mfc="white", mec=GREY, mew=1.0,
                       label="mean of non-degenerate seeds (where different)"),
                Line2D([], [], lw=0.8, ls="--", color=GREY, label="zero"),
            ]
    axes[-1].set_xlabel("paired difference against entropy at the 10% budget (gain per slot)")
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=True)
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 1.0))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.0,
               bbox_to_anchor=(0.5, 0.0))
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_seed_panel.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote figures/fig_seed_panel.png/.pdf")


# ------------------------------------------------------------------------------------- Figure 8
def fig_policy_harm() -> None:
    """The two levers of Table 10 on one scale: argmax no review, cost-aware threshold, joint + 10% review."""
    r4 = S["rev4"]
    mp = dict((r4.get("m2_policy") or {}).get("corpora") or {})
    c5p = (r4.get("c5_ghc") or {}).get("policy") or {}
    if c5p.get("policies"):
        mp["ghc"] = c5p
    dev = {c: (S.get(c) or {}).get("dev_cv") or {} for c in ("cc", "hx", "detox", "mhs")}
    dev["ghc"] = (r4.get("c5_ghc") or {}).get("dev_cv") or {}

    def harm(c, pol, rule=None):
        p = mp[c]["policies"][pol]
        if rule is None:
            return p["total_harm_no_review"]
        return p["budgets"]["0.1"]["total_harm"].get(rule)

    def second_rule(c):
        keys = list(mp[c]["policies"].keys())
        return "expected_loss_calibrated" if "expected_loss_calibrated" in keys else "threshold_dev_optimal"

    order = [("cc", "Civil\nComments"), ("hx", "HateXplain"), ("detox", "Wikipedia\nDetox"),
             ("mhs", "Measuring\nHate Speech"), ("ghc", "Gab Hate\nCorpus")]
    vals = []
    for c, _ in order:
        sel = dev[c].get("estimator_of_record") or dev[c].get("selected")
        p2 = second_rule(c)
        a0 = harm(c, "argmax")
        t0 = harm(c, p2)
        j_lin, j_reg = harm(c, p2, "V_linear_ud"), harm(c, p2, "V_reg_ud")
        jt = j_lin if (sel == "linear" and j_lin is not None) else j_reg
        vals.append((a0, t0, jt))

    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    x = np.arange(len(order))
    w = 0.25
    ax.bar(x - w, [v[0] for v in vals], w, color=GREY, label="argmax, no review")
    ax.bar(x, [v[1] for v in vals], w, color=BLUE, label="cost-aware threshold, no review")
    ax.bar(x + w, [v[2] for v in vals], w, color=ORANGE, label="joint, 10% review")
    for i, (a0, t0, jt) in enumerate(vals):
        for dx, h in ((-w, a0), (0.0, t0), (w, jt)):
            ax.text(i + dx, h - 0.02, f"{h:.3f}", ha="center", va="top", rotation=90,
                    fontsize=8.0, color="white")
        ax.annotate("", xy=(i, t0 + 0.012), xytext=(i - w, a0 + 0.012),
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="#40506a", shrinkA=0, shrinkB=0))
        ax.text(i - w / 2, max(a0, t0) + 0.035, f"-{a0 - t0:.3f}", ha="center", fontsize=8.0,
                color="#40506a")
        ax.annotate("", xy=(i + w, jt + 0.012), xytext=(i, t0 + 0.012),
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="#40506a", shrinkA=0, shrinkB=0))
        ax.text(i + w / 2, max(t0, jt) + 0.035, f"-{t0 - jt:.3f}", ha="center", fontsize=8.0,
                color="#40506a")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in order], fontsize=8.8)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("mean total harm per item (lower is better)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=8.2)
    save(fig, "fig_policy_harm")



def main() -> int:
    figures = [fig_value_function, fig_accounting, fig_two_tier, fig_budget_and_auc,
               fig_reviewer_and_rules, fig_seed_panel, fig_policy_harm]
    for fn in figures:
        fn()
    print(f"OK: {len(figures)} figures from {STATS.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
