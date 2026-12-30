#!/usr/bin/env python3
"""m9_text_baseline.py — reviewer-2026-12-30, extra baseline: a review-value estimator learned
from the item's TEXT alone (TF-IDF + Ridge), beside entropy and the deployable V_reg(U+D).

For each corpus (cc, detox, mhs, hx, ghc) and seed 42-46, on the same argmax decision and splits
as `m6_baseline_seeds.py`:

  * text features: TF-IDF word 1-2 grams + char_wb 3-5 grams, fitted on the dev split only;
  * `text_dl`: Ridge on the dev slot value dL;
  * `text_plugin`: Ridge on the dev annotation distribution (binary: 1-f and f; HateXplain: the
    three-class p_ann), clipped and renormalised, scored with the closed-form plug-in Delta-L on
    the same test decision;
  * references: entropy, V_reg(U+D) (HistGB, random_state = seed) and the annotation-free
    ensemble plug-in, exactly as m6 produces them.

No model score, no annotation fraction and no label enters the text features at test time; the
annotation distribution enters only as the fit target on dev, as for V_reg.

  python scripts/m9_text_baseline.py --corpora cc,detox,mhs,hx,ghc --out numbers/M9_TEXT_BASELINE.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as d3  # noqa: E402
import m6_baseline_seeds as m6  # noqa: E402
import multiseed_corpus as ms  # noqa: E402
from vera import metrics as mt  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
BUDGETS = ("0.05", "0.1", "0.2")
ALPHA = 1.0


def _read_jsonl_text(path: Path, key: str) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r[key])] = r["text"]
    return out


def corpus_texts(name: str) -> dict:
    """{'dev': [text,...], 'test': [text,...], 'ids': {'dev': [...], 'test': [...]}} in split order."""
    if name == "cc":
        import d3_multiseed_cc as dcc
        d = dcc.load_seed(42)
        out = {"ids": {}}
        for sp in ("dev", "test"):
            txt = _read_jsonl_text(ROOT / "data" / "cc" / f"{sp}.jsonl", "post_id")
            ids = [str(i) for i in d[sp]["ids"]]
            miss = [i for i in ids if i not in txt]
            if miss:
                raise SystemExit(f"cc {sp}: {len(miss)} ids without text")
            out[sp] = [txt[i] for i in ids]
            out["ids"][sp] = ids
        return out
    if name in ("detox", "mhs"):
        c = ms.corpus_data(name)
        out = {"ids": {}}
        for sp in ("dev", "test"):
            items = c["splits"][sp]
            out[sp] = [" ".join(it["tokens"]) for it in items]
            out["ids"][sp] = [str(it["rev_id"]) for it in items]
        return out
    if name == "hx":
        c = ms.corpus_data("hx")
        out = {"ids": {}}
        for sp in ("dev", "test"):
            items = c["splits"][sp]
            out[sp] = [" ".join(it["tokens"]) for it in items]
            out["ids"][sp] = [str(it["post_id"]) for it in items]
        return out
    if name == "ghc":
        import c5_ghc_analysis_v2 as c5
        out = {"ids": {}}
        for sp in ("dev", "test"):
            items = c5.load_items(sp)
            out[sp] = [str(it["text"]) for it in items]
            out["ids"][sp] = [str(it["id"]) for it in items]
        return out
    raise ValueError(name)


def text_matrices(texts: dict) -> tuple:
    vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                            max_features=200000)
    Xw_d = vec_w.fit_transform(texts["dev"])
    Xw_t = vec_w.transform(texts["test"])
    Xc_d = vec_c.fit_transform(texts["dev"])
    Xc_t = vec_c.transform(texts["test"])
    Xd = hstack([Xw_d, Xc_d]).tocsr()
    Xt = hstack([Xw_t, Xc_t]).tocsr()
    meta = {"word_features": int(Xw_d.shape[1]), "char_features": int(Xc_d.shape[1]),
            "n_dev": int(Xd.shape[0]), "n_test": int(Xt.shape[0])}
    return Xd, Xt, meta


def annotation_dist(name: str, seed: int, split: str) -> np.ndarray:
    """Empirical annotation distribution per item: [1-f, f] for binary corpora, p_ann for hx."""
    if name == "cc":
        import d3_multiseed_cc as dcc
        f = dcc.load_seed(seed)[split]["tox"]
        return np.column_stack([1.0 - f, f])
    if name in ("detox", "mhs"):
        blob = json.loads((ms.msdir(name, seed) / f"features_{split}.json").read_text())
        f = np.asarray([r["f"] for r in blob["items"]], dtype=float)
        return np.column_stack([1.0 - f, f])
    if name == "hx":
        blob = json.loads((ms.msdir("hx", seed) / f"features_{split}.json").read_text())
        return np.asarray([r["p_ann"] for r in blob["items"]], dtype=float)
    if name == "ghc":
        import c5_ghc_analysis_v2 as c5
        if seed == 42:
            arts = c5.load_members()
        else:
            base = ROOT / "results" / "ghc_harmonized_v2" / f"seed{seed}"
            arts = {s: json.loads((base / f"member_{s}.json").read_text()) for s in c5.ALL_SHORTS}
        rows, _ = c5.build_features(c5.load_items(split), arts, split)
        f = np.asarray([r["f"] for r in rows], dtype=float)
        return np.column_stack([1.0 - f, f])
    raise ValueError(name)


def check_ids(name: str, seed: int, texts: dict) -> None:
    """The text order must equal the feature-row order of that seed (m6 loader)."""
    if name == "cc":
        import d3_multiseed_cc as dcc
        d = dcc.load_seed(seed)
        for sp in ("dev", "test"):
            if [str(i) for i in d[sp]["ids"]] != texts["ids"][sp]:
                raise SystemExit(f"cc seed{seed} {sp}: text ids misaligned with features")
        return
    if name in ("detox", "mhs"):
        for sp in ("dev", "test"):
            blob = json.loads((ms.msdir(name, seed) / f"features_{sp}.json").read_text())
            if [str(r["rev_id"]) for r in blob["items"]] != texts["ids"][sp]:
                raise SystemExit(f"{name} seed{seed} {sp}: text ids misaligned with features")
        return
    if name == "hx":
        for sp in ("dev", "test"):
            blob = json.loads((ms.msdir("hx", seed) / f"features_{sp}.json").read_text())
            if [str(r["post_id"]) for r in blob["items"]] != texts["ids"][sp]:
                raise SystemExit(f"hx seed{seed} {sp}: text ids misaligned with features")
        return
    if name == "ghc":
        return  # c5.build_features reads the same jsonl rows in order


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(a, b).statistic
    return float(r)


def run(name: str) -> dict:
    t0 = time.time()
    texts = corpus_texts(name)
    print(f"[{name}] tfidf on n_dev={len(texts['dev'])} n_test={len(texts['test'])} ...", flush=True)
    Xd, Xt, meta = text_matrices(texts)
    print(f"[{name}] tfidf done {Xd.shape}/{Xt.shape} in {time.time() - t0:.0f}s", flush=True)
    per_seed = {}
    for seed in SEEDS:
        check_ids(name, seed, texts)
        dev, test, kind = m6.load_corpus(name, seed)
        sig = m6.signals(dev, test, seed, kind)
        y, lm = test["y"], test["loss_model"]
        n = len(y)
        base = float(lm.mean())
        # text -> dL
        r_dl = Ridge(alpha=ALPHA).fit(Xd, dev["y"])
        text_dl = r_dl.predict(Xt)
        # text -> annotation distribution -> plug-in Delta-L
        q_dev = annotation_dist(name, seed, "dev")
        q_te = annotation_dist(name, seed, "test")
        q_hat = np.column_stack([Ridge(alpha=ALPHA).fit(Xd, q_dev[:, k]).predict(Xt)
                                 for k in range(q_dev.shape[1])])
        q_hat = np.clip(q_hat, 0.0, None)
        q_hat = q_hat / np.clip(q_hat.sum(axis=1, keepdims=True), 1e-9, None)
        text_plugin = d3.plugin_delta(q_hat, test["pred"], test["cost"])
        sig["text_dl"] = text_dl
        sig["text_plugin"] = text_plugin
        blk = {"n": int(n), "mean_dL": float(y.mean()), "base_harm_no_review": base,
               "text_dl_spearman_test": _spearman(text_dl, y),
               "text_f_spearman_test": _spearman(q_hat[:, -1], q_te[:, -1])
               if q_te.shape[1] == 2 else _spearman(q_hat[:, 2], q_te[:, 2]),
               "n_text_features": int(Xd.shape[1]), "budgets": {}}
        for b in BUDGETS:
            k = mt.budget_items(n, float(b))
            ent = float(y[np.argsort(-sig["entropy"], kind="stable")[:k]].mean())
            e = {"entropy": {"gain": ent, "total_harm": base - k / n * ent}}
            for sn in ("V_reg_ud", "plugin_ens", "text_dl", "text_plugin"):
                g = float(y[np.argsort(-sig[sn], kind="stable")[:k]].mean())
                e[sn] = {"gain": g, "total_harm": base - k / n * g, "diff_vs_entropy": g - ent}
            e["oracle"] = {"gain": float(np.sort(y)[::-1][:k].mean())}
            blk["budgets"][b] = e
        per_seed[str(seed)] = blk
        e10 = blk["budgets"]["0.1"]
        print(f"[{name} seed {seed}] b=0.1 V_reg {e10['V_reg_ud']['gain']:+.3f} "
              f"text_dl {e10['text_dl']['gain']:+.3f} text_plug {e10['text_plugin']['gain']:+.3f} "
              f"entropy {e10['entropy']['gain']:+.3f} | rho_dl {blk['text_dl_spearman_test']:.3f}",
              flush=True)
    summary = {}
    for b in BUDGETS:
        summary[b] = {}
        for sn in ("entropy", "V_reg_ud", "plugin_ens", "text_dl", "text_plugin", "oracle"):
            vals = [per_seed[str(s)]["budgets"][b][sn]["gain"] for s in SEEDS]
            dlt = [per_seed[str(s)]["budgets"][b][sn].get("diff_vs_entropy") for s in SEEDS]
            abs_h = [per_seed[str(s)]["budgets"][b][sn]["total_harm"] for s in SEEDS
                     if sn != "oracle"]
            summary[b][sn] = {"gain_mean": float(np.mean(vals)), "gain_sd": float(np.std(vals, ddof=1)),
                              "n_positive_vs_entropy": int(sum(1 for x in dlt if x is not None and x > 0)),
                              "diff_vs_entropy_mean": float(np.mean(dlt)) if all(x is not None for x in dlt) else None,
                              "total_harm_mean": float(np.mean(abs_h)) if abs_h else None,
                              "total_harm_sd": float(np.std(abs_h, ddof=1)) if abs_h else None}
    summary["spearman"] = {
        "text_dl_test_mean": float(np.mean([per_seed[str(s)]["text_dl_spearman_test"] for s in SEEDS])),
        "text_f_test_mean": float(np.mean([per_seed[str(s)]["text_f_spearman_test"] for s in SEEDS])),
    }
    return {"seeds": list(SEEDS),
            "n_text_features": int(meta["word_features"] + meta["char_features"]),
            "text_meta": meta, "per_seed": per_seed, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M9_TEXT_BASELINE.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx,ghc")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args()
    global SEEDS
    SEEDS = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    rep = {"stage": "reviewer-2026-12-30-extra-baseline-text-tfidf", "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",") if c.strip()]:
        print(f"[{name}] start", flush=True)
        rep["corpora"][name] = run(name)
        print(f"[{name}] done", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
