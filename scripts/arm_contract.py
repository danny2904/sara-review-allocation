#!/usr/bin/env python3
"""arm_contract.py — matched-config copy and per-arm contract for the estimator arms of SARA.

Borrowed apparatus (HERI, ESWA 2027): every arm is materialised by copying the base configuration and
applying only the overrides its contract declares, so a "backbone-matched" or "same-protocol" arm is
built by the script and not asserted in prose. `materialize_arm` raises if any field outside the arm's
declared scope differs from the base configuration; `design_delta` lists the fields that do differ
between two arms and is the table the supplement prints.

The family of arms is fixed by the tables of the manuscript: the feature-block ablation (Table 5), the
baseline block (Table C.3), the reviewer regimes (Table 6), the alpha interpolation (Table C.4) and the
seed replication (Table E.2). This script runs no experiment: it reads configs/step1_cc.json and writes
numbers/ARM_DESIGN_DELTA.json.

  python3 scripts/arm_contract.py --out numbers/ARM_DESIGN_DELTA.json
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "configs" / "step1_cc.json").read_text(encoding="utf-8"))

# canonical arm, the row the family is read against
REFERENCE = "V_reg_UD"

# fields a contract may touch; anything else must be identical to the base configuration
SCOPEABLE = ("features", "estimator", "target", "ranking", "calibration", "reviewer", "budget", "seed")

ARMS: dict[str, dict] = {
    "V_reg_UD": {
        "label": "V̂ regressor, U+D (reference)",
        "scope": [],
        "set": {},
        "note": "the pre-registered deployable estimator: gradient-boosted regressor on U+D, target ΔL",
    },
    "V_reg_U": {"scope": ["features"], "set": {"features": "U (primary state only)"}},
    "V_reg_D": {"scope": ["features"], "set": {"features": "D (ensemble disagreement only)"}},
    "V_reg_UD_linear": {
        "label": "V̂ linear, U+D",
        "scope": ["estimator"],
        "set": {"estimator": "ridge alpha=1.0 on standardised U+D"},
    },
    "V_clf_UD": {
        "label": "V̂ classifier, U+D",
        "scope": ["estimator", "target"],
        "set": {"estimator": "gradient-boosted classifier on U+D", "target": "sign(ΔL)"},
    },
    "L2D_UD": {
        "label": "L2D, U+D",
        "scope": ["estimator"],
        "set": {"estimator": "two-expert loss-regression baseline"},
    },
    "plugin_calibrated": {
        "label": "Plug-in ΔL̂, calibrated p̂",
        "scope": ["ranking", "calibration"],
        "set": {"ranking": "plug-in ΔL̂ of Proposition 1", "calibration": "temperature on validation"},
    },
    "plugin_ensemble": {
        "label": "Plug-in ΔL̂, ensemble p̄",
        "scope": ["ranking"],
        "set": {"ranking": "plug-in ΔL̂ from the mean member probability"},
    },
    "plugin_platt": {
        "label": "Plug-in ΔL̂, Platt p̂",
        "scope": ["ranking", "calibration"],
        "set": {"ranking": "plug-in ΔL̂ of Proposition 1", "calibration": "Platt on validation"},
    },
    "L_model_calibrated": {
        "label": "L_model(pred), calibrated",
        "scope": ["ranking", "calibration"],
        "set": {"ranking": "expected loss of the deployed decision", "calibration": "temperature on validation"},
    },
    "abs_p_minus_fstar": {
        "label": "|p̂ − f*|",
        "scope": ["ranking"],
        "set": {"ranking": "|p̂ − f*| on the calibrated probability"},
    },
    "ens_entropy": {"scope": ["ranking"], "set": {"ranking": "ensemble entropy"}},
    "ens_margin": {"scope": ["ranking"], "set": {"ranking": "ensemble margin"}},
    "ceiling_udf": {
        "label": "Ceiling (U+D, f)",
        "scope": ["features"],
        "set": {"features": "U+D+f (the annotation fraction enters; a bound, not an operating point)"},
    },
    "consensus_reviewer": {
        "label": "Consensus reviewer",
        "scope": ["reviewer", "target"],
        "set": {"reviewer": "consensus label", "target": "ΔL under the consensus label"},
    },
    "alpha_interpolated": {
        "label": "α-interpolated reviewer",
        "scope": ["reviewer", "target"],
        "set": {"reviewer": "f_α = (1 − α) f + α 1[f ≥ 0.5], α ∈ {0, .25, .5, .75, 1}",
                "target": "ΔL_α"},
    },
    "seed_43": {"scope": ["seed"], "set": {"seed": 43}},
    "seed_44": {"scope": ["seed"], "set": {"seed": 44}},
}

LABELS = {"V_reg_UD": "V̂ regressor, U+D (reference)", "V_reg_U": "V̂ regressor, U only", "V_reg_D": "V̂ regressor, D only", "V_reg_UD_linear": "V̂ linear, U+D", "V_clf_UD": "V̂ classifier, U+D", "L2D_UD": "L2D, U+D", "plugin_calibrated": "Plug-in ΔL̂, calibrated p̂", "plugin_ensemble": "Plug-in ΔL̂, ensemble p̄", "plugin_platt": "Plug-in ΔL̂, Platt p̂", "L_model_calibrated": "L_model(pred), calibrated", "abs_p_minus_fstar": "|p̂ − f*|", "ens_entropy": "Ensemble entropy", "ens_margin": "Ensemble margin", "ceiling_udf": "Ceiling (U+D, f)", "consensus_reviewer": "Consensus reviewer", "alpha_interpolated": "α-interpolated reviewer", "seed_43": "Seed replication, seed 43", "seed_44": "Seed replication, seed 44"}

# the reference arm's own value for the scopeable fields (they are not keys of the base config)
REFERENCE_DEFAULTS = {
    "features": "U+D (the deployable blocks)",
    "estimator": "gradient-boosted regressor (400 iterations, learning rate 0.05, 31 leaves, L2 1.0)",
    "target": "ΔL under the single-draw reviewer",
    "ranking": "rank by the estimator's predicted slot value",
    "calibration": "none (raw model probabilities)",
    "reviewer": "single draw from the item's annotation distribution",
    "budget": "10% of the queue",
    "seed": "42",
}

# the canonical fields every arm inherits unchanged from the base configuration
INHERITED = ("model_name", "max_len", "epochs", "batch_size", "lr", "budgets", "mc_dropout_K",
             "bootstrap_iters", "sample", "mc_seed", "cost_matrix_cc")


class ContractError(AssertionError):
    pass


def materialize_arm(name: str, base: dict | None = None) -> dict:
    """Copy the base configuration and apply this arm's declared overrides."""
    if name not in ARMS:
        raise ContractError(f"unknown arm: {name}")
    cfg = copy.deepcopy(base if base is not None else BASE)
    arm = ARMS[name]
    for k in arm["scope"]:
        if k not in SCOPEABLE:
            raise ContractError(f"{name}: scope names a non-scopeable field {k!r}")
    for k, v in arm["set"].items():
        if k not in arm["scope"]:
            raise ContractError(f"{name}: override {k!r} is outside its declared scope {arm['scope']}")
        cfg[k] = v
    return cfg


def validate_arm(name: str, cfg: dict, base: dict | None = None) -> None:
    """Raise if a field outside this arm's scope differs from the base configuration."""
    base = base if base is not None else BASE
    arm = ARMS[name]
    for k in base:
        if k in arm["scope"]:
            continue
        if cfg.get(k) != base[k]:
            raise ContractError(f"{name}: field {k!r} differs from the base configuration outside scope")
    for k in SCOPEABLE:
        if k in arm["scope"] and cfg.get(k) == base.get(k) and k != "features":
            # an arm that declares a scope field but leaves it at the base value changes nothing
            if k in arm["set"]:
                raise ContractError(f"{name}: declared override {k!r} is a no-op")


def design_delta(a: str, b: str) -> dict:
    """Fields whose value differs between two materialised arms (the design-delta table row)."""
    ca, cb = materialize_arm(a), materialize_arm(b)
    diff = {}
    for k in sorted(set(ca) | set(cb)):
        if ca.get(k) != cb.get(k):
            diff[k] = [ca.get(k), cb.get(k)]
    return diff


def validate_catalogue() -> dict:
    out, errors = {}, []
    for name in ARMS:
        try:
            cfg = materialize_arm(name)
            validate_arm(name, cfg)
            out[name] = {"validated": True, "label": LABELS[name], "scope": ARMS[name]["scope"],
                         "note": ARMS[name].get("note", "")}
        except ContractError as exc:                                   # noqa: PERF203
            errors.append(str(exc))
            out[name] = {"validated": False, "error": str(exc)}
    if errors:
        raise ContractError("; ".join(errors))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "numbers" / "ARM_DESIGN_DELTA.json"))
    args = ap.parse_args()
    catalogue = validate_catalogue()
    report = {
        "stage": "arm-contract-20261222",
        "reference": REFERENCE,
        "base_config": {k: BASE[k] for k in INHERITED},
        "base_keys": sorted(BASE),
        "scopeable": list(SCOPEABLE),
        "arms": catalogue,
        "design_delta_vs_reference": {name: design_delta(REFERENCE, name) for name in ARMS if name != REFERENCE},
        "reference_defaults": REFERENCE_DEFAULTS,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"wrote {out} ({len(ARMS)} arms, all contracts valid)")
    for name, d in report["design_delta_vs_reference"].items():
        print(f"  {name:22s} vs {REFERENCE}: " + ", ".join(sorted(d)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
