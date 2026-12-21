"""End-to-end churn survival analysis: data -> KM/log-rank -> Cox -> AFT -> CLV -> reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from churnsurv import plots
from churnsurv.clv import (
    CLVConfig,
    clv_from_survival,
    conditional_survival_matrix,
    naive_clv,
    segment_clv,
)
from churnsurv.data import GeneratorConfig, generate_customers, true_linear_predictor
from churnsurv.km import kaplan_meier, logrank_test
from churnsurv.models import (
    DURATION,
    EVENT,
    calibration_table,
    encode_features,
    fit_best_parametric,
    fit_cox,
    hazard_ratio_table,
    holdout_concordance,
    ph_assumption,
    train_test_split,
)


def km_by_group(df: pd.DataFrame, col: str) -> dict:
    """KM summary per level plus a log-rank test across levels."""
    groups = {}
    for level, g in df.groupby(col):
        km = kaplan_meier(g[DURATION].to_numpy(), g[EVENT].to_numpy())
        groups[str(level)] = {
            "n": len(g),
            "median_months": round(km.median, 2),
            "survival_12m": round(float(km.survival_at(12.0)[0]), 4),
            "rmst_24m": round(km.rmst(24.0), 2),
            "_km": km,
        }
    lr = logrank_test(df[DURATION].to_numpy(), df[EVENT].to_numpy(), df[col].to_numpy())
    return {"groups": groups, "logrank_chi2": round(lr.statistic, 2), "logrank_p": lr.p_value}


def run(n_customers: int, seed: int, out_dir: Path, data_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_customers(GeneratorConfig(n_customers=n_customers, seed=seed))
    df.to_csv(data_dir / "customers.csv", index=False)

    # 1) Non-parametric view
    km_all = kaplan_meier(df[DURATION].to_numpy(), df[EVENT].to_numpy())
    by_contract = km_by_group(df, "contract")
    by_channel = km_by_group(df, "channel")
    plots.km_curves(
        by_contract["groups"], "Churn survival by contract", out_dir / "km_contract.png"
    )
    plots.km_curves(by_channel["groups"], "Churn survival by channel", out_dir / "km_channel.png")

    # 2) Cox PH on a train split, evaluated on held-out customers
    train, test = train_test_split(df, test_size=0.25, seed=seed)
    cph = fit_cox(train)
    hr = hazard_ratio_table(cph)
    ph = ph_assumption(cph, train)
    calib = calibration_table(cph, test, horizon=12.0)
    c_test = holdout_concordance(cph, test)
    # Ceiling: C-index of the generator's true risk score (only knowable with synthetic data)
    c_oracle = float(concordance_index(test[DURATION], -true_linear_predictor(test), test[EVENT]))
    plots.hazard_ratios(hr, out_dir / "cox_hazard_ratios.png")
    plots.calibration(calib, 12.0, out_dir / "calibration_12m.png")

    # 3) Parametric model for extrapolation (needed for multi-year CLV)
    choice = fit_best_parametric(train)
    aft_pred = choice.model.predict_median(encode_features(test)).to_numpy()
    c_test_aft = float(concordance_index(test[DURATION], aft_pred, test[EVENT]))

    # 4) CLV for currently active customers (conditioned on their tenure)
    cfg = CLVConfig()
    active = df.loc[df[EVENT] == 0].reset_index(drop=True)
    cond = conditional_survival_matrix(
        choice.model, active, active[DURATION].to_numpy(), cfg.horizon_months
    )
    clv_active = clv_from_survival(cond, active["monthly_fee_eur"].to_numpy(), cfg)
    active_out = active.assign(clv_36m_eur=clv_active.round(2))
    active_out.to_csv(out_dir / "active_customer_clv.csv", index=False)

    # 5) New-customer CLV by segment vs naive constant-churn formula
    new = df.copy()
    cond_new = conditional_survival_matrix(
        choice.model, new, np.zeros(len(new)), cfg.horizon_months
    )
    clv_new = clv_from_survival(cond_new, new["monthly_fee_eur"].to_numpy(), cfg)
    monthly_churn = df[EVENT].sum() / df[DURATION].sum()
    clv_naive = naive_clv(new["monthly_fee_eur"].to_numpy(), monthly_churn, cfg)
    seg = segment_clv(new, clv_new, ["contract", "plan"])
    seg["naive_clv_eur"] = (
        segment_clv(new, clv_naive, ["contract", "plan"])
        .set_index(["contract", "plan"])
        .loc[list(zip(seg["contract"], seg["plan"], strict=True)), "mean_clv_eur"]
        .to_numpy()
    )
    seg.to_csv(out_dir / "segment_clv.csv", index=False)

    top_decile = active_out.nlargest(max(1, len(active_out) // 10), "clv_36m_eur")
    metrics = {
        "data": {
            "customers": len(df),
            "churn_events": int(df[EVENT].sum()),
            "censored_share": round(1 - df[EVENT].mean(), 4),
            "synthetic": True,
        },
        "kaplan_meier": {
            "median_months": round(km_all.median, 2),
            "survival_12m": round(float(km_all.survival_at(12.0)[0]), 4),
            "rmst_24m": round(km_all.rmst(24.0), 2),
        },
        "by_contract": _strip(by_contract),
        "by_channel": _strip(by_channel),
        "cox": {
            "train_customers": len(train),
            "test_customers": len(test),
            "c_index_train": round(float(cph.concordance_index_), 4),
            "c_index_test": round(c_test, 4),
            "c_index_test_oracle_true_risk": round(c_oracle, 4),
            "true_hr_inside_95ci": f"{int(hr['true_in_ci'].sum())}/{len(hr)}",
            "ph_violations_p_lt_0.05": [str(c) for c in ph.index[ph["p"] < 0.05]],
            "calibration_12m_mean_abs_error": round(float(calib["abs_error"].mean()), 4),
        },
        "parametric": {
            "aic": {k: round(v, 1) for k, v in choice.aic.items()},
            "selected": choice.name,
            "c_index_test": round(c_test_aft, 4),
        },
        "clv": {
            "horizon_months": cfg.horizon_months,
            "annual_discount_rate": cfg.annual_discount_rate,
            "gross_margin": cfg.gross_margin,
            "active_customers": len(active_out),
            "active_total_clv_eur": round(float(clv_active.sum()), 0),
            "active_mean_clv_eur": round(float(clv_active.mean()), 2),
            "top_decile_share_of_clv": round(
                float(top_decile["clv_36m_eur"].sum() / clv_active.sum()), 4
            ),
            "new_customer_mean_clv_eur": round(float(clv_new.mean()), 2),
            "naive_constant_churn_mean_clv_eur": round(float(clv_naive.mean()), 2),
            "monthly_churn_rate_pooled": round(float(monthly_churn), 4),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    hr.round(4).to_csv(out_dir / "cox_hazard_ratios.csv")
    ph.round(4).to_csv(out_dir / "ph_test.csv")
    calib.round(4).to_csv(out_dir / "calibration_12m.csv", index=False)
    _write_summary(out_dir, metrics, hr, calib, seg)
    return metrics


def _strip(result: dict) -> dict:
    """Remove fitted KM objects before JSON serialisation."""
    return {
        "groups": {k: {kk: vv for kk, vv in v.items() if kk != "_km"}
                   for k, v in result["groups"].items()},
        "logrank_chi2": result["logrank_chi2"],
        "logrank_p": result["logrank_p"],
    }


def _write_summary(
    out_dir: Path, m: dict, hr: pd.DataFrame, calib: pd.DataFrame, seg: pd.DataFrame
) -> None:
    lines = [
        "# Churn survival analysis report (synthetic data)",
        "",
        f"- Customers: {m['data']['customers']}, churn events: {m['data']['churn_events']}, "
        f"censored: {m['data']['censored_share']:.1%}",
        f"- KM median lifetime: {m['kaplan_meier']['median_months']} months, "
        f"12-month survival: {m['kaplan_meier']['survival_12m']:.1%}",
        f"- Cox C-index (test): {m['cox']['c_index_test']}, "
        f"true HR inside 95% CI: {m['cox']['true_hr_inside_95ci']}",
        f"- Selected parametric model: {m['parametric']['selected']}",
        "",
        "## Cox hazard ratios",
        "",
        hr.round(3).to_markdown(),
        "",
        "## Calibration at 12 months (test set, by predicted-risk quintile)",
        "",
        calib.round(3).to_markdown(index=False),
        "",
        "## New-customer 36-month CLV by segment (EUR)",
        "",
        seg.to_markdown(index=False),
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-customers", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    metrics = run(args.n_customers, args.seed, args.out_dir, args.data_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
