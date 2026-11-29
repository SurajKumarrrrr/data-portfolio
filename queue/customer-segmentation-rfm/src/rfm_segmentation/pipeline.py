"""End-to-end pipeline: generate -> clean -> RFM -> score -> cluster -> profile -> report."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .clustering import fit_kmeans, name_clusters, prepare_features, select_k, stability
from .data import SNAPSHOT_DATE, generate_transactions
from .profiles import segment_profiles
from .rfm import assign_rule_segments, clean_transactions, compute_rfm, score_rfm


@dataclass
class PipelineResult:
    """Everything the report needs."""

    customers: pd.DataFrame
    profiles: pd.DataFrame
    k_table: pd.DataFrame
    metrics: dict[str, float | int] = field(default_factory=dict)


def run_pipeline(n_customers: int = 4000, seed: int = 42, k: int | None = None) -> PipelineResult:
    """Run the full segmentation. ``k=None`` picks k by silhouette (k >= 4)."""
    raw, personas = generate_transactions(n_customers=n_customers, seed=seed)
    tx = clean_transactions(raw)
    rfm = assign_rule_segments(score_rfm(compute_rfm(tx, SNAPSHOT_DATE)))

    x, _ = prepare_features(rfm)
    selection = select_k(x, seed=seed)
    chosen_k = k or selection.best_k
    model = fit_kmeans(x, chosen_k, seed=seed)
    names = name_clusters(rfm, model.labels_)
    rfm["cluster"] = model.labels_
    rfm["segment"] = rfm["cluster"].map(names)

    truth = personas.set_index("customer_id").loc[rfm.index, "persona"]
    rfm["persona"] = truth.to_numpy()
    metrics: dict[str, float | int] = {
        "raw_rows": len(raw),
        "clean_rows": len(tx),
        "dropped_rows": len(raw) - len(tx),
        "customers": len(rfm),
        "total_revenue_eur": round(float(rfm["monetary"].sum()), 2),
        "chosen_k": chosen_k,
        "silhouette": round(float(silhouette_score(x, model.labels_)), 3),
        "stability_ari": round(stability(x, chosen_k), 3),
        "ari_vs_hidden_persona": round(adjusted_rand_score(truth, model.labels_), 3),
        "ari_rules_vs_hidden_persona": round(adjusted_rand_score(truth, rfm["rule_segment"]), 3),
        "ari_kmeans_vs_rules": round(adjusted_rand_score(rfm["rule_segment"], model.labels_), 3),
    }
    return PipelineResult(
        customers=rfm,
        profiles=segment_profiles(rfm),
        k_table=selection.table,
        metrics=metrics,
    )


def write_outputs(result: PipelineResult, out_dir: Path) -> list[Path]:
    """Write CSVs, metrics JSON, charts and a Markdown report."""
    from .report import render_charts, render_markdown

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / "customer_segments.csv",
        out_dir / "segment_profiles.csv",
        out_dir / "k_selection.csv",
        out_dir / "metrics.json",
        out_dir / "report.md",
    ]
    result.customers.to_csv(paths[0])
    result.profiles.to_csv(paths[1])
    result.k_table.round(4).to_csv(paths[2], index=False)
    paths[3].write_text(json.dumps(result.metrics, indent=2))
    paths += render_charts(result, out_dir)
    paths[4].write_text(render_markdown(result))
    return paths
