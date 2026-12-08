"""Deterministic synthetic e-commerce interaction log.

The generator plants a low-rank taste structure (users and items live in a shared latent
space, items belong to categories) on top of a long-tail popularity curve. That gives the
models something real to learn while staying fully reproducible offline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EVENT_WEIGHTS: dict[str, float] = {"view": 1.0, "add_to_cart": 3.0, "purchase": 5.0}
CATEGORIES = ["electronics", "books", "home", "fashion", "sports", "toys", "beauty", "grocery"]


@dataclass(frozen=True)
class SyntheticConfig:
    n_users: int = 2000
    n_items: int = 800
    n_latent: int = 8
    mean_events_per_user: float = 40.0
    popularity_exponent: float = 1.1
    taste_strength: float = 3.0
    seed: int = 42


def generate_items(cfg: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Item catalogue with a category and a price."""
    categories = rng.choice(CATEGORIES, size=cfg.n_items)
    price = np.round(rng.lognormal(mean=3.0, sigma=0.8, size=cfg.n_items), 2)
    return pd.DataFrame(
        {"item_id": np.arange(cfg.n_items), "category": categories, "price_eur": price}
    )


def generate_interactions(cfg: SyntheticConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(events, items)``.

    ``events`` has one row per event: user_id, item_id, event_type, timestamp.
    """
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    items = generate_items(cfg, rng)

    # Category-aware latent factors: items of one category share a centroid.
    cat_codes = pd.Categorical(items["category"], categories=CATEGORIES).codes
    centroids = rng.normal(0, 1, size=(len(CATEGORIES), cfg.n_latent))
    item_vecs = centroids[cat_codes] + 0.5 * rng.normal(0, 1, size=(cfg.n_items, cfg.n_latent))
    # Each user is drawn towards 1-2 favourite categories.
    fav = rng.integers(0, len(CATEGORIES), size=(cfg.n_users, 2))
    user_vecs = (
        0.7 * centroids[fav[:, 0]]
        + 0.3 * centroids[fav[:, 1]]
        + 0.5 * rng.normal(0, 1, size=(cfg.n_users, cfg.n_latent))
    )

    # Long-tail popularity prior (Zipf-like) on a random permutation of items.
    ranks = rng.permutation(cfg.n_items) + 1
    log_pop = -cfg.popularity_exponent * np.log(ranks)

    affinity = user_vecs @ item_vecs.T / np.sqrt(cfg.n_latent)
    logits = cfg.taste_strength * affinity + log_pop[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    n_events = rng.poisson(cfg.mean_events_per_user, size=cfg.n_users).clip(min=8)
    start = np.datetime64("2026-01-01T00:00:00")
    horizon_s = 120 * 24 * 3600

    rows_user, rows_item, rows_ts, rows_event = [], [], [], []
    event_types = np.array(list(EVENT_WEIGHTS))
    for u in range(cfg.n_users):
        k = int(n_events[u])
        chosen = rng.choice(cfg.n_items, size=k, p=probs[u])
        ts = np.sort(rng.integers(0, horizon_s, size=k))
        ev = rng.choice(event_types, size=k, p=[0.75, 0.15, 0.10])
        rows_user.append(np.full(k, u))
        rows_item.append(chosen)
        rows_ts.append(ts)
        rows_event.append(ev)

    events = pd.DataFrame(
        {
            "user_id": np.concatenate(rows_user),
            "item_id": np.concatenate(rows_item),
            "event_type": np.concatenate(rows_event),
            "timestamp": start + np.concatenate(rows_ts).astype("timedelta64[s]"),
        }
    )
    return events.sort_values(["timestamp", "user_id"]).reset_index(drop=True), items
