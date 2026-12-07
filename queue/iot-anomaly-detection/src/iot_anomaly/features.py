"""Seasonality-aware feature engineering, fitted on a training window only.

Raw sensor values swing with the production schedule (shift start = hotter, louder), so a
naive threshold would fire at every shift change. We first learn, per machine and sensor,
the typical value for each (15-minute slot of the day, weekday/weekend) pair from the
training window and work with the *residual* from that profile. All normalisation
statistics also come from the training window, so the test period never leaks into the
features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .generate import SENSORS

EPS = 1e-6


SLOT_MINUTES = 15


def _slot(ts: pd.Series) -> pd.Series:
    """Seasonal slot key: 15-minute slot of the day (0-95), +96 on weekends.

    Hourly slots were too coarse: temperature ramps up within the first hour of a shift
    and the residual at 06:00/22:00 caused most false alarms.
    """
    per_day = 24 * 60 // SLOT_MINUTES
    slot_of_day = (ts.dt.hour * 60 + ts.dt.minute) // SLOT_MINUTES
    return slot_of_day + per_day * (ts.dt.dayofweek >= 5).astype(int)


@dataclass
class SeasonalBaseline:
    """Per-machine seasonal profile and scale statistics.

    ``short_window`` (in readings) is used for the rolling standard deviation that detects
    frozen sensors; 12 readings = 1 hour at 5-minute sampling.
    """

    sensors: tuple[str, ...] = SENSORS
    short_window: int = 12
    profile_: pd.DataFrame = field(default=None, init=False, repr=False)
    stats_: pd.DataFrame = field(default=None, init=False, repr=False)

    def _residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        keyed = df[["machine_id"]].assign(slot=_slot(df["timestamp"]))
        prof = keyed.merge(self.profile_, on=["machine_id", "slot"], how="left")
        return pd.DataFrame(
            {s: df[s].to_numpy() - prof[s].to_numpy() for s in self.sensors}, index=df.index
        )

    def _raw_parts(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        df = df.sort_values(["machine_id", "timestamp"])
        resid = self._residuals(df)
        g = df.groupby("machine_id")[list(self.sensors)]
        return {
            "resid": resid,
            "diff": g.diff().fillna(0.0),
            "rstd": g.rolling(self.short_window, min_periods=2)
            .std()
            .reset_index(level=0, drop=True)
            .reindex(df.index)
            .bfill(),
        }

    def fit(self, train: pd.DataFrame) -> SeasonalBaseline:
        """Learn seasonal profile and scale statistics from training rows."""
        keyed = train.assign(slot=_slot(train["timestamp"]))
        self.profile_ = (
            keyed.groupby(["machine_id", "slot"])[list(self.sensors)].median().reset_index()
        )
        parts = self._raw_parts(train)
        mids = train.loc[parts["resid"].index, "machine_id"]
        rows = []
        for mid, idx in mids.groupby(mids).groups.items():
            row = {"machine_id": mid}
            for s in self.sensors:
                r = parts["resid"].loc[idx, s]
                row[f"{s}__resid_med"] = r.median()
                row[f"{s}__resid_scale"] = 1.4826 * (r - r.median()).abs().median() + EPS
                d = parts["diff"].loc[idx, s]
                row[f"{s}__diff_scale"] = 1.4826 * d.abs().median() + EPS
                row[f"{s}__rstd_med"] = parts["rstd"].loc[idx, s].median() + EPS
            rows.append(row)
        self.stats_ = pd.DataFrame(rows).set_index("machine_id")
        return self

    def residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Seasonally adjusted residuals (same index as ``df``)."""
        if self.profile_ is None:
            raise RuntimeError("call fit() first")
        return self._residuals(df)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the feature matrix (aligned with ``df.index``).

        Per sensor:

        * ``resid_z``  robust z-score of the seasonal residual (level shifts, drift)
        * ``diff_z``   robust z-score of the first difference (sudden jumps)
        * ``rstd_log`` log ratio of 1 h rolling std to its typical value (frozen sensors -> very
          negative, noisy sensors -> positive)
        """
        if self.stats_ is None:
            raise RuntimeError("call fit() first")
        parts = self._raw_parts(df)
        st = self.stats_.loc[df.loc[parts["resid"].index, "machine_id"]].set_index(
            parts["resid"].index
        )
        feats = {}
        for s in self.sensors:
            feats[f"{s}__resid_z"] = (parts["resid"][s] - st[f"{s}__resid_med"]) / st[
                f"{s}__resid_scale"
            ]
            feats[f"{s}__diff_z"] = parts["diff"][s] / st[f"{s}__diff_scale"]
            feats[f"{s}__rstd_log"] = np.log((parts["rstd"][s] + EPS) / st[f"{s}__rstd_med"])
        out = pd.DataFrame(feats).reindex(df.index)
        return out.clip(-50, 50).fillna(0.0)
