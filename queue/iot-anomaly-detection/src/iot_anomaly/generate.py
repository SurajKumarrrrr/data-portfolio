"""Deterministic synthetic sensor data for a small fleet of CNC machines.

Each machine reports temperature, vibration, hydraulic pressure and spindle speed every
five minutes. Normal behaviour follows a two-shift production schedule (06:00-22:00 on
weekdays, reduced load at weekends). On top of that, four realistic fault patterns are
injected and labelled so detectors can be evaluated:

* ``spike``          - short vibration burst (tool chatter, impact), 1-3 readings
* ``drift``          - slowly rising vibration and temperature (bearing wear), 6-12 h
* ``stuck``          - one sensor freezes at its last value (dead sensor / PLC bug), 2-4 h
* ``pressure_drop``  - hydraulic leak, pressure level drops, 1-2 h

The data is synthetic. It is shaped to look plausible, not calibrated to a real machine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SENSORS: tuple[str, ...] = ("temperature_c", "vibration_mm_s", "pressure_bar", "spindle_rpm")
ANOMALY_TYPES: tuple[str, ...] = ("spike", "drift", "stuck", "pressure_drop")


@dataclass(frozen=True)
class FleetConfig:
    """Parameters for :func:`generate_fleet`."""

    n_machines: int = 6
    days: int = 21
    freq_minutes: int = 5
    start: str = "2026-03-02"  # a Monday
    train_days: int = 7
    train_events_per_machine: int = 1
    test_events_per_machine: int = 4
    seed: int = 42

    @property
    def points_per_day(self) -> int:
        return 24 * 60 // self.freq_minutes


def _load_profile(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Production load in [0, 1]: two shifts on weekdays, light load at night/weekend."""
    hours = index.hour + index.minute / 60
    weekday = index.dayofweek < 5
    on_shift = (hours >= 6) & (hours < 22)
    base = np.where(on_shift, np.where(weekday, 0.85, 0.45), 0.25)
    # smooth ramp-up/down so shift changes are not perfect steps
    smooth = pd.Series(base).rolling(6, min_periods=1, center=True).mean().to_numpy()
    jitter = rng.normal(0, 0.04, len(index))
    return np.clip(smooth + jitter, 0.05, 1.0)


def _normal_signals(index: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Healthy signals for one machine with machine-specific nominal values."""
    n = len(index)
    load = _load_profile(index, rng)
    base_temp = rng.uniform(30, 38)
    nominal_rpm = rng.uniform(5_000, 9_000)
    base_vib = rng.uniform(1.2, 1.8)
    base_pressure = rng.uniform(5.6, 6.4)

    # temperature follows load with thermal inertia (exponential smoothing)
    thermal = pd.Series(load).ewm(span=12).mean().to_numpy()
    return pd.DataFrame(
        {
            "temperature_c": base_temp + 16 * thermal + rng.normal(0, 0.3, n),
            "vibration_mm_s": np.abs(base_vib + 2.0 * load + rng.normal(0, 0.15, n)),
            "pressure_bar": base_pressure - 0.3 * load + rng.normal(0, 0.05, n),
            "spindle_rpm": nominal_rpm * load + rng.normal(0, 25, n),
        },
        index=index,
    )


def _event_length(kind: str, rng: np.random.Generator, ppd: int) -> int:
    per_hour = ppd // 24
    if kind == "spike":
        return int(rng.integers(1, 4))
    if kind == "drift":
        return int(rng.integers(6 * per_hour, 12 * per_hour + 1))
    if kind == "stuck":
        return int(rng.integers(2 * per_hour, 4 * per_hour + 1))
    return int(rng.integers(1 * per_hour, 2 * per_hour + 1))


def _place_events(
    lo: int, hi: int, lengths: list[int], rng: np.random.Generator, gap: int
) -> list[int]:
    """Pick non-overlapping start positions in [lo, hi) with at least ``gap`` points between.

    Returned starts are aligned with ``lengths`` (same order).
    """
    for _ in range(1_000):
        starts = [int(s) for s in rng.integers(lo, hi - max(lengths), len(lengths))]
        spans = sorted(zip(starts, lengths, strict=True))
        if all(s + n + gap <= spans[i + 1][0] for i, (s, n) in enumerate(spans[:-1])):
            return starts
    raise RuntimeError("could not place anomaly events; reduce events per machine")


def _inject(df: pd.DataFrame, kind: str, s: int, length: int, rng: np.random.Generator) -> str:
    """Modify ``df`` in place for one event; returns the affected sensor."""
    e = s + length
    if kind == "spike":
        df.iloc[s:e, df.columns.get_loc("vibration_mm_s")] += rng.uniform(4, 7)
        return "vibration_mm_s"
    if kind == "drift":
        ramp = np.linspace(0, 1, length)
        df.iloc[s:e, df.columns.get_loc("vibration_mm_s")] += 2.5 * ramp
        df.iloc[s:e, df.columns.get_loc("temperature_c")] += 6.0 * ramp
        return "vibration_mm_s"
    if kind == "stuck":
        sensor = str(rng.choice(["temperature_c", "vibration_mm_s", "pressure_bar"]))
        col = df.columns.get_loc(sensor)
        df.iloc[s:e, col] = df.iloc[s - 1, col]
        return sensor
    df.iloc[s:e, df.columns.get_loc("pressure_bar")] -= rng.uniform(0.6, 1.0)
    return "pressure_bar"


def generate_fleet(cfg: FleetConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate sensor readings and the ground-truth event table.

    Returns
    -------
    readings:
        Long table ``timestamp, machine_id, <sensors>, is_anomaly, anomaly_type``.
    events:
        One row per injected fault: ``machine_id, anomaly_type, sensor, start, end, split``
        (``end`` is inclusive).
    """
    cfg = cfg or FleetConfig()
    rng = np.random.default_rng(cfg.seed)
    ppd = cfg.points_per_day
    index = pd.date_range(cfg.start, periods=cfg.days * ppd, freq=f"{cfg.freq_minutes}min")
    train_end = cfg.train_days * ppd

    frames: list[pd.DataFrame] = []
    events: list[dict] = []
    type_cycle = 0
    for m in range(cfg.n_machines):
        machine_id = f"M{m + 1:02d}"
        df = _normal_signals(index, rng)
        labels = np.array([""] * len(df), dtype=object)

        for split, lo, hi, n_ev in (
            ("train", ppd // 2, train_end, cfg.train_events_per_machine),
            ("test", train_end + ppd // 2, len(df), cfg.test_events_per_machine),
        ):
            if n_ev == 0:
                continue
            kinds = [ANOMALY_TYPES[(type_cycle + i) % len(ANOMALY_TYPES)] for i in range(n_ev)]
            type_cycle += n_ev
            rng.shuffle(kinds)
            lengths = [_event_length(k, rng, ppd) for k in kinds]
            starts = _place_events(lo, hi, lengths, rng, gap=ppd // 4)
            for kind, s, length in zip(kinds, starts, lengths, strict=True):
                sensor = _inject(df, kind, s, length, rng)
                labels[s : s + length] = kind
                events.append(
                    {
                        "machine_id": machine_id,
                        "anomaly_type": kind,
                        "sensor": sensor,
                        "start": index[s],
                        "end": index[s + length - 1],
                        "split": split,
                    }
                )

        df = df.reset_index(names="timestamp")
        df.insert(1, "machine_id", machine_id)
        df["anomaly_type"] = labels
        df["is_anomaly"] = df["anomaly_type"] != ""
        frames.append(df)

    readings = pd.concat(frames, ignore_index=True)
    readings[list(SENSORS)] = readings[list(SENSORS)].round(3)
    return readings, pd.DataFrame(events)
