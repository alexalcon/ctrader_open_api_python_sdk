"""
plot_s01_regimes.py -- S01 regime chart for one day (Component: entry point)

Single-day test of the S01 (EMA trend-following pullback) market regime
classifier. Pipeline:

    chart_kit data (CSV cache) -> M1 EMA/RSI -> HTF level map (as-of)
        -> s01 features (causal) -> classifier -> regions -> chart PNG

Outputs (relative to this file):
    charts/EURUSD_M1_S01_<day>.png       chart with regimes and zones
    output/EURUSD_M1_S01_<day>.csv       per-bar features and labels

Invariants:
    - Read-only against the cTrader Open API; data is shared with the
      m1_data_research cache, so known days run offline.
    - Labels are causal per bar; only the chart's minimum region length
      is a display filter.

Usage:
    python plot_s01_regimes.py              # default day, Wed 2026-11-25
    python plot_s01_regimes.py 2026-11-24   # any other day
    python plot_s01_regimes.py --refresh    # ignore the CSV cache
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

import s01_kit  # noqa: F401  (puts chart_kit on the import path)
from chart_kit import config as kit_config
from chart_kit.data import day_bounds, load_or_download
from chart_kit.indicators import add_m1_indicators
from chart_kit.levels import build_level_map
from s01_kit import config
from s01_kit.chart import day_slice, plot_regimes
from s01_kit.classifier import classify, explain, find_regions
from s01_kit.features import build_features


def print_regions(labels: pd.DataFrame, regions) -> None:
    """Print each region and the mean of its score components."""
    if not regions:
        print("no HIGH / VERY_HIGH S01 regime on this day")
    for region in regions:
        parts = explain(labels, region)
        detail = "  ".join(f"{k} {v:.2f}" for k, v in parts.items())
        print(f"{region.regime:<4} {region.peak_level:<9} "
              f"{region.start:%H:%M}-{region.end:%H:%M}  "
              f"{region.i1 - region.i0 + 1:>4} bars  "
              f"avg {region.mean_score:5.1f}  max {region.peak_score:5.1f}"
              f"\n      {detail}")


def main() -> None:
    """Parse CLI args and run the S01 regime pipeline for one day."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("day", nargs="?", type=date.fromisoformat,
                        default=kit_config.DEFAULT_DAY)
    parser.add_argument("--refresh", action="store_true",
                        help="re-download even if the CSV cache exists")
    args = parser.parse_args()

    frames = load_or_download(args.day, refresh=args.refresh)
    m1 = add_m1_indicators(frames["M1"])
    as_of = pd.Timestamp(day_bounds(args.day)[0]).tz_convert("UTC")
    level_map = build_level_map(frames, m1, as_of)

    features = build_features(m1, frames["H1"], level_map)
    labels = classify(features)
    day_labels = day_slice(labels, args.day)
    regions = find_regions(day_labels)
    print_regions(day_labels, regions)

    stem = f"{kit_config.SYMBOL}_M1_S01_{args.day}"
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    day_slice(features.join(labels.drop(columns="direction")),
              args.day).to_csv(config.OUTPUT_DIR / f"{stem}.csv")

    out_path = config.CHART_DIR / f"{stem}.png"
    n = plot_regimes(m1, day_labels, regions, args.day, level_map,
                     out_path)
    print(f"{n} candles -> {out_path}")


if __name__ == "__main__":
    main()
