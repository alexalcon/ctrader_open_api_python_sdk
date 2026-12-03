"""
plot_single_day.py -- EURUSD M1 day chart (Component: entry point)

Prototype for the November 2026 daily-chart series. Runs the chart_kit
pipeline for one day:

    data -> M1 indicators -> HTF level map (D1/H4/H1) -> chart PNG

Outputs (relative to this file):
    data/EURUSD_<TF>_<day>.csv    bars per timeframe (re-used if present)
    charts/EURUSD_M1_<day>.png    the chart

Invariants:
    - Read-only against the cTrader Open API (see chart_kit.data).
    - The HTF level map is built as of the chart day start; it never
      sees the day it is drawn on.

Usage:
    python plot_single_day.py              # default day, Wed 2026-11-25
    python plot_single_day.py 2026-11-24   # any other day
    python plot_single_day.py --refresh    # ignore the CSV cache
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from chart_kit import config
from chart_kit.chart import plot_day
from chart_kit.data import day_bounds, load_or_download
from chart_kit.indicators import add_m1_indicators
from chart_kit.levels import build_level_map


def print_level_map(level_map) -> None:
    """Print the selected zones so the chart can be checked by numbers."""
    print(f"ref price {level_map.ref_price:.5f}   "
          f"D1 ATR {level_map.atr_d1 / config.PIP:.1f} pips   "
          f"regime {level_map.regime}")
    for zone in reversed(level_map.zones):
        pips = (zone.mid - level_map.ref_price) / config.PIP
        print(f"  {zone.role:<10} {zone.low:.5f}-{zone.high:.5f} "
              f"{pips:+6.1f}p  {'+'.join(zone.timeframes):<9} "
              f"score {zone.score:5.2f}  pivots {len(zone.pivots):>2}  "
              f"{'/'.join(zone.tags)}")


def main() -> None:
    """Parse CLI args and run the pipeline for one chart day."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("day", nargs="?", type=date.fromisoformat,
                        default=config.DEFAULT_DAY)
    parser.add_argument("--refresh", action="store_true",
                        help="re-download even if the CSV cache exists")
    args = parser.parse_args()

    frames = load_or_download(args.day, refresh=args.refresh)
    m1 = add_m1_indicators(frames["M1"])

    as_of = pd.Timestamp(day_bounds(args.day)[0]).tz_convert("UTC")
    level_map = build_level_map(frames, m1, as_of)
    print_level_map(level_map)

    out_path = config.CHART_DIR / f"{config.SYMBOL}_M1_{args.day}.png"
    n_candles = plot_day(m1, args.day, level_map, out_path)
    print(f"{n_candles} candles -> {out_path}")


if __name__ == "__main__":
    main()
