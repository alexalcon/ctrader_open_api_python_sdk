"""
run_backtest.py -- S01 backtest trades for one day (Component: entry point)

Single-day test of the S01 EMA trend-following pullback trades on top of
the Stage 04 regime classifier. Pipeline:

    chart_kit data (CSV cache) -> M1 EMA/RSI -> HTF level map (as-of)
        -> s01 features + classifier (regime per bar)
        -> pullback scanner -> planner (SL / TP, 2 <= RR <= 3)
        -> M1 bar-by-bar simulator -> metrics + chart

Outputs (relative to this file):
    output/EURUSD_M1_S01_trades_<day>.csv   one row per trade
    output/EURUSD_M1_S01_skips_<day>.csv    rejected setups + reason
    charts/EURUSD_M1_S01_trades_<day>.png   chart with every trade

Invariants:
    - Read-only against the cTrader Open API; data is shared with the
      m1_data_research cache, so known days run offline.
    - Simulated trades only: nothing is sent to an account.

Usage:
    python run_backtest.py              # default day, Wed 2026-11-25
    python run_backtest.py 2026-11-24   # any other day
    python run_backtest.py --refresh    # ignore the CSV cache
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

import bt_kit  # noqa: F401  (puts s01_kit and chart_kit on the path)
from chart_kit import config as kit_config
from s01_kit.chart import day_slice
from s01_kit.classifier import find_regions

from bt_kit import config
from bt_kit.chart import plot_trades
from bt_kit.metrics import skips_frame, summary, trades_frame
from bt_kit.pipeline import DayResult, backtest_day

STEM = f"{kit_config.SYMBOL}_M1_S01"


def save_day_chart(result: DayResult, stats: dict) -> None:
    """Draw one day's trades over its regimes and zones."""
    day_labels = day_slice(result.labels, result.day)
    out_path = config.CHART_DIR / f"{STEM}_trades_{result.day}.png"
    plot_trades(result.m1, day_labels, find_regions(day_labels),
                result.trades, result.day, result.level_map,
                result.first_i, stats, out_path)
    print(f"chart -> {out_path}")


def main() -> None:
    """Parse CLI args and backtest the S01 trades of one day."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("day", nargs="?", type=date.fromisoformat,
                        default=kit_config.DEFAULT_DAY)
    parser.add_argument("--refresh", action="store_true",
                        help="re-download even if the CSV cache exists")
    args = parser.parse_args()

    result = backtest_day(args.day, refresh=args.refresh)
    stats = summary(result.trades)

    table = trades_frame(result.trades)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.OUTPUT_DIR / f"{STEM}_trades_{args.day}.csv",
                 index=False)
    skips = skips_frame(result.skips)
    skips.to_csv(config.OUTPUT_DIR / f"{STEM}_skips_{args.day}.csv",
                 index=False)

    with pd.option_context("display.width", 200,
                           "display.max_columns", 30):
        if not table.empty:
            print(table[["trade", "side", "entry_time", "entry", "sl", "tp",
                         "planned_rr", "risk_pips", "tp_source",
                         "exit_time", "exit_reason", "pips", "r"]]
                  .to_string(index=False, float_format="{:.5f}".format))
        if not skips.empty:
            print("\nskipped setups:")
            print(skips.to_string(index=False))
    print("\n" + "  ".join(f"{k} {v:.3f}" if isinstance(v, float)
                           else f"{k} {v}" for k, v in stats.items()))
    save_day_chart(result, stats)


if __name__ == "__main__":
    main()
