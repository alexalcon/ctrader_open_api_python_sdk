"""
run_portfolio.py -- Multi-day S01 backtest + account (Component: entry point)

Runs the one-day S01 backtest pipeline over many days, in time order,
with ONE risk manager (bt_kit.risk) that owns the simulated account:
it sizes every trade and applies the daily / weekly rules live, so a
blocked trade frees the scanner for the next setup. Pipeline per day:

    backtest_day (Stage 04 regimes + Stage 05 trades + RiskManager)
        -> ledger + weekly rows -> summary -> equity chart

Outputs (relative to this file, <range> = <first>_<last> day):
    output/EURUSD_M1_S01_portfolio_trades_<range>.csv  trades + sizing
    output/EURUSD_M1_S01_portfolio_days_<range>.csv    per-day summary
    output/EURUSD_M1_S01_portfolio_weeks_<range>.csv   per-week summary
    charts/EURUSD_M1_S01_equity_<range>.png            equity curve
    charts/EURUSD_M1_S01_trades_<day>.png              with --day-charts

Invariants:
    - Days are independent (as-of HTF map per day, flat at day end);
      only the account and the risk state carry over between days.
    - Days without M1 bars (weekends, holidays) are reported and
      skipped, never fatal.
    - Missing days are downloaded first, ONE subprocess per day: the
      Twisted reactor behind chart_kit.data cannot restart in-process.

Usage:
    python run_portfolio.py                             # all cached days
    python run_portfolio.py 2026-11-23 2026-11-25       # given days
    python run_portfolio.py --start 2026-11-02 --end 2026-11-27
    python run_portfolio.py --capital 100 --risk-pct 5 --day-charts
    python run_portfolio.py --no-risk-rules             # baseline
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, timedelta

import pandas as pd

import bt_kit  # noqa: F401  (puts s01_kit and chart_kit on the path)
from chart_kit import config as kit_config
from chart_kit.data import cache_path, fetch_windows, load_or_download

from bt_kit import config
from bt_kit.equity_chart import plot_equity
from bt_kit.metrics import summary
from bt_kit.pipeline import backtest_day
from bt_kit.portfolio import account_summary
from bt_kit.risk import RiskManager
from run_backtest import STEM, save_day_chart


def cached_days() -> list[date]:
    """Weekdays that already have an M1 file in the chart_kit cache."""
    days = []
    for path in kit_config.DATA_DIR.glob(f"{kit_config.SYMBOL}_M1_*.csv"):
        day = date.fromisoformat(path.stem.rsplit("_", 1)[-1])
        if day.weekday() < 5:  # FX is closed Sat; Sun is a stub session
            days.append(day)
    return sorted(days)


def weekdays(start: date, end: date) -> list[date]:
    """Every Monday-Friday from `start` to `end`, inclusive."""
    n = (end - start).days + 1
    return [start + timedelta(days=k) for k in range(n)
            if (start + timedelta(days=k)).weekday() < 5]


def prefetch(days: list[date], refresh: bool) -> None:
    """
    Download every day whose cache is incomplete, one process each.

    Parameters
    ----------
    days : list of date
        Days the backtest will read.
    refresh : bool
        Re-download every day, even fully cached ones.
    """
    for day in days:
        cached = all(cache_path(tf, day).exists()
                     for tf in fetch_windows(day))
        if cached and not refresh:
            continue
        print(f"{day}  downloading ...")
        cmd = [sys.executable, __file__, "--fetch-only", day.isoformat()]
        if refresh:
            cmd.append("--refresh")
        subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("days", nargs="*", type=date.fromisoformat,
                        help="explicit days (default: all cached days)")
    parser.add_argument("--start", type=date.fromisoformat,
                        help="first day of a weekday range (downloads "
                             "missing days; needs API credentials)")
    parser.add_argument("--end", type=date.fromisoformat,
                        help="last day of the range (default: --start)")
    parser.add_argument("--capital", type=float,
                        default=config.STARTING_CAPITAL)
    parser.add_argument("--risk-pct", type=float, default=config.RISK_PCT,
                        help="%% of current equity risked per trade")
    parser.add_argument("--no-risk-rules", action="store_true",
                        help="plain fixed-fractional sizing, no daily / "
                             "weekly rules (baseline)")
    parser.add_argument("--day-charts", action="store_true",
                        help="also save each day's trade chart")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download even if the CSV cache exists")
    # Internal: the per-day download subprocess started by `prefetch`.
    parser.add_argument("--fetch-only", type=date.fromisoformat,
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    """Backtest many days under one risk manager and report weeks."""
    args = parse_args()
    if args.fetch_only:
        load_or_download(args.fetch_only, refresh=args.refresh)
        return
    if args.start:
        days = weekdays(args.start, args.end or args.start)
    else:
        days = sorted(args.days) or cached_days()
    if not days:
        raise SystemExit("no days to backtest")

    # CLI overrides go through config so every module sees one value;
    # the min-lot risk cap keeps its ratio to the per-trade risk.
    cap_ratio = config.MAX_RISK_PCT / config.RISK_PCT
    config.RISK_PCT = args.risk_pct
    config.MAX_RISK_PCT = cap_ratio * args.risk_pct
    config.RISK_RULES = not args.no_risk_rules
    risk = RiskManager(args.capital)
    prefetch(days, args.refresh)

    day_rows = []
    for day in days:
        try:
            # Prefetch already honoured --refresh; read the cache here.
            result = backtest_day(day, risk=risk)
        except ValueError as exc:
            print(f"{day}  skipped: {exc}")
            continue
        stats = summary(result.trades)
        blocked = [s for s in result.skips if s.reason.startswith("risk")]
        day_rows.append({"day": day, "trades": stats["trades"],
                         "wins": stats.get("wins", 0),
                         "total_r": stats.get("total_r", 0.0),
                         "blocked_by_risk": len(blocked),
                         "day_pnl_usd": risk.day_pnl,
                         "equity": risk.equity,
                         "halt": risk.day_halt or risk.week_halt})
        print(f"{day}  {stats['trades']} trades  "
              f"{stats.get('wins', 0)} wins  "
              f"{stats.get('total_r', 0.0):+.2f}R  "
              f"{risk.day_pnl:+.2f} USD  -> {risk.equity:.2f}"
              + (f"  [{risk.day_halt or risk.week_halt}]"
                 if risk.day_halt or risk.week_halt else ""))
        if args.day_charts:
            save_day_chart(result, stats)

    ledger = pd.DataFrame(risk.ledger)
    weeks = pd.DataFrame(risk.week_rows())
    if ledger.empty:
        raise SystemExit("no trades on the selected days")
    stats = account_summary(ledger, weeks, args.capital)

    span = f"{days[0]}_{days[-1]}"
    if not config.RISK_RULES:
        span += "_no_rules"  # keep the baseline next to the managed run
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in (("trades", ledger), ("days", pd.DataFrame(day_rows)),
                        ("weeks", weeks)):
        frame.to_csv(config.OUTPUT_DIR / f"{STEM}_portfolio_{name}_{span}.csv",
                     index=False)
    out_path = config.CHART_DIR / f"{STEM}_equity_{span}.png"
    plot_equity(ledger, stats, f"{days[0]} -> {days[-1]}", out_path)

    with pd.option_context("display.width", 220):
        print("\n" + ledger[["entry_time", "side", "planned_rr", "r",
                             "units", "sizing", "risk_pct", "pnl_usd",
                             "equity", "halt_after"]]
              .to_string(float_format="{:.2f}".format))
        print("\n" + weeks[["week", "start_equity", "end_equity",
                            "return_pct", "trades", "wins", "blocked",
                            "halt"]]
              .to_string(index=False, float_format="{:.2f}".format))
    print()
    for key, value in stats.items():
        print(f"{key:<24}{value:,.2f}" if isinstance(value, float)
              else f"{key:<24}{value}")
    print(f"chart -> {out_path}")


if __name__ == "__main__":
    main()
