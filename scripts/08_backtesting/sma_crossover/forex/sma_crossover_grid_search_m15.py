"""
sma_crossover_grid_search_m15.py -- EURUSD M15 SMA crossover grid search
(Component: backtest optimisation)

M15 version of sma_crossover_grid_search.py. Downloads EURUSD M15
trendbars from the cTrader Open API once, backtests the SMA crossover of
sma_crossover_backtest_m15.py for every (fast, slow) pair of a grid,
ranks the pairs by Sharpe ratio and shows the best one. Pipeline:

    cTrader M15 trendbars (memory only, one download, five years default)
        -> one SMA indicator per distinct period (pandas-ta-classic)
        -> per (fast, slow) pair: crosses -> next-bar-open fills
           -> equity curve -> return, win rate, max drawdown, Sharpe
        -> rank by Sharpe -> best pair re-run through the reference
           backtest -> console report, Sharpe heatmap, best-pair chart

Signal:
    The two SMA indicators alone: SMA(n) is the mean of the last n M15
    closes, as on an M15 chart. A cross of the fast SMA above the slow
    one buys; a cross below sells (stop-and-reverse by default). There
    is no filter, stop-loss or take-profit.

Grid (each range is START STOP STEP in SMA periods, STOP inclusive):
    The default is the grid of the M1 search, fast 20..80 step 5 and
    slow 100..500 step 25, 13 x 17 = 221 pairs, so the two timeframes
    compare pair by pair. It contains 50 / 500, the default of
    sma_crossover_backtest_m15.py, and the report shows where that pair
    ranks.

Invariants:
    - The grid search itself (kernel, ranking, reference check, heatmap)
      is imported from sma_crossover_grid_search.py, not copied, so both
      timeframes are searched by the same rules. Only the bars, the
      default window and the wording of the report are M15's own.
    - Every pair is scored on the same bars: the window opens where the
      slowest SMA of the grid is seeded, so no pair trades on history
      the others lack. Earlier bars only seed the SMAs.
    - The best pair is re-run through the reference run_backtest, and
      the metrics must agree, which checks the vectorised grid kernel on
      every run.
    - Read-only against the cTrader Open API (demo host by default).
      Nothing is written to disk; results go to the console and to two
      plot windows.
    - Days, dates and the backtest window are UTC (cTrader default).

Caveat:
    The best pair is chosen on the same bars it is scored on (in-sample),
    so its Sharpe is an optimistic estimate. Check it on bars outside the
    window (another --start / --end) before trusting it.

Usage (conda env ctrader_open_api_python_sdk; the .env is found from
any folder):
    cd scripts/08_backtesting/sma_crossover/forex
    python sma_crossover_grid_search_m15.py
    ...  --start 2025-01-01 --end 2026-11-30     # UTC dates, inclusive
    ...  --fast-range 20 80 1 --slow-range 100 500 10
    ...  --long-only --leverage 10
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The M15 backtest and the two M1 scripts live next to this file.
# Running this file as a script puts its folder first on sys.path, so
# they import by name.
from sma_crossover_backtest import (
    COMMISSION_PIPS,
    INITIAL_CAPITAL,
    LEVERAGE,
    PIP,
    SPREAD_PIPS,
    SYMBOL,
    Params,
    compute_metrics,
    plot_results,
    run_backtest,
)
from sma_crossover_backtest_m15 import (
    FAST_LENGTH,
    SLOW_LENGTH,
    TEST_DAYS,
    TIMEFRAME,
    M15Params,
    download_m15,
    print_report,
    require_seeded_window,
    retitle,
    warmup_calendar_days,
)
from sma_crossover_grid_search import (
    CHECKED_METRICS,
    FAST_RANGE,
    MIN_TRADES,
    SLOW_RANGE,
    SMA_UNIT,
    TOP_N,
    GridWindow,
    describe_lengths,
    grid_edge_note,
    grid_lengths,
    make_window,
    plot_sharpe_heatmap,
    rank_pairs,
    reference_mismatches,
    run_grid,
)

# ─────────────────────────────────────────────────────────────────────────────
# Output: console report and heatmap
# ─────────────────────────────────────────────────────────────────────────────


def default_pair_line(results: pd.DataFrame, ranked: pd.DataFrame) -> str:
    """
    Say where the M15 backtest's default pair ranks in the grid.

    Returns
    -------
    str
        One report line; it says so when the pair is not in the grid.
    """
    label = f"{FAST_LENGTH} / {SLOW_LENGTH}"
    in_grid = ((results["fast"] == FAST_LENGTH)
               & (results["slow"] == SLOW_LENGTH)).any()
    if not in_grid:
        return f"Reference pair     {label} not in this grid"
    position = np.flatnonzero((ranked["fast"].to_numpy() == FAST_LENGTH)
                              & (ranked["slow"].to_numpy() == SLOW_LENGTH))
    if not position.size:
        return f"Reference pair     {label} tested but not ranked"
    row = ranked.iloc[position[0]]
    return (f"Reference pair     {label} (sma_crossover_backtest_m15.py "
            f"default): rank {position[0] + 1:,} of {len(ranked):,}, "
            f"Sharpe {row['sharpe']:.2f}, return "
            f"{100 * row['total_return']:+.2f} %")


def print_grid_report(results: pd.DataFrame, ranked: pd.DataFrame,
                      window: GridWindow, fast_lengths: list[int],
                      slow_lengths: list[int], base: Params,
                      min_trades: int, top: int, elapsed: float) -> None:
    """Print the grid configuration, its spread and the top pairs."""
    rule = "─" * 72
    sharpe = ranked["sharpe"]
    print(f"\n{SYMBOL} {TIMEFRAME} SMA crossover grid search")
    print(rule)
    print(f"Window (UTC)       {window.times[0]:%Y-%m-%d %H:%M} -> "
          f"{window.times[-1]:%Y-%m-%d %H:%M}  "
          f"({len(window.times):,} {TIMEFRAME} bars)")
    print(f"Grid               SMA fast {describe_lengths(fast_lengths)} x "
          f"slow {describe_lengths(slow_lengths)} (periods, {TIMEFRAME} "
          f"bars)")
    print(f"Backtests          {len(results):,} pairs in {elapsed:.1f} s")
    print(f"Mode               "
          f"{'long only' if base.long_only else 'long / short'}, "
          f"{base.capital:,.2f} USD, leverage 1:{base.leverage:g}")
    print(f"Costs              {base.spread / PIP:g} pip spread + "
          f"{base.commission / PIP:g} pip commission per round trip")
    print(f"Ranked             {len(ranked):,} of {len(results):,} pairs "
          f"(>= {min_trades} trade{'s' if min_trades != 1 else ''})")
    # How the Sharpe ratios spread out says more about robustness than
    # the winner alone: a lone positive pair is likely noise.
    print(f"Sharpe across grid median {sharpe.median():.2f}, best "
          f"{sharpe.iloc[0]:.2f}, worst {sharpe.iloc[-1]:.2f}; "
          f"> 0 in {int((sharpe > 0).sum()):,} pairs")
    print(default_pair_line(results, ranked))
    print(rule)

    columns = {"fast": "Fast", "slow": "Slow", "sharpe": "Sharpe",
               "total_return": "Return %", "max_drawdown": "Max DD %",
               "win_rate": "Win %", "trades": "Trades",
               "profit_factor": "PF"}
    shown = ranked.head(top)[list(columns)].rename(columns=columns)
    for name in ("Return %", "Max DD %", "Win %"):
        shown[name] = 100.0 * shown[name]
    shown.insert(0, "Rank", range(1, len(shown) + 1))
    print(f"Top {len(shown)} pair{'s' if len(shown) != 1 else ''} by "
          f"Sharpe ratio (SMA periods in {TIMEFRAME} bars)")
    print(shown.to_string(
        index=False,
        formatters={
            "Sharpe": "{:.2f}".format,
            "Return %": "{:+.2f}".format,
            "Max DD %": "{:.2f}".format,
            "Win %": "{:.1f}".format,
            "Trades": "{:,}".format,
            "PF": "{:.2f}".format,
        }))
    print(rule)


def label_heatmap(fig: plt.Figure) -> plt.Figure:
    """Name the M15 timeframe on the axes and title of the M1 heatmap."""
    ax = fig.axes[0]  # axes[1] is the colour bar
    ax.set_xlabel(f"Slow SMA period ({TIMEFRAME} bars)")
    ax.set_ylabel(f"Fast SMA period ({TIMEFRAME} bars)")
    return retitle(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse the command line; every default comes from the constants."""
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    parser = argparse.ArgumentParser(
        description="Grid-search the fast / slow SMA periods of the EURUSD "
                    "M15 crossover backtest and show the pair with the "
                    "highest Sharpe ratio.")
    # --start has no fixed default: it is resolved after parsing, so it
    # follows a user-given --end instead of always ending at yesterday.
    parser.add_argument("--start", type=date.fromisoformat, default=None,
                        help="first UTC day of the test window "
                             f"(default: the {TEST_DAYS} days ending at "
                             "--end)")
    parser.add_argument("--end", type=date.fromisoformat, default=yesterday,
                        help="last UTC day, inclusive (default: yesterday)")
    parser.add_argument("--fast-range", type=int, nargs=3,
                        default=FAST_RANGE,
                        metavar=("START", "STOP", "STEP"),
                        help="fast SMA periods in M15 bars, STOP inclusive "
                             "(default: %(default)s)")
    parser.add_argument("--slow-range", type=int, nargs=3,
                        default=SLOW_RANGE,
                        metavar=("START", "STOP", "STEP"),
                        help="slow SMA periods in M15 bars, STOP inclusive "
                             "(default: %(default)s)")
    parser.add_argument("--long-only", action="store_true",
                        help="a cross down exits instead of reversing")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL)
    parser.add_argument("--leverage", type=float, default=LEVERAGE)
    parser.add_argument("--spread-pips", type=float, default=SPREAD_PIPS)
    parser.add_argument("--commission-pips", type=float,
                        default=COMMISSION_PIPS,
                        help="round-trip commission in pips")
    parser.add_argument("--min-trades", type=int, default=MIN_TRADES,
                        help="pairs with fewer closed trades are not "
                             "ranked (default: %(default)s)")
    parser.add_argument("--top", type=int, default=TOP_N,
                        help="rows of the ranking table "
                             "(default: %(default)s)")
    args = parser.parse_args()
    if args.start is None:
        args.start = args.end - timedelta(days=TEST_DAYS - 1)
    for flag, (first, last, step) in (("--fast-range", args.fast_range),
                                      ("--slow-range", args.slow_range)):
        if not (first >= 1 and last >= first and step >= 1):
            parser.error(f"{flag} needs 1 <= START <= STOP and STEP >= 1")
    if args.fast_range[0] >= args.slow_range[1]:
        parser.error("no pair with fast < slow: lower --fast-range or "
                     "raise --slow-range")
    if args.start > args.end:
        parser.error("--start is after --end")
    if args.capital <= 0 or args.leverage <= 0:
        parser.error("--capital and --leverage must be positive")
    if args.min_trades < 1 or args.top < 1:
        parser.error("--min-trades and --top must be at least 1")
    return args


def main() -> None:
    """Download once, run the grid, report the best pair and plot it."""
    args = parse_args()
    fast_lengths = grid_lengths(*args.fast_range)
    slow_lengths = grid_lengths(*args.slow_range)
    # fast / slow are placeholders; run_grid sets them per pair.
    base = M15Params(
        fast=fast_lengths[0], slow=slow_lengths[-1], unit=SMA_UNIT,
        long_only=args.long_only, capital=args.capital,
        leverage=args.leverage, spread=args.spread_pips * PIP,
        commission=args.commission_pips * PIP)

    test_start = datetime.combine(args.start, time(0), tzinfo=timezone.utc)
    test_end = datetime.combine(args.end + timedelta(days=1), time(0),
                                tzinfo=timezone.utc)
    slowest_bars = max(slow_lengths)
    warmup_days = warmup_calendar_days(slowest_bars)
    fetch_start = test_start - timedelta(days=warmup_days)
    print(f"[data] {SYMBOL} {TIMEFRAME} {fetch_start:%Y-%m-%d} -> "
          f"{args.end} UTC ({warmup_days} warm-up days for the slowest SMA)")

    try:
        m15 = download_m15(SYMBOL, fetch_start, test_end)
        require_seeded_window(m15, test_start, test_end, slowest_bars)
        window = make_window(m15, test_start, test_end, slowest_bars)
        began = perf_counter()
        results = run_grid(m15, window, fast_lengths, slow_lengths, base)
        elapsed = perf_counter() - began
        ranked = rank_pairs(results, args.min_trades)
        best = ranked.iloc[0]
        # The reference run uses the grid's window start, so it scores
        # the best pair on exactly the bars the grid did.
        reference = run_backtest(
            m15, window.times[0].to_pydatetime(), test_end,
            replace(base, fast=int(best["fast"]), slow=int(best["slow"])))
    except RuntimeError as exc:  # API or data problem: one clean line
        raise SystemExit(f"[error] {exc}") from None
    metrics = compute_metrics(reference)

    print_grid_report(results, ranked, window, fast_lengths, slow_lengths,
                      base, args.min_trades, args.top, elapsed)
    note = grid_edge_note(best, fast_lengths, slow_lengths)
    if note:
        print(note)
    print(f"\nBest pair (highest Sharpe): SMA {int(best['fast'])} / "
          f"{int(best['slow'])} {TIMEFRAME} bars, re-run through the "
          f"reference backtest")
    print_report(reference, metrics)
    mismatches = reference_mismatches(best, metrics)
    if mismatches:
        print("[warn] grid kernel and reference backtest disagree on the "
              "best pair; trust the reference report above:")
        for line in mismatches:
            print(f"       {line}")
    else:
        print(f"[check] reference backtest reproduces the grid's "
              f"{', '.join(CHECKED_METRICS)} for the best pair")

    label_heatmap(plot_sharpe_heatmap(
        results, best, window, fast_lengths, slow_lengths, base,
        args.min_trades))
    retitle(plot_results(reference, metrics))
    plt.show()


if __name__ == "__main__":
    main()
