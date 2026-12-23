"""
sma_crossover_grid_search.py -- EURUSD M1 SMA crossover grid search
(Component: backtest optimisation)

Downloads EURUSD M1 trendbars from the cTrader Open API once, backtests
the SMA crossover of sma_crossover_backtest.py for every (fast, slow)
pair of a grid, ranks the pairs by Sharpe ratio and shows the best one.
Pipeline:

    cTrader M1 trendbars (memory only, one download, two years default)
        -> one SMA indicator per distinct period (pandas-ta-classic)
        -> per (fast, slow) pair: crosses -> next-bar-open fills
           -> equity curve -> return, win rate, max drawdown, Sharpe
        -> rank by Sharpe -> best pair re-run through the reference
           backtest -> console report, Sharpe heatmap, best-pair chart

Signal:
    The two SMA indicators alone: SMA(n) is the mean of the last n M1
    closes, as on an M1 chart. A cross of the fast SMA above the slow
    one buys; a cross below sells (stop-and-reverse by default). There
    is no filter, stop-loss or take-profit.

Grid (each range is START STOP STEP in SMA periods, STOP inclusive):
    Default fast 20..80 step 5 and slow 100..500 step 25, 13 x 17 = 221
    pairs. It contains 50 / 500, the default of sma_crossover_backtest.py,
    and the report shows where that pair ranks.

Invariants:
    - Strategy, sizing, costs and fill rules are those of
      sma_crossover_backtest.py, whose functions are imported, not
      copied: a cross detected on a bar's close fills at the next bar's
      open, longs pay the spread on entry and shorts on exit, and
      commission is charged on every round trip.
    - Every pair is scored on the same bars: the window opens where the
      slowest SMA of the grid is seeded, so no pair trades on history
      the others lack. Earlier bars only seed the SMAs.
    - The grid runs a vectorised copy of the reference simulator. The
      best pair is re-run through the reference run_backtest, and the
      metrics must agree, which checks the copy on every run.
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
    python sma_crossover_grid_search.py
    ...  --start 2025-01-01 --end 2026-11-30     # UTC dates, inclusive
    ...  --fast-range 20 80 1 --slow-range 100 500 10
    ...  --long-only --leverage 10
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas_ta_classic as ta
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# The reference backtest lives next to this file. Running this file as a
# script puts its folder first on sys.path, so it imports by name.
from sma_crossover_backtest import (
    BARS_PER_DAY,
    COMMISSION_PIPS,
    EQUITY_COLOR,
    FAST_LENGTH,
    INITIAL_CAPITAL,
    LEVERAGE,
    PIP,
    PRICE_TICK,
    SLOW_LENGTH,
    SPREAD_PIPS,
    SYMBOL,
    TEST_DAYS,
    TRADING_DAYS_PER_YEAR,
    WARMUP_EXTRA_DAYS,
    WARMUP_SLACK,
    Params,
    compute_metrics,
    daily_equity,
    download_m1,
    plot_results,
    print_report,
    run_backtest,
)

# ─────────────────────────────────────────────────────────────────────────────
# Defaults (each one can be overridden from the command line)
# ─────────────────────────────────────────────────────────────────────────────

# SMA periods as (START, STOP, STEP), STOP inclusive: 13 fast x 17 slow
# periods, 221 backtests in seconds. Step 1 on both (24,461 backtests)
# takes about 20 minutes.
FAST_RANGE = (20, 80, 5)
SLOW_RANGE = (100, 500, 25)

# SMA periods count M1 bars, as on an M1 chart ('bar' in the reference
# Params); the reference's trading-day unit is not offered here.
SMA_UNIT = "bar"

# Pairs with fewer closed trades are not ranked. A pair that never
# trades has a flat equity curve and no Sharpe ratio at all.
MIN_TRADES = 1

TOP_N = 10  # rows of the ranking table

# ─────────────────────────────────────────────────────────────────────────────
# Reference check
# ─────────────────────────────────────────────────────────────────────────────

# Metrics the reference backtest recomputes for the best pair. The
# kernel computes the same quantities in a different order, so they
# agree to float rounding, far inside these tolerances.
CHECKED_METRICS = ("total_return", "win_rate", "max_drawdown", "sharpe",
                   "profit_factor", "trades")
CHECK_RTOL = 1e-9
CHECK_ATOL = 1e-12

# ─────────────────────────────────────────────────────────────────────────────
# Heatmap
# ─────────────────────────────────────────────────────────────────────────────

# Diverging blue <-> red with a neutral gray at Sharpe 0: the map shows
# polarity, whether a pair earned or lost per unit of risk.
NEGATIVE_COLOR = "#ec4647"
NEUTRAL_COLOR = "#efefef"
POSITIVE_COLOR = "#257de0"
SURFACE_COLOR = "#ffffff"
MAX_GAPPED_CELLS = 40  # per axis; finer grids drop the cell gaps
MAX_TICKED_LENGTHS = 25  # per axis; longer axes get automatic ticks


# ─────────────────────────────────────────────────────────────────────────────
# Shared window
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GridWindow:
    """
    Test bars shared by every backtest of the grid, as numpy arrays.

    Built once, so a pair's backtest touches no pandas object. The SMA
    arrays given to backtest_pair run from the first downloaded bar to
    the window end (see sma_on_window); the window starts at row `start`
    of them.
    """

    start: int  # row of the first window bar in the M1 frame
    stop: int  # one past the row of the last window bar
    times: pd.DatetimeIndex  # bar open times (UTC)
    opens: np.ndarray  # bid opens: the fill prices
    closes: np.ndarray  # bid closes: the equity marks
    day_last: np.ndarray  # last bar of each trading day, for the Sharpe


def make_window(m1: pd.DataFrame, test_start: datetime,
                test_end: datetime, slowest_bars: int) -> GridWindow:
    """
    Locate the test bars that every pair of the grid can trade.

    The window is [test_start, test_end) cut to the bars where the
    slowest SMA of the grid is seeded. If the warm-up fell short it
    opens later, and a warning is printed, as run_backtest does.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV, BID, warm-up included.
    test_start, test_end : datetime
        UTC-aware test window; `test_end` is exclusive.
    slowest_bars : int
        Longest SMA period of the grid (M1 bars).

    Returns
    -------
    GridWindow
        The shared test bars.

    Raises
    ------
    RuntimeError
        If no bar of the window has the slowest SMA seeded.
    """
    times = m1.index
    # ta.sma is NaN until its window is full, so row slowest_bars - 1 is
    # the first one with the slowest SMA seeded.
    start = max(int(times.searchsorted(pd.Timestamp(test_start))),
                slowest_bars - 1)
    stop = int(times.searchsorted(pd.Timestamp(test_end)))
    if start >= stop:
        raise RuntimeError(
            f"{len(m1):,} M1 bars leave no test bar with the slowest SMA "
            f"({slowest_bars:,} bars) seeded; widen the window or "
            f"shorten --slow-range")
    window_times = times[start:stop]
    if window_times[0] - pd.Timestamp(test_start) > pd.Timedelta(days=4):
        print(f"[warn] slowest SMA seeded only at {window_times[0]}; the "
              f"test window starts there instead of "
              f"{test_start:%Y-%m-%d}")

    # Reuse the reference's day grouping (Sunday folded into Monday), so
    # the grid and the reference sample equity at the same bars.
    rows = pd.Series(np.arange(stop - start), index=window_times)
    # float64 explicitly: an object column (e.g. from a CSV) would push
    # every kernel pass onto Python objects, ~20x slower.
    return GridWindow(
        start=start,
        stop=stop,
        times=window_times,
        opens=m1["open"].to_numpy(dtype=float)[start:stop],
        closes=m1["close"].to_numpy(dtype=float)[start:stop],
        day_last=daily_equity(rows).to_numpy(),
    )


def sma_on_window(close: pd.Series, period: int,
                  window: GridWindow) -> np.ndarray:
    """
    Return the SMA indicator of `close` for `period` M1 bars.

    The pandas-ta-classic SMA the reference add_smas uses, on every
    downloaded close up to the window end, so the warm-up seeds it and
    an SMA tie can carry the previous side into the window exactly as
    in the reference. NaN until `period` closes exist.
    """
    return ta.sma(close, length=period).to_numpy(dtype=float)[:window.stop]


# ─────────────────────────────────────────────────────────────────────────────
# Grid kernel: one pair
# ─────────────────────────────────────────────────────────────────────────────


def backtest_pair(fast_sma: np.ndarray, slow_sma: np.ndarray,
                  params: Params, window: GridWindow) -> dict:
    """
    Backtest one (fast, slow) pair on the shared window, vectorised.

    Same rules as the reference desired_position, simulate and
    compute_metrics, rewritten as whole-array numpy, so a pair costs a
    few dozen passes over the bars instead of a Python loop per trade.

    Parameters
    ----------
    fast_sma, slow_sma : np.ndarray
        Output of sma_on_window for the pair's two periods.
    params : Params
        The pair's lengths (for the tie tolerance), account, costs and
        the long-only switch.
    window : GridWindow
        Shared test bars.

    Returns
    -------
    dict
        trades, win_rate, total_return, max_drawdown, sharpe,
        profit_factor, final_equity. Ratios are fractions (0.05 = 5 %)
        and undefined values NaN, as in compute_metrics.
    """
    # Signal (desired_position). Prices sit on a 1e-5 grid, so a gap
    # below half the smallest non-zero SMA gap is float noise on a tie.
    tie_tol = 0.5 * PRICE_TICK / math.lcm(params.fast_bars,
                                          params.slow_bars)
    gap = fast_sma - slow_sma
    # Side: sign of the last gap clear of a tie (NaN before the first),
    # so a touch that does not break through keeps the previous side.
    # Unseeded bars have a NaN gap and count as ties.
    last_clear = np.where(np.abs(gap) > tie_tol, np.arange(gap.size), -1)
    np.maximum.accumulate(last_clear, out=last_clear)
    side = np.where(last_clear >= 0,
                    np.sign(gap[np.maximum(last_clear, 0)]), np.nan)
    # The bar before the window comes from the warm-up, so a cross on
    # the first window bar is still detected.
    c = window.start
    previous, side = side[c - 1:-1], side[c:]
    cross = (side != previous) & ~np.isnan(side) & ~np.isnan(previous)
    # Flat until the first cross inside the window.
    wanted = np.where(np.cumsum(cross) > 0, side, 0.0)
    if params.long_only:
        wanted = np.maximum(wanted, 0.0)
    # Decided at bar t's close, held from bar t+1's open.
    position = np.r_[0.0, wanted[:-1]]

    # Simulation (simulate). Segments of constant position start at bar
    # 0 and at every switch bar; each non-flat one is one trade.
    n = position.size
    starts = np.flatnonzero(np.r_[True, position[1:] != position[:-1]])
    ends = np.r_[starts[1:], n]
    direction = position[starts]
    # Long fills at ask, short at bid; the exit is the other side.
    ask_exit = np.where(direction < 0, params.spread, 0.0)
    entry = (window.opens[starts]
             + np.where(direction > 0, params.spread, 0.0))
    # The last trade still open at the window end closes at its close.
    exit_price = np.r_[window.opens[ends[:-1]], window.closes[-1]] + ask_exit
    # Units are leverage x cash / entry, so each trade moves the account
    # by a fraction `edge` of its cash and equity compounds as a product.
    cost = np.abs(direction) * params.commission
    edge = params.leverage * (direction * (exit_price - entry) - cost) / entry
    growth = 1.0 + edge
    cash_after = params.capital * np.cumprod(growth)
    wiped = np.flatnonzero(cash_after <= 0.0)
    if wiped.size:  # account wiped out: later signals are not traded
        direction[wiped[0] + 1:] = 0.0
        growth[wiped[0] + 1:] = 1.0
        cash_after = params.capital * np.cumprod(growth)
    cash_before = np.r_[params.capital, cash_after[:-1]]

    # Liquidation value at every close: exit spread and full commission
    # included, so it lands on the realised value at each exit.
    seg = np.repeat(np.arange(starts.size), ends - starts)
    held = direction[seg]
    marks = window.closes + ask_exit[seg]
    equity = cash_before[seg] * (
        1.0 + params.leverage
        * (held * (marks - entry[seg]) - np.abs(held) * params.commission)
        / entry[seg])

    # Metrics (compute_metrics). Sharpe on daily returns, rf = 0.
    daily = np.r_[params.capital, equity[window.day_last]]
    returns = np.diff(daily) / daily[:-1]
    std = returns.std(ddof=1) if returns.size > 1 else 0.0
    sharpe = (returns.mean() / std * math.sqrt(TRADING_DAYS_PER_YEAR)
              if std > 0 else np.nan)
    # Running peak starts at the initial capital, so an early loss
    # already counts as drawdown.
    peak = np.maximum.accumulate(np.maximum(equity, params.capital))
    traded = direction != 0
    pnl = cash_before[traded] * edge[traded]
    n_trades = int(traded.sum())
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {
        "trades": n_trades,
        "win_rate": float((pnl > 0).mean()) if n_trades else np.nan,
        "total_return": float(equity[-1] / params.capital - 1.0),
        "max_drawdown": float(((peak - equity) / peak).max()),
        "sharpe": float(sharpe),
        "profit_factor": float(gains / losses) if losses > 0 else np.nan,
        "final_equity": float(equity[-1]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Grid search
# ─────────────────────────────────────────────────────────────────────────────


def grid_lengths(start: int, stop: int, step: int) -> list[int]:
    """Return the periods start, start + step, ... up to stop inclusive."""
    return list(range(start, stop + 1, step))


def run_grid(m1: pd.DataFrame, window: GridWindow, fast_lengths: list[int],
             slow_lengths: list[int], base: Params) -> pd.DataFrame:
    """
    Backtest every (fast, slow) pair of the grid with fast < slow.

    Each distinct SMA indicator is computed once: all fast SMAs up
    front, each slow SMA once per pass of the outer loop, so memory
    holds len(fast_lengths) + 1 SMA arrays at a time.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV, BID, warm-up included.
    window : GridWindow
        Output of make_window.
    fast_lengths, slow_lengths : list of int
        SMA periods, in M1 bars.
    base : Params
        Account, costs and mode; fast and slow are replaced per pair.

    Returns
    -------
    pd.DataFrame
        One row per pair: fast, slow (SMA periods) and the
        backtest_pair metrics.
    """
    close = m1["close"]
    fast_smas = {f: sma_on_window(close, f, window) for f in fast_lengths}
    total = sum(f < s for s in slow_lengths for f in fast_lengths)
    every = max(1, total // 100)
    rows = []
    for s in slow_lengths:
        slow_sma = sma_on_window(close, s, window)
        for f in fast_lengths:
            if f >= s:
                continue
            params = replace(base, fast=f, slow=s)
            rows.append({"fast": f, "slow": s,
                         **backtest_pair(fast_smas[f], slow_sma, params,
                                         window)})
            if len(rows) % every == 0 or len(rows) == total:
                print(f"\r[grid] {len(rows):>6,}/{total:,} pairs  "
                      f"(slow {s})", end="", flush=True)
    print()
    return pd.DataFrame(rows)


def rank_pairs(results: pd.DataFrame, min_trades: int) -> pd.DataFrame:
    """
    Return the rankable pairs sorted by Sharpe ratio, best first.

    A pair is rankable when it closed at least `min_trades` trades and
    has a defined Sharpe. Equal Sharpe ratios keep grid order.

    Raises
    ------
    RuntimeError
        If no pair is rankable.
    """
    eligible = results[(results["trades"] >= min_trades)
                       & np.isfinite(results["sharpe"])]
    if eligible.empty:
        raise RuntimeError(f"no pair closed >= {min_trades} trade(s) in "
                           f"the window; widen it or shorten the SMAs")
    return eligible.sort_values("sharpe", ascending=False, kind="stable")


def grid_edge_note(best: pd.Series, fast_lengths: list[int],
                   slow_lengths: list[int]) -> str | None:
    """
    Say whether the best pair sits on the edge of the grid.

    A winner on the edge means Sharpe was still improving where the
    search stopped, so the true optimum may lie outside the grid.

    Returns
    -------
    str or None
        The note to print, or None when the best pair is inside.
    """
    edges = []
    for name, value, lengths in (("fast", int(best["fast"]), fast_lengths),
                                 ("slow", int(best["slow"]), slow_lengths)):
        if len(lengths) > 1 and value in (lengths[0], lengths[-1]):
            end = "lowest" if value == lengths[0] else "highest"
            edges.append(f"{name} {value} is the {end} tested")
    if not edges:
        return None
    return (f"[note] best pair sits on the grid edge ({'; '.join(edges)}): "
            f"the optimum may lie outside the grid, so try a wider "
            f"--fast-range / --slow-range")


def reference_mismatches(best: pd.Series, metrics: dict) -> list[str]:
    """
    Compare the grid's metrics for the best pair with the reference's.

    Returns
    -------
    list of str
        One line per metric that disagrees; empty when all agree.
    """
    mismatches = []
    for key in CHECKED_METRICS:
        grid, ref = float(best[key]), float(metrics[key])
        same = ((math.isnan(grid) and math.isnan(ref))
                or math.isclose(grid, ref, rel_tol=CHECK_RTOL,
                                abs_tol=CHECK_ATOL))
        if not same:
            mismatches.append(f"{key}: grid {grid!r} vs reference {ref!r}")
    return mismatches


# ─────────────────────────────────────────────────────────────────────────────
# Output: console report and heatmap
# ─────────────────────────────────────────────────────────────────────────────


def reference_pair_line(results: pd.DataFrame, ranked: pd.DataFrame) -> str:
    """
    Say where the reference backtest's default pair ranks in the grid.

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
    return (f"Reference pair     {label} (sma_crossover_backtest.py "
            f"default): rank {position[0] + 1:,} of {len(ranked):,}, "
            f"Sharpe {row['sharpe']:.2f}, return "
            f"{100 * row['total_return']:+.2f} %")


def describe_lengths(lengths: list[int]) -> str:
    """Return 'first..last step k' for an evenly spaced length list."""
    if len(lengths) == 1:
        return str(lengths[0])
    return f"{lengths[0]}..{lengths[-1]} step {lengths[1] - lengths[0]}"


def print_grid_report(results: pd.DataFrame, ranked: pd.DataFrame,
                      window: GridWindow, fast_lengths: list[int],
                      slow_lengths: list[int], base: Params,
                      min_trades: int, top: int, elapsed: float) -> None:
    """Print the grid configuration, its spread and the top pairs."""
    rule = "─" * 72
    sharpe = ranked["sharpe"]
    print(f"\n{SYMBOL} M1 SMA crossover grid search")
    print(rule)
    print(f"Window (UTC)       {window.times[0]:%Y-%m-%d %H:%M} -> "
          f"{window.times[-1]:%Y-%m-%d %H:%M}  "
          f"({len(window.times):,} M1 bars)")
    print(f"Grid               SMA fast {describe_lengths(fast_lengths)} x "
          f"slow {describe_lengths(slow_lengths)} (periods, M1 bars)")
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
    print(reference_pair_line(results, ranked))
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
          f"Sharpe ratio (SMA periods in M1 bars)")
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


def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Return pcolormesh cell edges centred on sorted `centres`."""
    centres = np.asarray(centres, dtype=float)
    if centres.size == 1:
        return centres + np.array([-0.5, 0.5])
    mids = (centres[1:] + centres[:-1]) / 2.0
    return np.r_[2.0 * centres[0] - mids[0], mids,
                 2.0 * centres[-1] - mids[-1]]


def plot_sharpe_heatmap(results: pd.DataFrame, best: pd.Series,
                        window: GridWindow, fast_lengths: list[int],
                        slow_lengths: list[int], base: Params,
                        min_trades: int) -> plt.Figure:
    """
    Draw the Sharpe ratio of every pair as a fast x slow heatmap.

    A diverging map centred on 0 separates pairs that earned per unit of
    risk from pairs that lost. A broad patch of similar colour around
    the best pair points to a stable optimum; a lone bright cell to a
    fit to noise. Hovering a cell shows its metrics in the toolbar.

    Parameters
    ----------
    results : pd.DataFrame
        Output of run_grid.
    best : pd.Series
        The top row of rank_pairs, ringed on the map.
    window : GridWindow
        Test bars, for the title.
    fast_lengths, slow_lengths : list of int
        Grid axes: SMA periods in M1 bars.
    base : Params
        Mode, leverage and costs, for labels.
    min_trades : int
        Pairs below it are left blank, as they are not ranked.

    Returns
    -------
    plt.Figure
        The figure; the caller decides whether to show it.
    """
    fasts = np.asarray(fast_lengths)
    slows = np.asarray(slow_lengths)
    scored = results.copy()
    scored.loc[scored["trades"] < min_trades, "sharpe"] = np.nan
    grid = (scored.pivot(index="fast", columns="slow", values="sharpe")
            .reindex(index=fasts, columns=slows))
    sharpe = np.ma.masked_invalid(grid.to_numpy(dtype=float))
    # Symmetric limits keep 0 at the neutral midpoint and give equal
    # Sharpe magnitudes equal colour strength on both sides.
    reach = float(np.abs(sharpe).max()) if sharpe.count() else 0.0
    reach = reach or 1.0
    cmap = LinearSegmentedColormap.from_list(
        "sharpe", [NEGATIVE_COLOR, NEUTRAL_COLOR, POSITIVE_COLOR])
    norm = TwoSlopeNorm(vmin=-reach, vcenter=0.0, vmax=reach)
    gapped = max(fasts.size, slows.size) <= MAX_GAPPED_CELLS

    fig, ax = plt.subplots(figsize=(13, 6.8))
    mesh = ax.pcolormesh(cell_edges(slows), cell_edges(fasts), sharpe,
                         cmap=cmap, norm=norm, edgecolors=SURFACE_COLOR,
                         linewidth=1.5 if gapped else 0.0)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    colorbar.set_label("Sharpe ratio (annualised, daily returns, rf = 0)")
    colorbar.ax.axhline(0.0, color=EQUITY_COLOR, linewidth=0.8)
    colorbar.outline.set_visible(False)

    # Ring the winner and label it, with the label turned away from the
    # nearest edges so it stays inside the plot.
    best_fast, best_slow = int(best["fast"]), int(best["slow"])
    ax.scatter([best_slow], [best_fast], s=170, facecolor="none",
               edgecolor=EQUITY_COLOR, linewidth=2.0, zorder=3)
    right = best_slow > np.median(slows)
    top = best_fast > np.median(fasts)
    ax.annotate(f"best  {best_fast} / {best_slow}\n"
                f"Sharpe {best['sharpe']:.2f}",
                xy=(best_slow, best_fast),
                xytext=(-14 if right else 14, -14 if top else 14),
                textcoords="offset points",
                ha="right" if right else "left",
                va="top" if top else "bottom",
                fontsize=9, color=EQUITY_COLOR, zorder=4,
                bbox={"boxstyle": "round,pad=0.3", "alpha": 0.9,
                      "facecolor": SURFACE_COLOR, "edgecolor": "none"})

    ax.set_xlabel("Slow SMA period (M1 bars)")
    ax.set_ylabel("Fast SMA period (M1 bars)")
    if slows.size <= MAX_TICKED_LENGTHS:
        ax.set_xticks(slows)
    if fasts.size <= MAX_TICKED_LENGTHS:
        ax.set_yticks(fasts)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    lookup = {(int(r.fast), int(r.slow)): r for r in results.itertuples()}

    def describe(x: float, y: float) -> str:
        """Toolbar text for the cell under the cursor."""
        f = int(fasts[np.abs(fasts - y).argmin()])
        s = int(slows[np.abs(slows - x).argmin()])
        row = lookup.get((f, s))
        if row is None:
            return f"fast {f}  slow {s}  (not tested: fast >= slow)"
        win = (f"{100 * row.win_rate:.1f}%" if row.trades else "n/a")
        return (f"fast {f}  slow {s}  Sharpe {row.sharpe:.2f}  "
                f"return {100 * row.total_return:+.2f}%  "
                f"max DD {100 * row.max_drawdown:.2f}%  "
                f"win {win}  trades {row.trades:,}")

    ax.format_coord = describe

    mode = "long only" if base.long_only else "long / short"
    blank = ""
    if np.ma.getmaskarray(sharpe).any():
        blank = (f"   blank: fast >= slow or < {min_trades} "
                 f"trade{'s' if min_trades != 1 else ''}")
    fig.suptitle(
        f"{SYMBOL} M1 SMA crossover: Sharpe ratio of {len(results):,} "
        f"pairs  |  {window.times[0]:%Y-%m-%d} -> "
        f"{window.times[-1]:%Y-%m-%d}\n"
        f"{mode}, leverage 1:{base.leverage:g}, "
        f"{base.spread / PIP:g} pip spread + "
        f"{base.commission / PIP:g} pip commission{blank}",
        fontsize=11)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse the command line; every default comes from the constants."""
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    parser = argparse.ArgumentParser(
        description="Grid-search the fast / slow SMA periods of the EURUSD "
                    "M1 crossover backtest and show the pair with the "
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
                        help="fast SMA periods in M1 bars, STOP inclusive "
                             "(default: %(default)s)")
    parser.add_argument("--slow-range", type=int, nargs=3,
                        default=SLOW_RANGE,
                        metavar=("START", "STOP", "STEP"),
                        help="slow SMA periods in M1 bars, STOP inclusive "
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
    base = Params(
        fast=fast_lengths[0], slow=slow_lengths[-1], unit=SMA_UNIT,
        long_only=args.long_only, capital=args.capital,
        leverage=args.leverage, spread=args.spread_pips * PIP,
        commission=args.commission_pips * PIP)

    test_start = datetime.combine(args.start, time(0), tzinfo=timezone.utc)
    test_end = datetime.combine(args.end + timedelta(days=1), time(0),
                                tzinfo=timezone.utc)
    # Warm-up sized for the slowest SMA of the grid, by the same rule as
    # the reference backtest.
    slowest_bars = max(slow_lengths)
    warmup_days = WARMUP_EXTRA_DAYS + math.ceil(
        slowest_bars / BARS_PER_DAY * 7 / 5 * WARMUP_SLACK)
    fetch_start = test_start - timedelta(days=warmup_days)
    print(f"[data] {SYMBOL} M1 {fetch_start:%Y-%m-%d} -> {args.end} UTC "
          f"({warmup_days} warm-up days for the slowest SMA)")

    try:
        m1 = download_m1(SYMBOL, fetch_start, test_end)
        window = make_window(m1, test_start, test_end, slowest_bars)
        began = perf_counter()
        results = run_grid(m1, window, fast_lengths, slow_lengths, base)
        elapsed = perf_counter() - began
        ranked = rank_pairs(results, args.min_trades)
        best = ranked.iloc[0]
        # The reference run uses the grid's window start, so it scores
        # the best pair on exactly the bars the grid did.
        reference = run_backtest(
            m1, window.times[0].to_pydatetime(), test_end,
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
          f"{int(best['slow'])} M1 bars, re-run through the reference "
          f"backtest")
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

    plot_sharpe_heatmap(results, best, window, fast_lengths, slow_lengths,
                        base, args.min_trades)
    plot_results(reference, metrics)
    plt.show()


if __name__ == "__main__":
    main()
