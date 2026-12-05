"""
chart.py -- M1 day chart with S01 backtest trades (Component: chart)

Draws the Stage 04 S01 regime chart (M1 candles, EMA 200 / EMA 20, HTF
zones, BULL / BEAR regime shading, signed score) and overlays every
simulated trade:

    risk box    red band entry -> SL, from the fill to the exit bar
    reward box  green band entry -> TP, same span
    markers     ▲ / ▼ at the fill, ✕ at the exit, A-B-C of the setup
    label       trade number, planned RR, target source and result in R

Invariants:
    - Pure rendering: no trade logic here.
    - Short SL / TP are ask prices drawn on a bid chart; the offset is
      the spread (0.2 pip), invisible at this scale.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render straight to file

import mplfinance as mpf
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from chart_kit import config as kit_config
from chart_kit.chart import LABEL_MARGIN, _draw_zones
from chart_kit.levels import LevelMap
from s01_kit.chart import (REGIME_COLOR, _draw_regions, _draw_score_panel,
                           day_slice)
from s01_kit.classifier import Region

from bt_kit import config
from bt_kit.simulator import Trade

RISK_COLOR = "#e53935"
REWARD_COLOR = "#43a047"
SETUP_COLOR = "#6a1b9a"


def _draw_trade(ax, n: int, trade: Trade, first_i: int) -> None:
    """
    Draw one trade's bracket, markers and label on the price panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Price panel; x positions are day bar indices.
    n : int
        Trade number shown in the label.
    trade : Trade
        Closed trade; its bar positions index the FULL frame.
    first_i : int
        Full-frame position of the day's first bar.
    """
    p, s = trade.plan, trade.plan.setup
    x0, x1 = p.entry_i - first_i - 0.5, trade.exit_i - first_i + 0.5
    width = max(x1 - x0, 1.0)
    ax.add_patch(Rectangle((x0, min(p.entry, p.sl)), width,
                           abs(p.entry - p.sl), color=RISK_COLOR,
                           alpha=0.22, linewidth=0, zorder=1))
    ax.add_patch(Rectangle((x0, min(p.entry, p.tp)), width,
                           abs(p.tp - p.entry), color=REWARD_COLOR,
                           alpha=0.18, linewidth=0, zorder=1))
    for level, color in ((p.sl, RISK_COLOR), (p.tp, REWARD_COLOR),
                         (p.entry, "black")):
        ax.hlines(level, x0, x0 + width, color=color, linewidth=1.1,
                  zorder=3)

    long = p.direction > 0
    ax.scatter(p.entry_i - first_i, p.entry, marker="^" if long else "v",
               s=140, color=REWARD_COLOR if long else RISK_COLOR,
               edgecolor="black", zorder=5)
    ax.scatter(trade.exit_i - first_i, trade.exit_price, marker="X", s=110,
               color="gold" if trade.r_multiple > 0 else "black",
               edgecolor="black", zorder=5)

    # A-B-C of the setup, so the stop anchor and the impulse are visible.
    for label, price, x in (("C", s.c, s.signal_i), ("B", s.b, s.touch_i)):
        ax.annotate(label, (x - first_i, price), fontsize=8,
                    color=SETUP_COLOR, fontweight="bold", ha="center",
                    va="top" if (label == "C") == long else "bottom")

    text = (f"#{n} {'L' if long else 'S'}  RR {p.rr:.1f}  "
            f"{p.tp_source}\n{trade.exit_reason}  {trade.r_multiple:+.2f}R"
            f"  ({trade.pips:+.1f} pips)")
    ax.annotate(text, (x0, p.tp), xytext=(0, 4 if long else -4),
                textcoords="offset points", fontsize=8,
                va="bottom" if long else "top",
                color="black", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white",
                      "ec": "grey", "alpha": 0.85})


def plot_trades(m1: pd.DataFrame, labels: pd.DataFrame,
                regions: list[Region], trades: list[Trade], day: date,
                level_map: LevelMap, first_i: int, stats: dict,
                out_path: Path) -> int:
    """
    Save the M1 chart of one day with regimes, zones and trades.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV with ema_fast, ema_slow and rsi (warm-up included).
    labels : pd.DataFrame
        Classifier output for the chart day, tz-naive in CHART_TZ.
    regions : list of Region
        Regions found on `labels`.
    trades : list of Trade
        Trades of the day.
    day : date
        Chart day in CHART_TZ.
    level_map : LevelMap
        HTF context built as of the day start.
    first_i : int
        Full-frame position of the day's first bar.
    stats : dict
        Output of metrics.summary, shown in the title.
    out_path : Path
        Destination PNG.

    Returns
    -------
    int
        Number of candles drawn.
    """
    bars = day_slice(m1, day)
    n = len(bars)
    addplots = [
        mpf.make_addplot(bars["ema_slow"], color="red", width=2.4),
        mpf.make_addplot(bars["ema_fast"], color="blue", width=0.8),
        mpf.make_addplot(labels["signed_score"], panel=1, color="black",
                         width=0.7, ylabel="S01 score\n+bull / -bear"),
    ]
    result = (f"{stats['trades']} trades, {stats['wins']} wins, "
              f"{stats['total_r']:+.2f}R, {stats['total_pips']:+.1f} pips"
              if stats.get("trades") else "no trades")
    title = (f"{kit_config.SYMBOL}  M1  -  {day.strftime('%A %d %b %Y')}  "
             f"(UTC, bid)   |   S01 EMA trend-following pullback: "
             f"backtest trades ({config.RR_MIN:g} <= RR <= "
             f"{config.RR_MAX:g}, entries in "
             f"{'/'.join(config.ENTRY_LEVELS)})\n{result}")
    fig, axes = mpf.plot(
        bars, type="candle", style="yahoo", addplot=addplots,
        panel_ratios=(5, 1.2),
        figsize=(kit_config.FIGSIZE[0], kit_config.FIGSIZE[1] + 2),
        ylabel="Price", datetime_format="%H:%M", tight_layout=True,
        warn_too_much_data=n + 1, returnfig=True,
    )
    price_ax, score_ax = axes[0], axes[2]
    fig.suptitle(title, y=0.997, fontsize=13, fontweight="bold")
    price_ax.set_xlim(-1, n * (1 + LABEL_MARGIN) + 1)

    # View covers the day's range plus every trade's SL and TP.
    levels = [lv for t in trades for lv in (t.plan.sl, t.plan.tp)]
    pad = kit_config.VIEW_PAD_ATR * level_map.atr_d1
    y_low = min([bars["low"].min(), level_map.ref_price] + levels) - pad
    y_high = (max([bars["high"].max(), level_map.ref_price] + levels)
              + 1.6 * pad)
    price_ax.set_ylim(y_low, y_high)
    _draw_zones(price_ax, level_map, y_low, y_high, n)
    _draw_regions(price_ax, labels, regions)
    _draw_score_panel(score_ax, labels)
    for k, trade in enumerate(trades, start=1):
        _draw_trade(price_ax, k, trade, first_i)

    hour_starts = bars.index.floor("h")
    first_of_hour = ~hour_starts.duplicated()
    positions = [i for i, keep in enumerate(first_of_hour) if keep]
    for ax in axes:
        ax.set_xticks(positions)
        ax.grid(axis="x", alpha=0.3)
    score_ax.set_xticklabels(
        [t.strftime("%H:00") for t in hour_starts[first_of_hour]])

    legend = [
        Line2D([], [], color="red", linewidth=2.4,
               label=f"EMA {kit_config.EMA_SLOW}"),
        Line2D([], [], color="blue", linewidth=0.8,
               label=f"EMA {kit_config.EMA_FAST}"),
        Patch(color=REGIME_COLOR["BULL"], alpha=0.2, label="S01 BULL"),
        Patch(color=REGIME_COLOR["BEAR"], alpha=0.2, label="S01 BEAR"),
        Patch(color=RISK_COLOR, alpha=0.3, label="Risk (entry -> SL)"),
        Patch(color=REWARD_COLOR, alpha=0.3, label="Reward (entry -> TP)"),
        Line2D([], [], marker="X", color="gold", markeredgecolor="black",
               linestyle="", label="Exit (gold win / black loss)"),
    ]
    price_ax.legend(handles=legend, loc="lower left", fontsize=9, ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=kit_config.DPI)
    return n
