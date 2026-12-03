"""
chart.py -- M1 day chart with HTF zones (Component: chart)

Renders one chart day: M1 candles, EMA 200 (thick red) and EMA 20
(thin blue), an RSI panel, and the HTF support/resistance zones from a
LevelMap. Zones that sit outside the visible price range are listed as
off-chart obstacles with their distance in pips.

Invariants:
    - Pure rendering: no data download and no level logic here.
    - Zone opacity encodes confluence (1, 2 or 3 agreeing timeframes),
      colour encodes the role at the open.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render straight to file

import mplfinance as mpf
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from chart_kit import config
from chart_kit.levels import LevelMap, Zone

# Blank space right of the last candle, as a fraction of the bar count,
# reserved for zone labels so they never cover price action.
LABEL_MARGIN = 0.09

ROLE_COLOR = {
    "resistance": "#e65100",  # orange: kept apart from the red EMA 200
    "support": "#00897b",  # teal: kept apart from the green candles
    "pivot": "#6d4c41",  # brown: price opened inside the zone
}
CONFLUENCE_ALPHA = {1: 0.10, 2: 0.20, 3: 0.32}


def _day_slice(bars: pd.DataFrame, day: date) -> pd.DataFrame:
    """Return the chart day's bars, tz-naive in CHART_TZ for mplfinance."""
    local = bars.tz_convert(config.CHART_TZ)
    return local[local.index.date == day].tz_localize(None)


def _zone_label(zone: Zone, ref_price: float) -> str:
    """Short label: role letter, timeframes, tags, distance in pips."""
    pips = (zone.mid - ref_price) / config.PIP
    parts = [zone.role[0].upper(), "+".join(zone.timeframes)]
    if zone.tags:
        parts.append("/".join(zone.tags))
    parts.append(f"{zone.mid:.5f}")
    parts.append(f"({pips:+.0f}p)")
    return "  ".join(parts)


def _draw_zones(ax, level_map: LevelMap, y_low: float, y_high: float,
                n_bars: int) -> None:
    """
    Shade visible zones and list the nearest hidden ones at the edges.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Main price panel.
    level_map : LevelMap
        Zones to draw.
    y_low, y_high : float
        Visible price range of the panel.
    n_bars : int
        Number of candles; x positions are bar indices in mplfinance.
    """
    hidden_above, hidden_below = [], []
    for zone in level_map.zones:
        if zone.low > y_high:
            hidden_above.append(zone)
            continue
        if zone.high < y_low:
            hidden_below.append(zone)
            continue
        color = ROLE_COLOR[zone.role]
        ax.axhspan(zone.low, zone.high, color=color,
                   alpha=CONFLUENCE_ALPHA[zone.confluence], zorder=0,
                   linewidth=0)
        ax.text(n_bars * (1 + LABEL_MARGIN), zone.mid, _zone_label(zone,
                level_map.ref_price), color=color, fontsize=9,
                ha="right", va="center", fontweight="bold")

    # Off-chart obstacles: only the closest on each side matters for the
    # day, listed so the reader knows where the next wall is.
    ref = level_map.ref_price
    if hidden_above:
        zone = min(hidden_above, key=lambda z: z.low)
        ax.text(n_bars * (1 + LABEL_MARGIN), y_high, "▲ next " +
                _zone_label(zone, ref), color=ROLE_COLOR[zone.role],
                fontsize=9, ha="right", va="top")
    if hidden_below:
        zone = max(hidden_below, key=lambda z: z.high)
        ax.text(n_bars * (1 + LABEL_MARGIN), y_low, "▼ next " +
                _zone_label(zone, ref), color=ROLE_COLOR[zone.role],
                fontsize=9, ha="right", va="bottom")

    # Reference price: where the roles were assigned.
    ax.axhline(ref, color="black", linestyle=":", linewidth=0.8)


def plot_day(m1: pd.DataFrame, day: date, level_map: LevelMap,
             out_path: Path) -> int:
    """
    Save the M1 chart of one day with EMAs, RSI and HTF zones.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV with ema_fast, ema_slow and rsi columns.
    day : date
        Chart day in CHART_TZ.
    level_map : LevelMap
        HTF context built as of the day start.
    out_path : Path
        Destination PNG.

    Returns
    -------
    int
        Number of candles drawn.

    Raises
    ------
    ValueError
        If there are no bars for `day` (weekend, holiday, bad cache).
    """
    day_bars = _day_slice(m1, day)
    if day_bars.empty:
        raise ValueError(f"no {config.SYMBOL} M1 bars on {day}")

    rsi_panel = 1
    n = len(day_bars)
    addplots = [
        mpf.make_addplot(day_bars["ema_slow"], color="red", width=2.4),
        mpf.make_addplot(day_bars["ema_fast"], color="blue", width=0.8),
        mpf.make_addplot(day_bars["rsi"], panel=rsi_panel, color="purple",
                         width=0.8, ylabel=f"RSI {config.RSI_LENGTH}",
                         ylim=(0, 100)),
        mpf.make_addplot([config.RSI_OVERBOUGHT] * n, panel=rsi_panel,
                         color="grey", linestyle="--", width=0.7),
        mpf.make_addplot([config.RSI_OVERSOLD] * n, panel=rsi_panel,
                         color="grey", linestyle="--", width=0.7),
    ]

    regime = "   ".join(f"{tf} {r}" for tf, r in level_map.regime.items())
    atr_pips = level_map.atr_d1 / config.PIP
    title = (f"{config.SYMBOL}  M1  -  {day.strftime('%A %d %b %Y')}  "
             f"({config.CHART_TZ}, bid)\n"
             f"HTF swing regime:  {regime}      "
             f"D1 ATR {config.ATR_LENGTH}: {atr_pips:.0f} pips")
    fig, axes = mpf.plot(
        day_bars,
        type="candle",
        style="yahoo",
        addplot=addplots,
        panel_ratios=(4, 1),
        figsize=config.FIGSIZE,
        ylabel="Price",
        datetime_format="%H:%M",
        tight_layout=True,
        warn_too_much_data=n + 1,
        returnfig=True,
    )
    price_ax, rsi_ax = axes[0], axes[2]
    # Title above the axes: inside them it would cover the top zone.
    fig.suptitle(title, y=0.995, fontsize=13, fontweight="bold")
    price_ax.set_xlim(-1, n * (1 + LABEL_MARGIN) + 1)

    # Fix the view to the day's range plus a small ATR pad before adding
    # zones, so far-away zones cannot stretch the axis and squash the
    # candles; those are reported as off-chart obstacles instead.
    pad = config.VIEW_PAD_ATR * level_map.atr_d1
    y_low = min(day_bars["low"].min(), level_map.ref_price) - pad
    y_high = max(day_bars["high"].max(), level_map.ref_price) + pad
    price_ax.set_ylim(y_low, y_high)
    _draw_zones(price_ax, level_map, y_low, y_high, n)

    # One x tick per hour at each hour's first bar. Labels use the hour
    # itself: the first bar can be late (e.g. 22:01 after the rollover).
    hour_starts = day_bars.index.floor("h")
    first_of_hour = ~hour_starts.duplicated()
    positions = [i for i, keep in enumerate(first_of_hour) if keep]
    labels = [t.strftime("%H:00") for t in hour_starts[first_of_hour]]
    for ax in axes:
        ax.set_xticks(positions)
        ax.grid(axis="x", alpha=0.3)
    rsi_ax.set_xticklabels(labels, rotation=0)
    rsi_ax.set_yticks([config.RSI_OVERSOLD, 50, config.RSI_OVERBOUGHT])

    legend = [
        Line2D([], [], color="red", linewidth=2.4,
               label=f"EMA {config.EMA_SLOW}"),
        Line2D([], [], color="blue", linewidth=0.8,
               label=f"EMA {config.EMA_FAST}"),
        Line2D([], [], color="black", linestyle=":",
               label="Open ref. price"),
        Patch(color=ROLE_COLOR["resistance"], alpha=0.3,
              label="Resistance zone"),
        Patch(color=ROLE_COLOR["support"], alpha=0.3, label="Support zone"),
        Patch(color=ROLE_COLOR["pivot"], alpha=0.3,
              label="Pivot zone (opened inside)"),
        Patch(color="grey", alpha=0.0,
              label="Opacity = TFs agreeing (1-3)"),
    ]
    price_ax.legend(handles=legend, loc="upper left", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=config.DPI)
    return n
