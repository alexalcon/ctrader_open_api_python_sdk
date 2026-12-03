"""
chart.py -- M1 day chart with S01 regimes (Component: chart)

Draws the m1_data_research day chart (M1 candles, EMA 200 / EMA 20, HTF
support/resistance zones, RSI) and overlays the S01 classifier output:

    price panel   vertical bands over BULL (green) / BEAR (magenta)
                  regions; light = HIGH, dark = VERY_HIGH, with a
                  ribbon and a label per region along the top edge
    score panel   signed suitability score (+ bull, - bear) with the
                  HIGH and VERY_HIGH thresholds
    RSI panel     unchanged from the original chart

Invariants:
    - Pure rendering: no feature or classification logic here.
    - Regime colours stay apart from the zone colours (orange / teal)
      and from the red EMA 200, so the two layers read independently.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render straight to file

import mplfinance as mpf
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from chart_kit import config as kit_config
from chart_kit.chart import LABEL_MARGIN, ROLE_COLOR, _draw_zones
from chart_kit.levels import LevelMap

from s01_kit import config
from s01_kit.classifier import Region

REGIME_COLOR = {"BULL": "#2e7d32", "BEAR": "#ad1457"}
LEVEL_ALPHA = {"HIGH": 0.09, "VERY_HIGH": 0.20}
RIBBON = (0.965, 1.0)  # ribbon height, in price-axis fractions


def day_slice(frame: pd.DataFrame, day: date) -> pd.DataFrame:
    """Return the chart day's rows, tz-naive in CHART_TZ."""
    local = frame.tz_convert(kit_config.CHART_TZ)
    return local[local.index.date == day].tz_localize(None)


def _draw_regions(ax, labels: pd.DataFrame, regions: list[Region]) -> None:
    """
    Shade each region by bar, with its level, and label it on top.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Price panel; x positions are bar indices.
    labels : pd.DataFrame
        Day slice of the classifier output.
    regions : list of Region
        Regions found on the same day slice.
    """
    top = blended_transform_factory(ax.transData, ax.transAxes)
    level = labels["regime_level"].to_numpy()
    for region in regions:
        color = REGIME_COLOR[region.regime]
        # Split the region into runs of equal level so a trend that
        # strengthens shows the VERY_HIGH stretch darker.
        start = region.i0
        for i in range(region.i0 + 1, region.i1 + 2):
            if i <= region.i1 and level[i] == level[start]:
                continue
            ax.axvspan(start - 0.5, i - 0.5, color=color, linewidth=0,
                       alpha=LEVEL_ALPHA[level[start]], zorder=0)
            ax.axvspan(start - 0.5, i - 0.5, *RIBBON, color=color,
                       linewidth=0, alpha=3 * LEVEL_ALPHA[level[start]])
            start = i

        arrow = "▲" if region.regime == "BULL" else "▼"
        text = (f"{arrow} {region.regime} {region.peak_level}\n"
                f"{region.start:%H:%M}-{region.end:%H:%M}  "
                f"avg {region.mean_score:.0f} / max {region.peak_score:.0f}")
        ax.text((region.i0 + region.i1) / 2, RIBBON[0] - 0.005, text,
                transform=top, ha="center", va="top", fontsize=8.5,
                color=color, fontweight="bold")


def _draw_score_panel(ax, labels: pd.DataFrame) -> None:
    """Fill the signed suitability score and draw the level thresholds."""
    x = np.arange(len(labels))
    signed = labels["signed_score"].to_numpy()
    in_regime = (labels["regime"] != "NONE").to_numpy()
    for sign, regime in ((1, "BULL"), (-1, "BEAR")):
        side = signed * sign > 0
        ax.fill_between(x, 0, signed, where=side, color=REGIME_COLOR[regime],
                        alpha=0.15, linewidth=0)
        ax.fill_between(x, 0, signed, where=side & in_regime,
                        color=REGIME_COLOR[regime], alpha=0.45,
                        linewidth=0)
    levels = dict(config.LEVELS)
    for bound, style in ((levels["HIGH"], "--"),
                         (levels["VERY_HIGH"], "-")):
        for sign in (1, -1):
            ax.axhline(sign * bound, color="grey", linestyle=style,
                       linewidth=0.7)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylim(-100, 100)
    ax.set_yticks([-levels["VERY_HIGH"], -levels["HIGH"], 0,
                   levels["HIGH"], levels["VERY_HIGH"]])


def plot_regimes(m1: pd.DataFrame, labels: pd.DataFrame,
                 regions: list[Region], day: date, level_map: LevelMap,
                 out_path: Path) -> int:
    """
    Save the M1 chart of one day with HTF zones and S01 regimes.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV with ema_fast, ema_slow and rsi (warm-up included).
    labels : pd.DataFrame
        Classifier output for the chart day, tz-naive in CHART_TZ.
    regions : list of Region
        Regions found on `labels`.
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
        If there are no bars for `day` or labels do not match the bars.
    """
    bars = day_slice(m1, day)
    if bars.empty:
        raise ValueError(f"no {kit_config.SYMBOL} M1 bars on {day}")
    if not bars.index.equals(labels.index):
        raise ValueError("labels and M1 bars are not aligned")

    n = len(bars)
    score_panel, rsi_panel = 1, 2
    addplots = [
        mpf.make_addplot(bars["ema_slow"], color="red", width=2.4),
        mpf.make_addplot(bars["ema_fast"], color="blue", width=0.8),
        mpf.make_addplot(labels["signed_score"], panel=score_panel,
                         color="black", width=0.7,
                         ylabel="S01 score\n+bull / -bear"),
        mpf.make_addplot(bars["rsi"], panel=rsi_panel, color="purple",
                         width=0.8, ylabel=f"RSI {kit_config.RSI_LENGTH}",
                         ylim=(0, 100)),
        mpf.make_addplot([kit_config.RSI_OVERBOUGHT] * n, panel=rsi_panel,
                         color="grey", linestyle="--", width=0.7),
        mpf.make_addplot([kit_config.RSI_OVERSOLD] * n, panel=rsi_panel,
                         color="grey", linestyle="--", width=0.7),
    ]

    regime = "   ".join(f"{tf} {r}" for tf, r in level_map.regime.items())
    atr_pips = level_map.atr_d1 / kit_config.PIP
    title = (f"{kit_config.SYMBOL}  M1  -  {day.strftime('%A %d %b %Y')}  "
             f"({kit_config.CHART_TZ}, bid)   |   S01 EMA trend-following "
             f"pullback: regime classifier (HIGH / VERY_HIGH only)\n"
             f"HTF swing regime:  {regime}      "
             f"D1 ATR {kit_config.ATR_LENGTH}: {atr_pips:.0f} pips")
    fig, axes = mpf.plot(
        bars,
        type="candle",
        style="yahoo",
        addplot=addplots,
        panel_ratios=(5, 1.4, 1),
        figsize=(kit_config.FIGSIZE[0], kit_config.FIGSIZE[1] + 3),
        ylabel="Price",
        datetime_format="%H:%M",
        tight_layout=True,
        warn_too_much_data=n + 1,
        returnfig=True,
    )
    price_ax, score_ax, rsi_ax = axes[0], axes[2], axes[4]
    fig.suptitle(title, y=0.997, fontsize=13, fontweight="bold")
    price_ax.set_xlim(-1, n * (1 + LABEL_MARGIN) + 1)

    # Same fixed view as the original chart; extra headroom on top keeps
    # the regime ribbon and labels clear of the candles.
    pad = kit_config.VIEW_PAD_ATR * level_map.atr_d1
    y_low = min(bars["low"].min(), level_map.ref_price) - pad
    y_high = max(bars["high"].max(), level_map.ref_price) + 1.6 * pad
    price_ax.set_ylim(y_low, y_high)
    _draw_zones(price_ax, level_map, y_low, y_high, n)
    _draw_regions(price_ax, labels, regions)
    _draw_score_panel(score_ax, labels)

    # One x tick per hour at each hour's first bar.
    hour_starts = bars.index.floor("h")
    first_of_hour = ~hour_starts.duplicated()
    positions = [i for i, keep in enumerate(first_of_hour) if keep]
    tick_labels = [t.strftime("%H:00") for t in hour_starts[first_of_hour]]
    for ax in axes:
        ax.set_xticks(positions)
        ax.grid(axis="x", alpha=0.3)
    rsi_ax.set_xticklabels(tick_labels, rotation=0)
    rsi_ax.set_yticks([kit_config.RSI_OVERSOLD, 50,
                       kit_config.RSI_OVERBOUGHT])

    legend = [
        Line2D([], [], color="red", linewidth=2.4,
               label=f"EMA {kit_config.EMA_SLOW}"),
        Line2D([], [], color="blue", linewidth=0.8,
               label=f"EMA {kit_config.EMA_FAST}"),
        Line2D([], [], color="black", linestyle=":",
               label="Open ref. price"),
        Patch(color=ROLE_COLOR["resistance"], alpha=0.3,
              label="Resistance zone (HTF)"),
        Patch(color=ROLE_COLOR["support"], alpha=0.3,
              label="Support zone (HTF)"),
        Patch(color=ROLE_COLOR["pivot"], alpha=0.3,
              label="Pivot zone (opened inside)"),
        Patch(color=REGIME_COLOR["BULL"], alpha=LEVEL_ALPHA["HIGH"] * 2,
              label="S01 bullish trend - HIGH"),
        Patch(color=REGIME_COLOR["BULL"], alpha=LEVEL_ALPHA["VERY_HIGH"] * 2,
              label="S01 bullish trend - VERY_HIGH"),
        Patch(color=REGIME_COLOR["BEAR"], alpha=LEVEL_ALPHA["HIGH"] * 2,
              label="S01 bearish trend - HIGH"),
        Patch(color=REGIME_COLOR["BEAR"], alpha=LEVEL_ALPHA["VERY_HIGH"] * 2,
              label="S01 bearish trend - VERY_HIGH"),
    ]
    price_ax.legend(handles=legend, loc="lower left", fontsize=9, ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=kit_config.DPI)
    return n
