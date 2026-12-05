"""
equity_chart.py -- Account equity curve chart (Component: chart)

Three panels sharing the trade-number axis:

    equity     account equity after each trade (step line), running
               peak, starting capital, win / loss markers
    drawdown   % below the running peak
    R          result of each trade in R multiples

Day boundaries are drawn as dotted lines labelled with the date, so a
bad day reads as one cluster.

Invariants:
    - Pure rendering of the ledger from portfolio.simulate_account.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render straight to file

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chart_kit import config as kit_config

from bt_kit import config

WIN_COLOR = "#2e7d32"
LOSS_COLOR = "#c62828"


def plot_equity(ledger: pd.DataFrame, stats: dict, title_range: str,
                out_path: Path) -> None:
    """
    Save the equity / drawdown / R chart of a multi-day backtest.

    Parameters
    ----------
    ledger : pd.DataFrame
        Output of portfolio.simulate_account (at least one row).
    stats : dict
        Output of portfolio.account_summary.
    title_range : str
        First and last day, shown in the title.
    out_path : Path
        Destination PNG.
    """
    n = len(ledger)
    x = np.arange(n + 1)  # 0 = starting capital, k = after trade k
    equity = np.r_[config.STARTING_CAPITAL, ledger["equity"].to_numpy()]
    peak = np.maximum.accumulate(equity)
    drawdown = 100.0 * (peak - equity) / peak
    win = (ledger["pnl_usd"] > 0).to_numpy()

    fig, (eq_ax, dd_ax, r_ax) = plt.subplots(
        3, 1, figsize=(16, 10), sharex=True,
        gridspec_kw={"height_ratios": (3, 1, 1.3)})

    eq_ax.step(x, equity, where="post", color="black", linewidth=1.6,
               label="Equity")
    eq_ax.step(x, peak, where="post", color="grey", linestyle="--",
               linewidth=0.8,
               label="Running peak")
    eq_ax.axhline(config.STARTING_CAPITAL, color="steelblue",
                  linewidth=0.8, label="Starting capital")
    eq_ax.scatter(x[1:][win], equity[1:][win], color=WIN_COLOR, s=40,
                  zorder=3, label="Win")
    eq_ax.scatter(x[1:][~win], equity[1:][~win], color=LOSS_COLOR, s=25,
                  zorder=3, label="Loss")
    eq_ax.set_ylabel("Equity (USD)")
    eq_ax.legend(loc="lower left", fontsize=9)

    dd_ax.fill_between(x, 0, -drawdown, step="post", color=LOSS_COLOR,
                       alpha=0.35, linewidth=0)
    dd_ax.set_ylabel("Drawdown %")

    r_ax.bar(x[1:], ledger["r"], color=np.where(win, WIN_COLOR, LOSS_COLOR),
             width=0.7)
    r_ax.axhline(0, color="black", linewidth=0.6)
    r_ax.set_ylabel("Result (R)")
    r_ax.set_xlabel("Trade #")

    # Dotted line before the first trade of each day, labelled on top.
    days = pd.to_datetime(ledger["entry_time"]).dt.date.to_numpy()
    for k in np.flatnonzero(np.r_[True, days[1:] != days[:-1]]):
        for ax in (eq_ax, dd_ax, r_ax):
            ax.axvline(k + 0.5, color="grey", linestyle=":", linewidth=0.7)
        eq_ax.annotate(f"{days[k]:%m-%d}", (k + 0.6, 1.0),
                       xycoords=("data", "axes fraction"), fontsize=8,
                       va="top", color="grey")
    for ax in (eq_ax, dd_ax, r_ax):
        ax.grid(alpha=0.25)

    fig.suptitle(
        f"{kit_config.SYMBOL} M1  S01 EMA trend-following pullback  |  "
        f"{title_range}\n"
        f"{stats['starting_capital']:,.0f} USD start, "
        f"{stats['risk_pct']:g}% risk per trade (compounding)  ->  "
        f"{stats['final_equity']:,.2f} USD "
        f"({stats['return_pct']:+.1f}%)   "
        f"{stats['trades_taken']} trades, {stats['wins']} W / "
        f"{stats['losses']} L   max DD {stats['max_drawdown_pct']:.1f}%   "
        f"PF {stats['profit_factor']:.2f}   winning weeks "
        f"{stats['winning_weeks']}/{stats['weeks']}   risk rules "
        f"{'ON' if stats['risk_rules'] else 'OFF'}",
        fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=kit_config.DPI)
    plt.close(fig)
