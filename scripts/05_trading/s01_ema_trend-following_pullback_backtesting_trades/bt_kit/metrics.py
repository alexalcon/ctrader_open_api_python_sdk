"""
metrics.py -- Trade table and performance summary (Component: metrics)

Flattens Trade objects into a table and summarises them in R multiples,
the natural unit of a fixed-RR strategy: position size is a constant
risk per trade, so R is what compounds.

Invariants:
    - Pure functions of the trade list; no I/O.
    - Every figure is net of spread and commission.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bt_kit.planner import Skip
from bt_kit.simulator import Trade


def trades_frame(trades: list[Trade]) -> pd.DataFrame:
    """
    Return one row per trade with plan, setup and outcome columns.

    Parameters
    ----------
    trades : list of Trade
        Closed trades.

    Returns
    -------
    pd.DataFrame
        Empty (with no columns) when there are no trades.
    """
    rows = []
    for n, tr in enumerate(trades, start=1):
        p, s = tr.plan, tr.plan.setup
        rows.append({
            "trade": n,
            "side": "LONG" if p.direction > 0 else "SHORT",
            "signal_time": p.signal_time,
            "entry_time": p.entry_time,
            "entry": p.entry,
            "sl": p.sl,
            "tp": p.tp,
            "planned_rr": p.rr,
            "risk_pips": p.risk_pips,
            "tp_source": p.tp_source,
            "room_rr": p.room_rr,
            "stop_widened": p.stop_widened,
            "a": s.a,
            "b": s.b,
            "c": s.c,
            "exit_time": tr.exit_time,
            "exit_price": tr.exit_price,
            "exit_reason": tr.exit_reason,
            "bars_held": tr.exit_i - p.entry_i + 1,
            "pips": tr.pips,
            "r": tr.r_multiple,
        })
    return pd.DataFrame(rows)


def skips_frame(skips: list[Skip]) -> pd.DataFrame:
    """Return one row per rejected setup with its reason."""
    return pd.DataFrame([{"signal_time": s.signal_time,
                          "side": "LONG" if s.direction > 0 else "SHORT",
                          "reason": s.reason} for s in skips])


def summary(trades: list[Trade]) -> dict:
    """
    Summarise a trade list in R multiples.

    Parameters
    ----------
    trades : list of Trade
        Closed trades.

    Returns
    -------
    dict
        trades, wins, win_rate, avg_planned_rr, breakeven_win_rate,
        total_r, expectancy_r, profit_factor, max_drawdown_r,
        total_pips. Empty-list values are 0 / NaN.
    """
    r = np.array([t.r_multiple for t in trades], dtype=float)
    rr = np.array([t.plan.rr for t in trades], dtype=float)
    if r.size == 0:
        return {"trades": 0}
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    equity = np.cumsum(r)
    drawdown = np.maximum.accumulate(np.maximum(equity, 0.0)) - equity
    return {
        "trades": int(r.size),
        "wins": int((r > 0).sum()),
        "win_rate": float((r > 0).mean()),
        "avg_planned_rr": float(rr.mean()),
        # With an average RR of k, a win rate above 1 / (1 + k) is
        # profitable before costs; the gap to win_rate is the edge.
        "breakeven_win_rate": float(1.0 / (1.0 + rr.mean())),
        "total_r": float(r.sum()),
        "expectancy_r": float(r.mean()),
        "profit_factor": float(gains / losses) if losses > 0 else np.inf,
        "max_drawdown_r": float(drawdown.max()),
        "total_pips": float(sum(t.pips for t in trades)),
    }
