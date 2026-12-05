"""
portfolio.py -- Account and weekly performance summary (Component: metrics)

Summarises the ledger and the weekly rows produced by risk.RiskManager:
account growth, drawdown, streaks and, for the winning-week objective,
how many weeks closed green.

Invariants:
    - Pure functions of the ledger; no I/O, no sizing (that is risk.py).
    - Dollar figures are net of spread and commission.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bt_kit import config


def _max_streak(flags: np.ndarray) -> int:
    """Longest run of True values."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def account_summary(ledger: pd.DataFrame, weeks: pd.DataFrame,
                    capital: float) -> dict:
    """
    Summarise the simulated account.

    Parameters
    ----------
    ledger : pd.DataFrame
        RiskManager.ledger rows (taken trades only).
    weeks : pd.DataFrame
        RiskManager.week_rows().
    capital : float
        Starting equity, USD.

    Returns
    -------
    dict
        Capital, final equity, return, drawdown, streak and weekly
        figures.
    """
    pnl = ledger["pnl_usd"] if len(ledger) else pd.Series(dtype=float)
    final = float(ledger["equity"].iloc[-1]) if len(ledger) else capital
    losses = -pnl[pnl < 0].sum()
    return {
        "starting_capital": capital,
        "risk_pct": config.RISK_PCT,
        "risk_rules": config.RISK_RULES,
        "trades_taken": int(len(ledger)),
        "trades_blocked": int(weeks["blocked"].sum()),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl <= 0).sum()),
        "final_equity": final,
        "net_profit": final - capital,
        "return_pct": 100.0 * (final / capital - 1.0),
        "max_drawdown_pct": float(ledger["drawdown_pct"].max())
        if len(ledger) else 0.0,
        "min_equity": float(min(ledger["equity"].min(), capital))
        if len(ledger) else capital,
        "best_trade_usd": float(pnl.max()) if len(pnl) else 0.0,
        "worst_trade_usd": float(pnl.min()) if len(pnl) else 0.0,
        "max_consecutive_losses": _max_streak((pnl <= 0).to_numpy()),
        "profit_factor": float(pnl[pnl > 0].sum() / losses)
        if losses > 0 else np.inf,
        "weeks": int(len(weeks)),
        "winning_weeks": int((weeks["pnl_usd"] > 0).sum()),
        "worst_week_pct": float(weeks["return_pct"].min()),
        "best_week_pct": float(weeks["return_pct"].max()),
    }
