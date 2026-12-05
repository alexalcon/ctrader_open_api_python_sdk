"""
simulator.py -- Bar-by-bar M1 trade replay (Component: order_manager)

Walks the chart day one M1 bar at a time, exactly as a live loop would:
while flat it feeds the pullback scanner and turns setups into plans;
while in a position it checks the bracket (SL / TP) and the management
exits on every bar.

Exit priority inside one bar (all prices in the fill's price space):
    1. Bar opens at or after FLAT_TIME         -> 'eod' at the open
    2. Open already beyond SL / TP (gap)       -> fill at the open
    3. SL and TP both inside the bar           -> SL (SAME_BAR_STOP_FIRST)
    4. SL or TP inside the bar                 -> fill at the level
    5. Regime flipped to the opposite trend    -> 'regime_flip' at close
    6. Last bar of the day                     -> 'eod' at the close

Invariants:
    - One position at a time; no new setup is scanned while in a trade.
    - With a RiskManager, every plan is approved (and sized) before the
      fill; a blocked plan is recorded as a Skip and the scanner keeps
      looking, exactly as a live loop would.
    - The fill bar's own range is checked: the order is live from its
      open.
    - Costs: spread through the fill price spaces, commission on the
      result in pips.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from chart_kit import config as kit_config
from chart_kit.levels import LevelMap

from bt_kit import config
from bt_kit.planner import PIP, Skip, TradePlan, plan_trade
from bt_kit.signals import PullbackScanner, TrendView

if TYPE_CHECKING:  # risk.py imports Trade from here
    from bt_kit.risk import Approval, RiskManager


@dataclass(frozen=True)
class Trade:
    """A closed trade: the plan plus how and where it ended."""

    plan: TradePlan
    exit_time: pd.Timestamp
    exit_i: int
    exit_price: float  # long: bid; short: ask
    exit_reason: str  # 'tp' | 'sl' | 'tp_gap' | 'sl_gap' | ...
    pips: float  # net of commission
    r_multiple: float  # pips / planned risk in pips


def day_positions(index: pd.DatetimeIndex, day: date) -> np.ndarray:
    """Positions of the bars that belong to `day` in CHART_TZ."""
    local = index.tz_convert(kit_config.CHART_TZ)
    return np.flatnonzero(local.date == day)


def _close_trade(plan: TradePlan, j: int, x_exit: float, reason: str,
                 index: pd.DatetimeIndex) -> Trade:
    """Book a trade closed at trend-space price `x_exit` on bar j."""
    d = plan.direction
    pips = (x_exit - d * plan.entry) / PIP - config.COMMISSION_PIPS
    return Trade(plan, index[j], j, d * x_exit, reason, pips,
                 pips / plan.risk_pips)


def _manage(plan: TradePlan, j: int, v: TrendView, shift: float,
            regime: np.ndarray, index: pd.DatetimeIndex,
            last_i: int) -> Trade | None:
    """
    Check the open position on bar j; return the Trade if it closed.

    Parameters
    ----------
    plan : TradePlan
        The open position.
    j : int
        Bar position being checked.
    v : TrendView
        Trend-space bid prices for the plan direction.
    shift : float
        Offset from trend-space bid to the exit price space (0 for a
        long, -spread for a short).
    regime : np.ndarray
        Per-bar regime, +1 / -1 / 0.
    index : pd.DatetimeIndex
        Bar open times of the full frame.
    last_i : int
        Position of the day's last bar.

    Returns
    -------
    Trade or None
    """
    d = plan.direction
    sl, tp = d * plan.sl, d * plan.tp
    op, hi, lo, cl = (v.open[j] + shift, v.high[j] + shift,
                      v.low[j] + shift, v.close[j] + shift)

    if index[j].time() >= config.FLAT_TIME:
        return _close_trade(plan, j, op, "eod", index)
    if op <= sl:
        return _close_trade(plan, j, op, "sl_gap", index)
    if op >= tp:
        return _close_trade(plan, j, op, "tp_gap", index)

    hit_sl, hit_tp = lo <= sl, hi >= tp
    if hit_sl and (not hit_tp or config.SAME_BAR_STOP_FIRST):
        return _close_trade(plan, j, sl, "sl", index)
    if hit_tp:
        return _close_trade(plan, j, tp, "tp", index)
    if config.EXIT_ON_REGIME_FLIP and regime[j] == -d:
        return _close_trade(plan, j, cl, "regime_flip", index)
    if j == last_i:
        return _close_trade(plan, j, cl, "eod", index)
    return None


def run_day(m1: pd.DataFrame, regime: np.ndarray, entry_ok: np.ndarray,
            atr: np.ndarray, level_map: LevelMap, day: date,
            risk: RiskManager | None = None,
            ) -> tuple[list[Trade], list[Skip]]:
    """
    Replay one chart day and return its trades and skipped setups.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 bars with EMA columns, warm-up included, UTC index.
    regime : np.ndarray
        Classifier regime per bar of `m1`: +1 / -1 / 0.
    entry_ok : np.ndarray
        True where the bar's suitability level is in ENTRY_LEVELS; a
        trigger on any other bar is ignored.
    atr : np.ndarray
        M1 ATR per bar of `m1`, price units.
    level_map : LevelMap
        HTF zones as of the day start.
    day : date
        Chart day in CHART_TZ.
    risk : RiskManager, optional
        Account and rule engine; None takes every valid plan unsized.

    Returns
    -------
    tuple of (list of Trade, list of Skip)
        Closed trades and rejected setups, in time order.
    """
    index = m1.index
    days = day_positions(index, day)
    if days.size == 0:
        raise ValueError(f"no M1 bars on {day}")
    first_i, last_i = int(days[0]), int(days[-1])

    scanner = PullbackScanner(m1, regime, entry_ok, atr)
    views = scanner.views
    shift = {1: 0.0, -1: -config.SPREAD_PIPS * PIP}
    day_high = m1["high"].to_numpy()
    day_low = m1["low"].to_numpy()

    trades: list[Trade] = []
    skips: list[Skip] = []
    plan: TradePlan | None = None
    approval: Approval | None = None
    if risk is not None:
        risk.begin_day(day)
    cooldown_until = first_i
    # The scanner needs the warm-up bars to know the impulse before the
    # first touch of the day, so it is stepped from the day start only
    # (its own look-back reads earlier bars directly).
    for t in range(first_i, last_i + 1):
        if plan is not None and t >= plan.entry_i:
            trade = _manage(plan, t, views[plan.direction],
                            shift[plan.direction], regime, index, last_i)
            if trade is None:
                continue
            trades.append(trade)
            if risk is not None:
                risk.on_close(trade, approval)
            plan = None
            cooldown_until = t + config.COOLDOWN_BARS
            scanner.reset()
            continue
        if plan is not None or t < cooldown_until:
            continue

        setup = scanner.step(t)
        if setup is None:
            continue
        entry_i = t + 1
        if (entry_i > last_i
                or not (config.ENTRY_START <= index[entry_i].time()
                        < config.ENTRY_END)
                or len(trades) >= config.MAX_TRADES_PER_DAY):
            continue

        extreme = (day_high[first_i:t + 1].max() if setup.direction > 0
                   else day_low[first_i:t + 1].min())
        result = plan_trade(setup, index[entry_i], entry_i,
                            float(m1["open"].iloc[entry_i]), extreme,
                            level_map)
        if isinstance(result, Skip):
            skips.append(result)
            continue
        if risk is not None:
            approval = risk.approve(result)
            if approval.units == 0:
                skips.append(Skip(result.direction, result.signal_time,
                                  f"risk: {approval.note}"))
                continue
        plan = result
        scanner.reset()
    return trades, skips
