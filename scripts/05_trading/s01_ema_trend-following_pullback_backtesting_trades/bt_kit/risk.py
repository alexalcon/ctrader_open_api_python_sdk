"""
risk.py -- Account risk management system (Component: risk_manager)

The sole component that decides whether a planned trade is taken and
with how many units. It owns the simulated USD account and is consulted
by the simulator live, before every fill, so a blocked trade frees the
scanner exactly as it would in a real loop.

Objective: a winning week. Rules, checked in this order (config names):

    1. Week halted   WEEKLY_LOSS_LIMIT_R hit, or WEEKLY_PROFIT_TARGET_R
                     banked -> no trades until next Monday
    2. Day halted    DAILY_MAX_LOSSES / DAILY_LOSS_LIMIT_R hit, or
                     DAILY_PROFIT_LOCK_R locked -> no trades today
    3. Base risk     RISK_PCT of current equity
    4. De-risk       x DERISK_FACTOR after DERISK_AFTER_LOSSES losses
    5. Protection    week up >= PROTECT_AFTER_R -> risk capped at
                     PROTECT_FRACTION of the week's open profit
    6. Sizing        units from the stop distance PLUS commission, so a
                     full stop costs the risk amount; rounded down to
                     UNIT_STEP; MIN_UNITS only if <= MAX_RISK_PCT

Sizing (EURUSD, USD account; 1 unit moves 1 USD per 1.0 price move):
    units = floor(risk_usd / ((risk_pips + COMMISSION_PIPS) * PIP)
                  / UNIT_STEP) * UNIT_STEP

Invariants:
    - Limits are evaluated after every close; a trade already open is
      never cut by a limit, only the NEXT trade is blocked.
    - Realised loss at the stop <= approved risk (except gaps), since
      the commission is inside the sizing.
    - With RISK_RULES = False only steps 3 and 6 apply (plain
      fixed-fractional), which is the baseline the rules are judged on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from bt_kit import config
from bt_kit.planner import PIP, TradePlan
from bt_kit.simulator import Trade


@dataclass(frozen=True)
class Approval:
    """Risk decision for one plan: units > 0 means take it."""

    units: int
    risk_usd: float  # loss if the stop is hit, commission included
    risk_pct: float  # risk_usd as % of equity before the trade
    note: str  # sizing mode, or the rule that blocked the trade


class RiskManager:
    """
    Stateful account + rule engine shared by every simulated day.

    Pipeline stage: between the planner (TradePlan) and the fill.
    Lifecycle: one instance per backtest; `begin_day` before each day,
    `approve` before each fill, `on_close` after each exit.
    """

    def __init__(self, capital: float):
        """
        Parameters
        ----------
        capital : float
            Starting equity, USD.
        """
        self.equity = self.peak = capital
        self.week = None  # (ISO year, ISO week)
        self.day = None
        self.consec_losses = 0
        self.ledger: list[dict] = []
        self.weeks: dict = {}  # week -> summary row

    # ─────────────────────────────────────────────────────────────────────
    # Calendar
    # ─────────────────────────────────────────────────────────────────────

    def begin_day(self, day: date) -> None:
        """Roll the daily state, and the weekly one on a new ISO week."""
        week = tuple(day.isocalendar())[:2]
        if week != self.week:
            self.week = week
            self.week_start = self.equity
            self.week_pnl = 0.0
            self.week_halt = ""
            self.weeks[week] = {"week": f"{week[0]}-W{week[1]:02d}",
                                "first_day": day, "start_equity":
                                self.equity, "trades": 0, "wins": 0,
                                "blocked": 0, "halt": ""}
        self.day = day
        self.day_start = self.equity
        self.day_pnl = 0.0
        self.day_losses = 0
        self.day_halt = ""

    def _week_r(self) -> float:
        """1R of the weekly rules, USD."""
        return self.week_start * config.RISK_PCT / 100.0

    def _day_r(self) -> float:
        """1R of the daily rules, USD."""
        return self.day_start * config.RISK_PCT / 100.0

    # ─────────────────────────────────────────────────────────────────────
    # Pre-trade: approve and size
    # ─────────────────────────────────────────────────────────────────────

    def _block(self, note: str) -> Approval:
        """Record a blocked trade for the week summary."""
        self.weeks[self.week]["blocked"] += 1
        return Approval(0, 0.0, 0.0, note)

    def approve(self, plan: TradePlan) -> Approval:
        """
        Decide whether `plan` is taken and size it.

        Parameters
        ----------
        plan : TradePlan
            Planned bracket order; only risk_pips is read.

        Returns
        -------
        Approval
            units == 0 when blocked; `note` names the rule.
        """
        rules = config.RISK_RULES
        if rules and self.week_halt:
            return self._block(self.week_halt)
        if rules and self.day_halt:
            return self._block(self.day_halt)

        risk_usd = self.equity * config.RISK_PCT / 100.0
        note = "base"
        if rules and self.consec_losses >= config.DERISK_AFTER_LOSSES:
            risk_usd *= config.DERISK_FACTOR
            note = f"de-risk x{config.DERISK_FACTOR:g}"
        if (rules and self.week_pnl
                >= config.PROTECT_AFTER_R * self._week_r()):
            cap = config.PROTECT_FRACTION * self.week_pnl
            if cap < risk_usd:
                risk_usd, note = cap, "green-week protection"

        per_unit = (plan.risk_pips + config.COMMISSION_PIPS) * PIP
        units = (math.floor(risk_usd / per_unit / config.UNIT_STEP)
                 * config.UNIT_STEP)
        if units < config.MIN_UNITS:
            min_risk = config.MIN_UNITS * per_unit
            # The minimum lot must not breach the per-trade cap, nor a
            # protection cap that keeps the week green.
            limit = min(self.equity * config.MAX_RISK_PCT / 100.0,
                        risk_usd if note == "green-week protection"
                        else math.inf)
            if min_risk > limit:
                return self._block(f"min lot exceeds risk ({note})")
            units, note = config.MIN_UNITS, f"min lot ({note})"
        risk = units * per_unit
        return Approval(units, risk, 100.0 * risk / self.equity, note)

    # ─────────────────────────────────────────────────────────────────────
    # Post-trade: book the result and evaluate the limits
    # ─────────────────────────────────────────────────────────────────────

    def on_close(self, trade: Trade, approval: Approval) -> None:
        """
        Book a closed trade and arm any daily / weekly halt.

        Parameters
        ----------
        trade : Trade
            The closed trade (net pips include commission).
        approval : Approval
            The sizing it was opened with.
        """
        pnl = approval.units * trade.pips * PIP
        self.equity += pnl
        self.peak = max(self.peak, self.equity)
        self.day_pnl += pnl
        self.week_pnl += pnl
        win = pnl > 0
        self.consec_losses = 0 if win else self.consec_losses + 1
        self.day_losses += not win
        week = self.weeks[self.week]
        week["trades"] += 1
        week["wins"] += win

        if config.RISK_RULES:
            day_r, week_r = self._day_r(), self._week_r()
            if self.week_pnl <= -config.WEEKLY_LOSS_LIMIT_R * week_r:
                self.week_halt = "weekly loss limit"
            elif self.week_pnl >= config.WEEKLY_PROFIT_TARGET_R * week_r:
                self.week_halt = "weekly target banked"
            if self.day_losses >= config.DAILY_MAX_LOSSES:
                self.day_halt = "daily max losses"
            elif self.day_pnl <= -config.DAILY_LOSS_LIMIT_R * day_r:
                self.day_halt = "daily loss limit"
            elif self.day_pnl >= config.DAILY_PROFIT_LOCK_R * day_r:
                self.day_halt = "daily profit locked"
            week["halt"] = self.week_halt

        p = trade.plan
        self.ledger.append({
            "week": week["week"],
            "day": self.day,
            "side": "LONG" if p.direction > 0 else "SHORT",
            "entry_time": p.entry_time,
            "exit_time": trade.exit_time,
            "entry": p.entry,
            "sl": p.sl,
            "tp": p.tp,
            "planned_rr": p.rr,
            "risk_pips": p.risk_pips,
            "tp_source": p.tp_source,
            "exit_reason": trade.exit_reason,
            "pips": trade.pips,
            "r": trade.r_multiple,
            "units": approval.units,
            "sizing": approval.note,
            "risk_usd": approval.risk_usd,
            "risk_pct": approval.risk_pct,
            "pnl_usd": pnl,
            "equity": self.equity,
            "drawdown_pct": 100.0 * (self.peak - self.equity) / self.peak,
            "day_pnl": self.day_pnl,
            "week_pnl": self.week_pnl,
            "halt_after": self.week_halt or self.day_halt,
        })

    # ─────────────────────────────────────────────────────────────────────
    # Reporting
    # ─────────────────────────────────────────────────────────────────────

    def week_rows(self) -> list[dict]:
        """One summary row per ISO week, end equity and P&L included."""
        rows = []
        keys = sorted(self.weeks)
        for k, key in enumerate(keys):
            row = dict(self.weeks[key])
            end = (self.weeks[keys[k + 1]]["start_equity"]
                   if k + 1 < len(keys) else self.equity)
            row["end_equity"] = end
            row["pnl_usd"] = end - row["start_equity"]
            row["return_pct"] = 100.0 * row["pnl_usd"] / row["start_equity"]
            rows.append(row)
        return rows
