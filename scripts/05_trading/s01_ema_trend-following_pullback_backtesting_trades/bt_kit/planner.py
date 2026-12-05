"""
planner.py -- Entry, stop loss and take profit (Component: risk_manager)

Turns a Setup into a TradePlan whose reward-to-risk lies inside
[RR_MIN, RR_MAX], or into a Skip with an explicit reason.

Algorithm (long, in trend space; shorts are mirrored, see signals.py):
    1. Entry  = next bar open (+ spread for a long, which fills at ask).
    2. Stop   = C - SL_BUFFER_ATR * ATR, widened to the stop floor
                (MIN_STOP_ATR, MIN_STOP_PIPS); deeper than the ceiling
                (MAX_STOP_ATR, MAX_STOP_PIPS) -> skip.
    3. Room   = distance to the first BLOCKING HTF zone ahead (>=
                BLOCKING_CONFLUENCE timeframes or a PDH / PDL tag). No
                target may lie beyond it; room < RR_MIN -> skip.
    4. Target candidates, each front-run by TP_FRONT_RUN_ATR:
           htf_zone       lower edge of every HTF zone ahead
           impulse_b      retest of the impulse extreme B
           day_extreme    the day's high so far (session high)
           measured_move  D = C + MM_EXTENSION * (B - A)
       The NEAREST candidate with RR in [RR_MIN, RR_MAX] that is not
       beyond the room wins: the first structure price must clear.
    5. Fallback (off when FALLBACK_RR is None, the default): no
       candidate in the band but room >= FALLBACK_RR ->
       target at FALLBACK_RR (open air up to the next blocker).

Price spaces: a long fills at ask and exits at bid, a short fills at bid
and exits at ask. Levels are therefore stored as the prices the fills
and triggers actually use: long SL/TP are bid, short SL/TP are ask.

Invariants:
    - Every returned plan satisfies RR_MIN <= rr <= RR_MAX, with rr
      measured from the fill price (spread included).
    - A plan never targets beyond a blocking zone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from chart_kit import config as kit_config
from chart_kit.levels import LevelMap

from bt_kit import config
from bt_kit.signals import Setup

PIP = kit_config.PIP
_EPS = 1e-9  # float tolerance on RR bounds


@dataclass(frozen=True)
class TradePlan:
    """A fully specified bracket order: entry, stop, target (real)."""

    direction: int  # +1 long, -1 short
    signal_time: pd.Timestamp  # trigger bar open, UTC
    entry_time: pd.Timestamp  # fill bar open, UTC
    entry_i: int  # fill bar position in the full frame
    entry: float  # fill price: ask for long, bid for short
    sl: float  # long: bid trigger; short: ask trigger
    tp: float
    rr: float  # reward / risk from the fill, in [RR_MIN, RR_MAX]
    risk_pips: float
    tp_source: str  # which candidate set the target
    room_rr: float  # room to the first blocking zone, in R (inf: none)
    stop_widened: bool  # True when the stop floor moved the stop
    setup: Setup


@dataclass(frozen=True)
class Skip:
    """A setup that could not be turned into a valid plan."""

    direction: int
    signal_time: pd.Timestamp
    reason: str


def _zones_in_trend_space(level_map: LevelMap, d: int):
    """Yield (low, high, zone) with prices mirrored for shorts."""
    for z in level_map.zones:
        if d > 0:
            yield z.low, z.high, z
        else:
            yield -z.high, -z.low, z


def _is_blocking(zone) -> bool:
    """A zone strong enough that price should not be expected to pass."""
    return zone.confluence >= config.BLOCKING_CONFLUENCE or bool(zone.tags)


def plan_trade(setup: Setup, entry_time: pd.Timestamp, entry_i: int,
               open_bid: float, day_extreme: float,
               level_map: LevelMap) -> TradePlan | Skip:
    """
    Build the bracket order for one setup.

    Parameters
    ----------
    setup : Setup
        Output of PullbackScanner.step.
    entry_time : pd.Timestamp
        Open time of the fill bar (signal bar + 1).
    entry_i : int
        Position of the fill bar.
    open_bid : float
        Bid open of the fill bar.
    day_extreme : float
        Day high (long) or low (short) up to the signal bar, real bid.
    level_map : LevelMap
        HTF zones as of the day start.

    Returns
    -------
    TradePlan or Skip
        Skip carries the rejection reason as plain text.
    """
    d, atr = setup.direction, setup.atr
    spread = config.SPREAD_PIPS * PIP
    signal_time = entry_time - pd.Timedelta(minutes=1)

    # Trend space: x_real = d * x. Exits of a short trigger on ask, which
    # in trend space sits `spread` BELOW the mirrored bid.
    entry = d * open_bid + (spread if d > 0 else 0.0)
    exit_shift = 0.0 if d > 0 else -spread
    a, b, c = d * setup.a, d * setup.b, d * setup.c
    front = config.TP_FRONT_RUN_ATR * atr

    # Stop: beyond C with a buffer, then floor / ceiling.
    sl = c - config.SL_BUFFER_ATR * atr + exit_shift
    risk = entry - sl
    min_risk = max(config.MIN_STOP_ATR * atr, config.MIN_STOP_PIPS * PIP)
    max_risk = min(config.MAX_STOP_ATR * atr, config.MAX_STOP_PIPS * PIP)
    widened = risk < min_risk
    if widened:
        sl, risk = entry - min_risk, min_risk
    if risk > max_risk:
        return Skip(d, signal_time,
                    f"stop too wide ({risk / PIP:.1f} pips)")

    # Room: first blocking zone ahead. Entering inside one leaves none.
    room = np.inf
    candidates: list[tuple[float, str]] = []
    for lo, hi, zone in _zones_in_trend_space(level_map, d):
        if hi <= entry:
            continue  # behind price, irrelevant for the target
        edge = lo - front + exit_shift
        if _is_blocking(zone):
            room = min(room, max(edge, entry))
        if lo > entry:
            label = "+".join(zone.timeframes) + (
                f" {'/'.join(zone.tags)}" if zone.tags else "")
            candidates.append((edge, f"htf_zone {label}"))
    room_rr = (room - entry) / risk
    if room_rr < config.RR_MIN - _EPS:
        return Skip(d, signal_time,
                    f"blocking HTF zone {room_rr:.1f}R ahead (< "
                    f"{config.RR_MIN:g}R)")

    candidates += [
        (b - front + exit_shift, "impulse_b"),
        (d * day_extreme - front + exit_shift, "day_extreme"),
        (c + config.MM_EXTENSION * (b - a) + exit_shift, "measured_move"),
    ]
    valid = sorted((p, s) for p, s in candidates
                   if p <= room + _EPS
                   and config.RR_MIN - _EPS <= (p - entry) / risk
                   <= config.RR_MAX + _EPS)
    if valid:
        tp, source = valid[0]
    elif config.FALLBACK_RR is not None and room_rr >= config.FALLBACK_RR:
        tp = entry + config.FALLBACK_RR * risk
        source = f"fallback {config.FALLBACK_RR:g}R"
    else:
        return Skip(d, signal_time, "no target inside the RR band")

    return TradePlan(
        direction=d,
        signal_time=signal_time,
        entry_time=entry_time,
        entry_i=entry_i,
        entry=d * entry,
        sl=d * sl,
        tp=d * tp,
        rr=(tp - entry) / risk,
        risk_pips=risk / PIP,
        tp_source=source,
        room_rr=room_rr,
        stop_widened=widened,
        setup=setup,
    )
