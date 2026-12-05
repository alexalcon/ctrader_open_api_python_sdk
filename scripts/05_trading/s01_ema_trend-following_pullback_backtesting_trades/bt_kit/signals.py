"""
signals.py -- S01 pullback setup detection (Component: strategy)

Finds the entry point of the S01 EMA trend-following pullback inside a
BULL / BEAR regime from the Stage 04 classifier. A setup is the A-B-C
leg of a trend continuation:

    A  impulse origin      lowest low before B (long)
    B  impulse extreme     highest high in the IMPULSE_BARS before the
                           touch; price was >= IMPULSE_MIN_ATR above EMA 20
    C  pullback extreme    lowest low from the EMA 20 touch to the trigger

State machine (long; shorts are mirrored, see `TrendView`):

    WAIT     regime BULL, an impulse just happened and the bar touches
             EMA 20 (+ tolerance)                    -> PULLBACK
    PULLBACK track C; a close below EMA 200, an opposite regime or more
             than MAX_PULLBACK_BARS bars              -> WAIT (dropped)
             a bullish bar in a BULL regime at an ENTRY_LEVELS level
             (VERY_HIGH) closing above EMA 20 and above the previous
             high                                     -> Setup, WAIT

Output contract: a Setup carries direction in {+1, -1} and real (bid)
prices for A, B, C. The order is placed at the NEXT bar open.

Invariants:
    - Causal: step(t) reads bars <= t only.
    - Long and short share one code path through the mirrored view, so
      the two sides cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bt_kit import config

# ─────────────────────────────────────────────────────────────────────────────
# Mirrored price view
# ─────────────────────────────────────────────────────────────────────────────


class TrendView:
    """
    Price arrays seen "in the trend direction".

    For d = +1 the arrays are the real bid prices. For d = -1 every
    price is negated and high / low swap, so a down-trend reads as an
    up-trend and the long logic applies unchanged. Convert a trend-space
    price x back to a real price with d * x.
    """

    def __init__(self, m1: pd.DataFrame, d: int):
        """
        Parameters
        ----------
        m1 : pd.DataFrame
            M1 bars with open/high/low/close, ema_fast and ema_slow.
        d : int
            +1 (long view) or -1 (short view).
        """
        self.d = d
        hi, lo = m1["high"].to_numpy(), m1["low"].to_numpy()
        self.open = d * m1["open"].to_numpy()
        self.close = d * m1["close"].to_numpy()
        self.high = hi if d > 0 else -lo
        self.low = lo if d > 0 else -hi
        self.fast = d * m1["ema_fast"].to_numpy()
        self.slow = d * m1["ema_slow"].to_numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Setup:
    """A confirmed pullback-resumption signal, real (bid) prices."""

    direction: int  # +1 long, -1 short
    touch_i: int  # bar position of the first EMA 20 touch
    signal_i: int  # trigger bar position; the order fills at i + 1
    a: float  # impulse origin
    b: float  # impulse extreme
    c: float  # pullback extreme (stop anchor)
    atr: float  # M1 ATR at the signal bar, price units


class PullbackScanner:
    """
    Causal, one-bar-at-a-time detector of S01 pullback setups.

    Pipeline stage: after the regime classifier, before the planner.
    Lifecycle: the simulator calls `reset` whenever a position opens,
    so a setup never overlaps an open trade.
    """

    def __init__(self, m1: pd.DataFrame, regime: np.ndarray,
                 entry_ok: np.ndarray, atr: np.ndarray):
        """
        Parameters
        ----------
        m1 : pd.DataFrame
            M1 bars with EMA columns, warm-up included.
        regime : np.ndarray
            Per-bar regime from the classifier: +1, -1 or 0.
        entry_ok : np.ndarray
            Per-bar entry gate: suitability level in ENTRY_LEVELS.
        atr : np.ndarray
            M1 ATR per bar in price units.
        """
        self.views = {1: TrendView(m1, 1), -1: TrendView(m1, -1)}
        self.regime = regime
        self.entry_ok = entry_ok
        self.atr = atr
        self.reset()

    def reset(self) -> None:
        """Forget any pullback in progress (back to WAIT)."""
        self.direction = 0
        self.touch_i = -1
        self.a = self.b = self.c = np.nan

    # ─────────────────────────────────────────────────────────────────────────
    # WAIT -> PULLBACK
    # ─────────────────────────────────────────────────────────────────────────

    def _arm(self, t: int, d: int) -> bool:
        """Enter PULLBACK if bar t touches EMA 20 right after an impulse."""
        v, atr = self.views[d], self.atr[t]
        if t < max(config.IMPULSE_BARS, config.ORIGIN_BARS) or not atr > 0:
            return False
        if v.low[t] > v.fast[t] + config.TOUCH_TOL_ATR * atr:
            return False

        w = slice(t - config.IMPULSE_BARS, t)
        stretch = np.max(v.high[w] - v.fast[w]) / atr
        if not stretch >= config.IMPULSE_MIN_ATR:
            return False  # a touch without an impulse is just chop

        b_i = t - config.IMPULSE_BARS + int(np.argmax(v.high[w]))
        a_lo = max(b_i - config.ORIGIN_BARS, 0)
        self.direction, self.touch_i = d, t
        self.b = v.high[b_i]
        self.a = np.min(v.low[a_lo:b_i + 1])
        self.c = v.low[t]
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # Public step
    # ─────────────────────────────────────────────────────────────────────────

    def step(self, t: int) -> Setup | None:
        """
        Advance the state machine by bar t.

        Parameters
        ----------
        t : int
            Bar position in the full M1 frame.

        Returns
        -------
        Setup or None
            A setup when bar t is a valid resumption trigger.
        """
        r = int(self.regime[t])
        if self.direction == 0:
            # A pullback can only START inside an S01-eligible regime.
            if r == 0 or not self._arm(t, r):
                return None

        d = self.direction
        v = self.views[d]
        self.c = min(self.c, v.low[t])

        # Invalidation: the trend premise is gone or the pullback stalled.
        # NONE bars are tolerated (the score dips during pullbacks); an
        # opposite regime is not.
        if (r == -d or v.close[t] < v.slow[t]
                or t - self.touch_i > config.MAX_PULLBACK_BARS):
            self.reset()
            return None

        # The pullback may dip below VERY_HIGH (the score falls while
        # price retraces); the trigger bar itself must be back at an
        # allowed level, so every entry sits inside such a stretch.
        trigger = (r == d and self.entry_ok[t] and v.close[t] > v.fast[t]
                   and v.close[t] > v.open[t])
        if config.TRIGGER_NEEDS_BREAK:
            trigger = trigger and v.close[t] > v.high[t - 1]
        if not trigger:
            return None

        setup = Setup(d, self.touch_i, t, d * self.a, d * self.b,
                      d * self.c, float(self.atr[t]))
        self.reset()
        return setup
