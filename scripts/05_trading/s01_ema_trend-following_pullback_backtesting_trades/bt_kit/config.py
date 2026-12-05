"""
config.py -- S01 backtest tunables and paths (Component: config)

Every number the trade logic depends on lives here, so experiments
change one file. Distances are in M1 ATR units (same convention as the
S01 classifier) unless the name ends in _PIPS.

Invariants:
    - RR_MIN / RR_MAX bound the reward-to-risk of EVERY plan; a setup
      whose structure cannot fit inside the band is skipped, never
      stretched to fit.
    - Costs are always charged: spread on the fill, commission on the
      result. A backtest without costs is meaningless on M1.
    - The numbers are research hypotheses, not optimised values.
"""

from datetime import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Reward-to-risk band (hard rule from the S01 trade spec)
# ─────────────────────────────────────────────────────────────────────────────

RR_MIN = 2.0
RR_MAX = 5.0

# Suitability levels of the S01 classifier in which a new trade may be
# ENTERED (checked on the trigger bar). VERY_HIGH only trades the dark
# shaded stretches of the regime chart (score >= 75); add "HIGH" to
# also trade the hysteresis band of an established regime. Management
# (regime-flip exit, setup invalidation) still reads the full regime.
ENTRY_LEVELS = ("VERY_HIGH",)

# ─────────────────────────────────────────────────────────────────────────────
# Setup: impulse -> pullback to EMA 20 -> resumption trigger
# ─────────────────────────────────────────────────────────────────────────────

# A pullback only counts after an impulse: within IMPULSE_BARS before the
# touch, price must have stretched at least IMPULSE_MIN_ATR away from the
# EMA 20 in the trend direction. Without it, "touches" are just chop.
IMPULSE_BARS = 30
IMPULSE_MIN_ATR = 1.5

# The impulse origin (point A of the A-B-C leg) is searched this far back
# from the impulse extreme B. Used by the measured-move target.
ORIGIN_BARS = 60

# Touch: bar's low (long) reaches EMA 20 + TOUCH_TOL_ATR * ATR. A small
# tolerance catches pullbacks that stop a fraction of a pip short.
TOUCH_TOL_ATR = 0.25

# A pullback that has not resumed within this many bars has turned into
# a range or a reversal; the setup is dropped.
MAX_PULLBACK_BARS = 20

# Trigger: a trend-coloured bar closing back beyond the EMA 20 AND beyond
# the previous bar's extreme (momentum resumption).
TRIGGER_NEEDS_BREAK = True

# ─────────────────────────────────────────────────────────────────────────────
# Stop loss: beyond the pullback extreme (point C)
# ─────────────────────────────────────────────────────────────────────────────

SL_BUFFER_ATR = 0.3  # beyond C, so a wick test of C does not stop us out

# Floor on the stop distance: tighter stops are widened to this, not
# skipped. Below ~3 pips the 0.8-pip round trip eats >25 % of the risk.
MIN_STOP_ATR = 1.5
MIN_STOP_PIPS = 3.0

# Ceiling: a pullback this deep is not a pullback any more; skip.
MAX_STOP_ATR = 8.0
MAX_STOP_PIPS = 15.0

# ─────────────────────────────────────────────────────────────────────────────
# Take profit: structural targets inside the RR band
# ─────────────────────────────────────────────────────────────────────────────

# Targets sit in FRONT of a level (below resistance for a long), because
# the first touch of a zone is where resting orders sit.
TP_FRONT_RUN_ATR = 0.3

# Measured move: D = C + MM_EXTENSION * (B - A), the classic AB = CD.
MM_EXTENSION = 1.0

# An HTF zone ahead of price blocks the trade (no target may lie beyond
# it) when it has this many agreeing timeframes or a PDH/PDL tag. Weaker
# zones can still be targets but price is allowed to run through them.
BLOCKING_CONFLUENCE = 2

# When no structural target lands inside [RR_MIN, RR_MAX] but the room to
# the first blocking zone is at least FALLBACK_RR, the target is placed
# at FALLBACK_RR. None disables the fallback: every target is a support /
# resistance level (HTF zone, impulse extreme B, day extreme or measured
# move) and a setup without one in the band is skipped. Chosen over
# FALLBACK_RR = RR_MAX after the 2026-11-02..12-03 test (+2.2R vs -1.8R);
# that choice was made on the same data, so it still needs an
# out-of-sample check.
FALLBACK_RR = None

# ─────────────────────────────────────────────────────────────────────────────
# Trade management
# ─────────────────────────────────────────────────────────────────────────────

# Exit at the bar close when the S01 regime flips to the OPPOSITE trend:
# the premise of a trend-following trade is gone. A drop to NONE alone
# does not exit, the stop and the target handle that.
EXIT_ON_REGIME_FLIP = True

# When SL and TP are both inside one M1 bar, the intrabar path is
# unknown; assume the stop was hit first (conservative).
SAME_BAR_STOP_FIRST = True

MAX_TRADES_PER_DAY = 4
COOLDOWN_BARS = 5  # bars to wait after an exit before a new setup

# ─────────────────────────────────────────────────────────────────────────────
# Session (UTC) and costs
# ─────────────────────────────────────────────────────────────────────────────

# New entries only during London + New York liquidity; Asian M1 ranges
# are too small for a structural target and the rollover widens spreads.
ENTRY_START = time(7, 0)
ENTRY_END = time(19, 0)
FLAT_TIME = time(20, 50)  # force-close before the 21:00-22:00 rollover

# Trendbars are BID. Longs fill at ask (bid + spread) and exit at bid;
# shorts fill at bid and exit at ask. Raw-spread ECN-like assumptions,
# 0.8 pip round trip in total (same as the S01 classifier note).
SPREAD_PIPS = 0.2
COMMISSION_PIPS = 0.6  # round trip, charged on the result

# ─────────────────────────────────────────────────────────────────────────────
# Account simulation (multi-day runner)
# ─────────────────────────────────────────────────────────────────────────────

STARTING_CAPITAL = 100.0  # USD; EURUSD P&L is in USD, so no conversion
RISK_PCT = 5.0  # % of CURRENT equity risked per trade (compounding)

# Broker volume rules for EURUSD on cTrader (broker dependent; check the
# symbol's minVolume / stepVolume). Units are rounded DOWN to the step,
# so the realised risk never exceeds the target because of rounding.
MIN_UNITS = 1_000  # 0.01 lot
UNIT_STEP = 1_000

# When even MIN_UNITS would risk more than this % of equity (tiny
# account or very wide stop), the trade is not taken: the minimum lot is
# never allowed to silently multiply the intended risk.
MAX_RISK_PCT = 2 * RISK_PCT

# ─────────────────────────────────────────────────────────────────────────────
# Risk management system (objective: a winning week)
# ─────────────────────────────────────────────────────────────────────────────
#
# All limits are in R, where 1R = RISK_PCT of the equity at the start of
# the day (daily rules) or of the week (weekly rules), so they keep their
# meaning when RISK_PCT changes. A week is an ISO week, Monday-Friday.
# Rules are checked in this order before every new trade; the first one
# that fires blocks it (see bt_kit/risk.py).

RISK_RULES = True  # False -> plain fixed-fractional sizing, no rules

# Category: daily loss limit. Stop for the day after this many losing
# trades, or once the day is down this many R. Bad M1 days cluster (one
# misread trend produces several stops), so the day is cut early.
DAILY_MAX_LOSSES = 2
DAILY_LOSS_LIMIT_R = 2.0

# Category: daily profit lock. A day up this many R stops trading: the
# next trades only have room to give the day back.
DAILY_PROFIT_LOCK_R = 2.0

# Category: weekly loss limit. A week down this many R stops until next
# Monday, so a losing week is capped at roughly -WEEKLY_LOSS_LIMIT_R.
WEEKLY_LOSS_LIMIT_R = 3.0

# Category: weekly target. A week up this many R is banked: no more
# trades until next Monday.
WEEKLY_PROFIT_TARGET_R = 4.0

# Category: green-week protection. Once the week is up at least
# PROTECT_AFTER_R, a trade may risk at most PROTECT_FRACTION of the
# week's open profit, so a stop can never turn a green week red.
PROTECT_AFTER_R = 1.0
PROTECT_FRACTION = 0.5

# Category: losing-streak de-risking. After this many consecutive losses
# (across days) risk is multiplied by DERISK_FACTOR until the next win.
DERISK_AFTER_LOSSES = 2
DERISK_FACTOR = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

BACKTEST_DIR = Path(__file__).resolve().parent.parent
CHART_DIR = BACKTEST_DIR / "charts"
OUTPUT_DIR = BACKTEST_DIR / "output"
