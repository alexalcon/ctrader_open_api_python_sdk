"""
config.py -- S01 regime classifier tunables and paths (Component: config)

Every threshold of the S01 trend-pullback regime classifier lives here,
so experiments change one file. Distances are expressed in units of the
M1 ATR (or the D1 ATR for HTF room) instead of pips, so the same numbers
keep their meaning when volatility changes.

Invariants:
    - The numbers are research hypotheses, not optimised values. They
      were sanity-checked against the distribution of every cached day,
      not fitted to the single chart day (see the PDF, section 11).
    - EMA / RSI periods are taken from chart_kit.config so the chart and
      the classifier always read the same indicators.
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Feature windows (M1 bars unless stated)
# ─────────────────────────────────────────────────────────────────────────────

ATR_M1_LENGTH = 14  # volatility unit for every M1 distance

# EMA 200 slope is measured over this many bars: 30 min is long enough
# to ignore single-candle wiggles of the slow EMA, short enough to react
# within the first hour of a new trend.
SLOPE_BARS = 30

# Kaufman efficiency ratio window: |net move| / sum of |bar moves|.
# 1.0 is a straight line, ~0 is pure chop. One hour of M1 bars.
ER_BARS = 60

# EMA 200 integrity: share of the last N closes on the trend side.
INTEGRITY_BARS = 45

# Pullback presence: S01 needs the trend to come back to the EMA 20
# now and then. A touch is a bar whose range reaches the EMA 20.
PULLBACK_BARS = 90

# M1 fractal swings for HH/HL - LH/LL structure. A swing is confirmed
# only SWING_K bars after it prints, which is the causal price paid.
SWING_K = 8

# Higher-timeframe bias from H1 bars (cache + M1 resampled for the day).
H1_EMA_LENGTH = 20
H1_SLOPE_BARS = 3

# ─────────────────────────────────────────────────────────────────────────────
# Component score ramps: (value giving 0, value giving 1), linear between
# ─────────────────────────────────────────────────────────────────────────────

RAMP = {
    "slope": (0.3, 2.0),  # EMA 200 change over SLOPE_BARS, in M1 ATR
    "separation": (0.5, 4.0),  # |EMA 20 - EMA 200|, in M1 ATR
    # M1 bar noise keeps ER low even in clean trends: across the cached
    # days the median |ER| is ~0.15 inside trends and ~0.10 outside.
    "efficiency": (0.05, 0.25),  # ER over ER_BARS, trend-aligned only
    "integrity": (0.60, 0.95),  # share of closes on the trend side
    "pullback": (0.0, 2.0),  # EMA 20 touches in PULLBACK_BARS
}

# Weights of the components in the 0-100 suitability score. Trend
# strength (slope, ER) and structure carry most of the weight; the rest
# confirm that the trend is clean and tradable with pullbacks.
WEIGHTS = {
    "slope": 0.22,
    "separation": 0.12,
    "efficiency": 0.18,
    "structure": 0.18,
    "integrity": 0.12,
    "htf_bias": 0.10,
    "pullback": 0.08,
}

# ─────────────────────────────────────────────────────────────────────────────
# Multiplicative penalties (factor in [floor, 1])
# ─────────────────────────────────────────────────────────────────────────────

# Room to the next opposing HTF zone, in D1 ATR. S01 targets the next
# structural level, so a trend running straight into a zone has less
# reward left: (room giving floor, room giving 1, floor). Kept mild on
# purpose: D1/H4/H1 zones are dense, a harsh penalty fired on ~60 % of
# trending bars and hid trends that were breaking through stacked zones.
ROOM_RAMP = (0.0, 0.10, 0.85)

# Dead-market filter: M1 ATR in pips. Below ~1 pip a 0.8-pip round
# trip cost eats most of a pullback trade (PDF section 12).
VOL_RAMP_PIPS = (0.5, 1.2, 0.4)

# ─────────────────────────────────────────────────────────────────────────────
# Suitability levels and hysteresis
# ─────────────────────────────────────────────────────────────────────────────

# Raw score is smoothed with an EMA of this span (causal) before the
# levels are applied, so single bars cannot flip the regime.
SCORE_SMOOTH = 5

# Lower bound of each level on the smoothed 0-100 score.
LEVELS = (("VERY_HIGH", 75.0), ("HIGH", 60.0), ("MEDIUM", 40.0),
          ("LOW", 0.0))

# A HIGH+ regime opens when the score reaches the HIGH bound and stays
# open until it falls below EXIT_SCORE or the direction flips. The gap
# stops a score oscillating around 60 from drawing confetti.
EXIT_SCORE = 50.0

# Regions shorter than this are dropped from the chart (they are still
# in the per-bar labels). A 10-minute trend is not a tradable regime.
MIN_REGION_BARS = 15

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

RESEARCH_DIR = Path(__file__).resolve().parent.parent
CHART_DIR = RESEARCH_DIR / "charts"
OUTPUT_DIR = RESEARCH_DIR / "output"
