"""
config.py -- Day-chart tunables and paths (Component: config)

Every number the chart pipeline depends on lives here so experiments
change one file. Nothing here touches the network or credentials;
those are loaded by `chart_kit.data` through the shared `common`
package.

Invariants:
    - All timestamps in the pipeline are UTC; CHART_TZ only decides the
      chart day boundaries and the x-axis labels.
    - HTF lookbacks end at the chart day start (as-of rule), so the
      support/resistance map never sees the day it is drawn on.
"""

from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

# ─────────────────────────────────────────────────────────────────────────────
# Instrument and chart day
# ─────────────────────────────────────────────────────────────────────────────

SYMBOL = "EURUSD"
PIP = 0.0001  # EURUSD pip size; used only for human-readable distances
DEFAULT_DAY = date(2026, 11, 25)

# Day boundaries and x-axis labels use this zone. UTC keeps the FX week
# simple in November (after US DST ends): open Sun ~22:00, close Fri
# ~22:00. Use e.g. "America/La_Paz" to chart local days instead.
CHART_TZ = ZoneInfo("UTC")

# ─────────────────────────────────────────────────────────────────────────────
# Data windows
# ─────────────────────────────────────────────────────────────────────────────

TF_MINUTES = {"M1": 1, "H1": 60, "H4": 240, "D1": 1440}

# Calendar days per request; each keeps replies far below the server's
# per-reply bar cap (M1: 1,440 bars, H1: 720, H4: ~1,080, D1: ~700).
CHUNK_DAYS = {"M1": 1, "H1": 30, "H4": 180, "D1": 1000}

# M1 history before the chart start: two days (~2,880 bars) is >10x
# the EMA 200 span, so the seed value has no visible effect.
M1_WARMUP_DAYS = 2

# HTF history before the chart start. Long enough for several swing
# cycles per timeframe and for ATR 14 on D1.
HTF_LOOKBACK_DAYS = {"D1": 180, "H4": 45, "H1": 14}
HTF_TIMEFRAMES = ("D1", "H4", "H1")

# ─────────────────────────────────────────────────────────────────────────────
# M1 indicators
# ─────────────────────────────────────────────────────────────────────────────

EMA_FAST = 20
EMA_SLOW = 200
RSI_LENGTH = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30

# ─────────────────────────────────────────────────────────────────────────────
# HTF support / resistance
# ─────────────────────────────────────────────────────────────────────────────

# Fractal swing window: a swing high needs k lower highs on each side.
# Wider on lower timeframes, which have more noise per bar.
PIVOT_WINDOW = {"D1": 3, "H4": 4, "H1": 5}

# Base vote of a pivot by timeframe: a daily swing is held by more
# participants than an hourly one.
TF_WEIGHT = {"D1": 3.0, "H4": 2.0, "H1": 1.0}

# Recency decay: a pivot's vote halves every N bars of its timeframe
# (D1 ~3 months, H4 ~2 weeks, H1 ~3 trading days).
HALF_LIFE_BARS = {"D1": 60, "H4": 60, "H1": 72}

# Zone geometry, as fractions of D1 ATR 14 so the zones scale with
# volatility instead of a fixed pip count.
ATR_LENGTH = 14
ZONE_WIDTH_ATR = 0.12  # max zone height; pivots inside it are merged
ZONE_MIN_WIDTH_ATR = 0.04  # a single-pivot zone still gets a visible band

# Zone selection around the as-of price.
SELECT_RANGE_ATR = 1.5  # look this far above / below for obstacles
MIN_CONFLUENCE = 2  # TFs that must agree; nearest S and R are exempt
MAX_ZONES = 10

# Score bonus per extra agreeing timeframe: 1 TF x1.0, 2 TF x1.5,
# 3 TF x2.0. This is what makes the map a confluence map rather than a
# plain sum of pivot votes.
CONFLUENCE_BONUS = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# Chart
# ─────────────────────────────────────────────────────────────────────────────

# Y-axis padding beyond the day's range, as a fraction of D1 ATR, so
# zones just outside the day's range stay visible.
VIEW_PAD_ATR = 0.15

FIGSIZE = (36, 14)  # ~1,440 candles need width to stay readable
DPI = 120

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

TESTING_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = TESTING_DIR / "data"
CHART_DIR = TESTING_DIR / "charts"
