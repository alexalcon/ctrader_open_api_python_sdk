"""
s01_kit -- S01 EMA trend-following pullback regime classifier (Stage 04)

Extends the `m1_data_research` day-chart pipeline with a deterministic,
causal and interpretable classifier that labels every M1 bar with the
direction and the suitability of the market for an EMA trend-following
pullback strategy (S01 in the EUR/USD M1 strategy report).

Modules, run in this order by `plot_s01_regimes.py`:

    config      classifier tunables and output paths (no I/O)
    features    causal M1 + H1 features: slope, ER, structure, room...
    classifier  feature scores -> suitability score -> regime labels
    chart       M1 day chart + HTF zones + regime shading + score panel

Re-used from `m1_data_research/chart_kit` (not copied):
    data        cTrader download + CSV cache (same cache folder)
    indicators  EMA / RSI on M1
    levels      HTF D1/H4/H1 support/resistance map (as-of day start)
    chart       zone drawing helpers

Invariants:
    - Every feature at bar t uses only bars CLOSED at the close of t, so
      the labels could have been produced in real time.
    - The HTF zone map never sees the day it is drawn on.
"""

import sys
from pathlib import Path

# The research this package extends lives in a sibling folder; adding it
# to the path re-uses its data cache and level map instead of forking it.
_M1_RESEARCH = (Path(__file__).resolve().parents[3]
                / "m1_data_research")
if str(_M1_RESEARCH) not in sys.path:
    sys.path.insert(0, str(_M1_RESEARCH))
