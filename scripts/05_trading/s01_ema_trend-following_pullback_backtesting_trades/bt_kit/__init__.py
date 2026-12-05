"""
bt_kit -- S01 EMA trend-following pullback trade backtester (Stage 05)

Executes simulated ("backtesting") trades on top of the S01 market regime
classifier of Stage 04. The classifier says WHEN the market is a clean
trend; this package decides WHERE to enter, where the stop goes and where
the target is, then replays every trade bar by bar on M1.

Modules, run in this order by `run_backtest.py`:

    config     trade tunables: setup, stop, target, costs, session
    signals    pullback state machine -> Setup (trend, pullback, trigger)
    planner    Setup + HTF zones -> TradePlan (entry, SL, TP, 2 <= RR <= 3)
    simulator  bar-by-bar M1 execution with spread, commission, exits
    metrics    per-trade results -> win rate, expectancy, profit factor
    chart      M1 day chart with regimes, zones and every trade drawn

Re-used from Stage 04 (not copied):
    s01_kit    features, classifier (regime labels per M1 bar)
    chart_kit  data cache, M1 indicators, HTF support/resistance map

Invariants:
    - No lookahead: a signal at bar t uses features closed at t; the
      order fills at the OPEN of bar t+1.
    - Every plan satisfies RR_MIN <= reward / risk <= RR_MAX measured
      from the fill price, so the spread is already inside the ratio.
    - One position at a time; the book is flat at the end of the day.
"""

import sys
from pathlib import Path

# The S01 regime classifier lives in Stage 04. Adding its folder to the
# path re-uses its features and labels (and, through s01_kit, the
# chart_kit data cache) instead of forking them.
_S01_DIR = (Path(__file__).resolve().parents[3] / "04_market_data" / "forex"
            / "EURUSD" / "algorithmic_market_analysis_pipeline"
            / "s01_ema_trend-following_pullback")
if str(_S01_DIR) not in sys.path:
    sys.path.insert(0, str(_S01_DIR))

import s01_kit  # noqa: E402,F401  (puts chart_kit on the import path)
