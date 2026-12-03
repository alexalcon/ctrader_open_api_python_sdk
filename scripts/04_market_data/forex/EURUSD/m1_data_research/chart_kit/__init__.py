"""
chart_kit -- Day-chart prototype pipeline for EURUSD M1 (Stage 04)

One module per stage, run in this order by `plot_single_day.py`:

    config      tunables and paths (no I/O)
    data        cTrader download + CSV cache            -> OHLCV per timeframe
    indicators  EMA / RSI / ATR (pandas-ta-classic)     -> indicator columns
    levels      HTF pivots -> confluence zones + regime -> LevelMap
    chart       mplfinance rendering                    -> PNG

Invariants:
    - Stages only pass DataFrames and plain dataclasses to each other;
      only `data` talks to the network and only `chart` draws.
    - The level map is built from bars closed before the chart day
      starts, so it never uses the day it is drawn on.
"""
