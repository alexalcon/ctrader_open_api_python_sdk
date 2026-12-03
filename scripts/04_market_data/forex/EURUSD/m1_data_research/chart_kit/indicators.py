"""
indicators.py -- EMA, RSI and ATR (Component: feature_pipeline)

Thin wrappers over pandas-ta-classic (the project's indicator library)
so the chart and level stages never call it directly.

Invariants:
    - Indicators run over the full frame, warm-up included; callers
      slice the chart day afterwards so the first candles already carry
      converged values.
"""

from __future__ import annotations

import pandas as pd
import pandas_ta_classic as ta

from chart_kit import config


def add_m1_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """
    Append EMA fast/slow and RSI columns to M1 bars.

    Parameters
    ----------
    bars : pd.DataFrame
        M1 OHLCV frame including warm-up history.

    Returns
    -------
    pd.DataFrame
        Copy of `bars` with ema_fast, ema_slow and rsi columns.
    """
    out = bars.copy()
    out["ema_fast"] = ta.ema(out["close"], length=config.EMA_FAST)
    out["ema_slow"] = ta.ema(out["close"], length=config.EMA_SLOW)
    out["rsi"] = ta.rsi(out["close"], length=config.RSI_LENGTH)
    return out


def last_atr(bars: pd.DataFrame, length: int = config.ATR_LENGTH) -> float:
    """
    Return the most recent ATR value of an OHLC frame.

    Used on closed D1 bars as the volatility unit that sizes the S/R
    zones, so zone widths adapt to the current market instead of a
    fixed pip count.

    Parameters
    ----------
    bars : pd.DataFrame
        OHLC frame with at least `length` + 1 rows.
    length : int
        ATR period.

    Returns
    -------
    float
        Latest ATR in price units.

    Raises
    ------
    ValueError
        If there are too few bars for the ATR period.
    """
    atr = ta.atr(bars["high"], bars["low"], bars["close"], length=length)
    if atr is None or atr.dropna().empty:
        raise ValueError(f"need > {length} bars for ATR, got {len(bars)}")
    return float(atr.dropna().iloc[-1])
