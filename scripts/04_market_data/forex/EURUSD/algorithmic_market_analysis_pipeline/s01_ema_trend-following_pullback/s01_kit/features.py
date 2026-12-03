"""
features.py -- Causal S01 market features (Component: feature_pipeline)

Turns M1 bars (with EMA 20 / EMA 200 / RSI from chart_kit) and the HTF
level map into the feature vector the S01 classifier scores. It is the
PDF's x_t = (P, EMA20, EMA200, dEMA200, RSI, ATR, d_S, d_R) extended
with the trend-quality measures a discretionary trader reads by eye:

    direction    +1 / -1 / 0: EMA 20 vs EMA 200 AND EMA 200 slope agree
    slope_atr    EMA 200 change over SLOPE_BARS, in M1 ATR
    sep_atr      EMA 20 - EMA 200, in M1 ATR
    er           Kaufman efficiency ratio of close over ER_BARS (signed)
    integrity_*  share of recent closes above / below EMA 200
    struct_*     HH/HL (bull) or LH/LL (bear) from confirmed M1 swings
    htf_*        H1 EMA 20 bias from the last CLOSED H1 bar
    touches      EMA 20 touches (pullbacks) over PULLBACK_BARS
    room_*       distance to the next opposing HTF zone, in D1 ATR
    atr_pips     M1 ATR 14 in pips (cost / tradability filter)

Invariants:
    - Causal: the value at bar t uses bars up to and including t only.
      Swings are confirmed SWING_K bars late; H1 values appear only once
      the H1 bar has closed.
    - Features are computed over the whole frame (warm-up included);
      the caller slices the chart day afterwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_ta_classic as ta

from chart_kit import config as kit_config
from chart_kit.levels import LevelMap

from s01_kit import config

# ─────────────────────────────────────────────────────────────────────────────
# Trend strength: slope, separation, efficiency, integrity
# ─────────────────────────────────────────────────────────────────────────────


def efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    """
    Return the signed Kaufman efficiency ratio of `close` over `n` bars.

    ER = (close_t - close_{t-n}) / sum(|close_i - close_{i-1}|). The sign
    is the net direction, the magnitude how straight the path was.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    n : int
        Window in bars.

    Returns
    -------
    pd.Series
        Values in [-1, 1]; NaN during the first `n` bars.
    """
    net = close - close.shift(n)
    path = close.diff().abs().rolling(n).sum()
    return net / path.replace(0.0, np.nan)


# ─────────────────────────────────────────────────────────────────────────────
# Market structure: confirmed M1 swings
# ─────────────────────────────────────────────────────────────────────────────


def swing_structure(bars: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    Score HH/HL and LH/LL structure from causally confirmed swings.

    A fractal swing high at bar i (highest high of i-k..i+k) is only
    known at bar i+k, so it enters the structure at that bar. At every
    bar the last two known swing highs and lows are compared:

        bull = 0.5 * (higher high) + 0.5 * (higher low)
        bear = 0.5 * (lower high)  + 0.5 * (lower low)

    A close beyond the last swing on the wrong side (below the last low
    in a bull structure) breaks the structure and zeroes that side.

    Parameters
    ----------
    bars : pd.DataFrame
        M1 OHLC bars, oldest first.
    k : int
        Fractal half-window in bars.

    Returns
    -------
    pd.DataFrame
        Columns struct_bull, struct_bear in {0, 0.5, 1}, plus the last
        confirmed swing_high / swing_low prices (NaN until known).
    """
    window = 2 * k + 1
    high, low, close = (bars["high"].to_numpy(), bars["low"].to_numpy(),
                        bars["close"].to_numpy())
    is_high = (bars["high"] == bars["high"].rolling(window, center=True)
               .max()).to_numpy()
    is_low = (bars["low"] == bars["low"].rolling(window, center=True)
              .min()).to_numpy()

    n = len(bars)
    bull, bear = np.zeros(n), np.zeros(n)
    last_hi, last_lo = np.full(n, np.nan), np.full(n, np.nan)
    highs: list[float] = []  # confirmed swing highs, oldest first
    lows: list[float] = []
    for t in range(n):
        # The swing printed at t-k becomes visible at t.
        i = t - k
        if i >= 0 and is_high[i]:
            highs.append(high[i])
        if i >= 0 and is_low[i]:
            lows.append(low[i])
        if highs:
            last_hi[t] = highs[-1]
        if lows:
            last_lo[t] = lows[-1]
        if len(highs) < 2 or len(lows) < 2:
            continue
        hh, hl = highs[-1] > highs[-2], lows[-1] > lows[-2]
        bull[t] = 0.5 * hh + 0.5 * hl
        bear[t] = 0.5 * (not hh) + 0.5 * (not hl)
        # Structure break: price closed through the defining swing.
        if close[t] < lows[-1]:
            bull[t] = 0.0
        if close[t] > highs[-1]:
            bear[t] = 0.0
    return pd.DataFrame({"struct_bull": bull, "struct_bear": bear,
                         "swing_high": last_hi, "swing_low": last_lo},
                        index=bars.index)


# ─────────────────────────────────────────────────────────────────────────────
# Higher-timeframe bias: H1 EMA from closed bars only
# ─────────────────────────────────────────────────────────────────────────────


def h1_bias(m1: pd.DataFrame, h1_cache: pd.DataFrame) -> pd.DataFrame:
    """
    Return the H1 EMA bias of the last H1 bar closed at each M1 close.

    H1 bars = cached H1 history (ends at the chart day start) followed
    by H1 bars resampled from M1 for the rest, which gives the EMA a
    long warm-up without downloading anything new.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLC bars indexed by UTC open time.
    h1_cache : pd.DataFrame
        Cached H1 bars (chart_kit data cache).

    Returns
    -------
    pd.DataFrame
        Columns htf_bull, htf_bear in {0, 0.5, 1}, indexed like `m1`.
        Each is 0.5 for close on the trend side of the H1 EMA plus 0.5
        for an H1 EMA slope in the trend direction.
    """
    resampled = (m1[["open", "high", "low", "close"]]
                 .resample("1h", label="left", closed="left")
                 .agg({"open": "first", "high": "max", "low": "min",
                       "close": "last"}).dropna())
    older = h1_cache[h1_cache.index < resampled.index.min()]
    h1 = pd.concat([older[["open", "high", "low", "close"]], resampled])

    ema = ta.ema(h1["close"], length=config.H1_EMA_LENGTH)
    slope = ema - ema.shift(config.H1_SLOPE_BARS)
    bias = pd.DataFrame({
        "htf_bull": 0.5 * (h1["close"] > ema) + 0.5 * (slope > 0),
        "htf_bear": 0.5 * (h1["close"] < ema) + 0.5 * (slope < 0),
    })
    # An H1 bar opening at T is known at T + 1h, i.e. at the close of
    # the M1 bar opening at T + 59 min. Key both sides by "known at".
    bias.index = bias.index + pd.Timedelta(hours=1)
    known_at = m1.index + pd.Timedelta(minutes=1)
    aligned = bias.reindex(bias.index.union(known_at)).ffill()
    out = aligned.loc[known_at]
    out.index = m1.index
    return out.fillna(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Room to the next opposing HTF zone
# ─────────────────────────────────────────────────────────────────────────────


def zone_room(close: pd.Series, level_map: LevelMap) -> pd.DataFrame:
    """
    Distance from close to the next HTF zone against each direction.

    For a long, the obstacle is the nearest zone whose top is above the
    close (price inside a zone has zero room). Roles from the level map
    are ignored on purpose: a broken support is resistance from below.

    Parameters
    ----------
    close : pd.Series
        M1 closes.
    level_map : LevelMap
        HTF zones built as of the chart day start.

    Returns
    -------
    pd.DataFrame
        room_bull, room_bear in D1 ATR units; inf when no zone exists on
        that side within the map's selection range.
    """
    price = close.to_numpy()[:, None]
    lows = np.array([z.low for z in level_map.zones])[None, :]
    highs = np.array([z.high for z in level_map.zones])[None, :]
    if lows.size == 0:
        inf = np.full(len(close), np.inf)
        return pd.DataFrame({"room_bull": inf, "room_bear": inf},
                            index=close.index)

    up = np.where(highs > price, np.maximum(lows - price, 0.0), np.inf)
    down = np.where(lows < price, np.maximum(price - highs, 0.0), np.inf)
    return pd.DataFrame({"room_bull": up.min(axis=1) / level_map.atr_d1,
                         "room_bear": down.min(axis=1) / level_map.atr_d1},
                        index=close.index)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────


def build_features(m1: pd.DataFrame, h1_cache: pd.DataFrame,
                   level_map: LevelMap) -> pd.DataFrame:
    """
    Compute every S01 feature for each M1 bar.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 bars with ema_fast, ema_slow and rsi (chart_kit indicators),
        warm-up included.
    h1_cache : pd.DataFrame
        Cached H1 bars ending at the chart day start.
    level_map : LevelMap
        HTF zone map as of the chart day start.

    Returns
    -------
    pd.DataFrame
        One row per M1 bar with the columns listed in the module
        docstring.
    """
    close, fast, slow = m1["close"], m1["ema_fast"], m1["ema_slow"]
    atr = ta.atr(m1["high"], m1["low"], close, length=config.ATR_M1_LENGTH)

    f = pd.DataFrame(index=m1.index)
    f["atr_pips"] = atr / kit_config.PIP
    f["slope_atr"] = (slow - slow.shift(config.SLOPE_BARS)) / atr
    f["sep_atr"] = (fast - slow) / atr
    f["er"] = efficiency_ratio(close, config.ER_BARS)

    above = (close > slow).astype(float)
    f["integrity_bull"] = above.rolling(config.INTEGRITY_BARS).mean()
    f["integrity_bear"] = 1.0 - f["integrity_bull"]

    # A pullback touch: the bar's range reaches back to the EMA 20.
    touch = (m1["low"] <= fast) & (m1["high"] >= fast)
    f["touches"] = touch.astype(float).rolling(config.PULLBACK_BARS).sum()

    # Direction gate: both S01 trend filters from the PDF must agree,
    # EMA 20 on the right side of EMA 200 AND EMA 200 sloping that way.
    up = (fast > slow) & (f["slope_atr"] > 0)
    down = (fast < slow) & (f["slope_atr"] < 0)
    f["direction"] = np.select([up, down], [1, -1], default=0)

    f = f.join(swing_structure(m1, config.SWING_K))
    f = f.join(h1_bias(m1, h1_cache))
    f = f.join(zone_room(close, level_map))
    f["close"] = close
    f["rsi"] = m1["rsi"]
    return f
