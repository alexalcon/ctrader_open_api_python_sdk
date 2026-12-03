"""
levels.py -- HTF S/R confluence map (Component: feature_pipeline)

Builds the "pre-market map" for one chart day from D1, H4 and H1 bars:
structural zones, the nearest obstacles above and below price, and the
swing-structure regime of each timeframe.

Algorithm:
    1. As-of cut: keep only HTF bars CLOSED before the chart day start.
    2. Pivots: fractal swing highs/lows per timeframe (k bars each side)
       plus the prior NY-close day high/low (PDH/PDL).
    3. Votes: each pivot votes TF_WEIGHT[tf] * 0.5 ** (age / half-life).
    4. Zones: strongest-first clustering. The strongest unassigned pivot
       seeds a zone that absorbs every pivot within half a zone width
       (ZONE_WIDTH_ATR * D1 ATR) of it; repeat until none are left.
    5. Score: sum of votes * (1 + CONFLUENCE_BONUS * (n_timeframes - 1)).
    6. Select: zones within SELECT_RANGE_ATR of the as-of price with
       >= MIN_CONFLUENCE timeframes, plus the nearest zone above and
       below regardless of confluence, capped at MAX_ZONES by score.
    7. Regime: per timeframe, HH+HL -> 'up', LH+LL -> 'down', else
       'range', from the last two swing highs and lows.

Invariants:
    - No lookahead: the map uses only bars closed at the as-of time.
    - Zone height scales with D1 ATR, never a fixed pip count.
    - Roles (support/resistance) are relative to the as-of price; a zone
      price is trading inside is a 'pivot' zone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from chart_kit import config
from chart_kit.indicators import last_atr

# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Pivot:
    """One HTF price reaction that votes for a level."""

    tf: str  # 'D1' | 'H4' | 'H1'
    kind: str  # 'high' | 'low'
    source: str  # 'swing' | 'PDH' | 'PDL'
    time: pd.Timestamp  # bar open time, UTC
    price: float
    vote: float  # TF weight after recency decay


@dataclass(frozen=True)
class Zone:
    """
    A price band where several HTF pivots agree.

    `role` is relative to the as-of price: 'resistance' above it,
    'support' below it, 'pivot' when price opens inside the band.
    """

    low: float
    high: float
    pivots: tuple[Pivot, ...]
    score: float
    role: str = "pivot"

    @property
    def mid(self) -> float:
        """Band centre, used for distances and labels."""
        return (self.low + self.high) / 2

    @property
    def timeframes(self) -> tuple[str, ...]:
        """Distinct timeframes that voted, highest first."""
        present = {p.tf for p in self.pivots}
        return tuple(tf for tf in config.HTF_TIMEFRAMES if tf in present)

    @property
    def confluence(self) -> int:
        """Number of distinct timeframes agreeing on this zone (1-3)."""
        return len(self.timeframes)

    @property
    def tags(self) -> tuple[str, ...]:
        """Special references inside the zone, e.g. ('PDH',)."""
        return tuple(sorted({p.source for p in self.pivots
                             if p.source != "swing"}))


@dataclass(frozen=True)
class LevelMap:
    """Everything the chart needs to draw the HTF context for one day."""

    as_of: pd.Timestamp  # chart day start, UTC
    ref_price: float  # last M1 close before as_of
    atr_d1: float  # D1 ATR, the zone-sizing unit
    zones: tuple[Zone, ...]  # selected zones, sorted by price
    regime: dict[str, str] = field(default_factory=dict)  # tf -> regime


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1-3: as-of cut and pivots
# ─────────────────────────────────────────────────────────────────────────────


def closed_bars(bars: pd.DataFrame, tf: str,
                as_of: pd.Timestamp) -> pd.DataFrame:
    """
    Keep only bars that had closed at `as_of`.

    A bar closes when the next one opens. Using the next open (not open
    + nominal period) stays correct across DST shifts, when a cTrader
    D1 bar lasts 23 or 25 hours. The last bar has no successor, so its
    nominal period is used.

    Parameters
    ----------
    bars : pd.DataFrame
        OHLC frame indexed by UTC open time.
    tf : str
        Timeframe key of TF_MINUTES.
    as_of : pd.Timestamp
        Cut-off instant, UTC.

    Returns
    -------
    pd.DataFrame
        The closed bars only.
    """
    nominal_close = bars.index + pd.Timedelta(minutes=config.TF_MINUTES[tf])
    next_open = bars.index.to_series().shift(-1)
    close_time = next_open.fillna(pd.Series(nominal_close,
                                            index=bars.index))
    return bars[close_time.to_numpy() <= as_of]


def find_pivots(bars: pd.DataFrame, tf: str) -> list[Pivot]:
    """
    Detect confirmed fractal swing highs and lows on one timeframe.

    A swing high is a bar whose high is the maximum of the window
    spanning k bars on each side. The centred rolling window is NaN for
    the last k bars, so unconfirmed swings are never returned.

    Parameters
    ----------
    bars : pd.DataFrame
        Closed OHLC bars, oldest first.
    tf : str
        Timeframe key; selects window, weight and half-life.

    Returns
    -------
    list of Pivot
        Swing highs and lows with recency-decayed votes.
    """
    k = config.PIVOT_WINDOW[tf]
    window = 2 * k + 1
    is_high = bars["high"] == bars["high"].rolling(window,
                                                   center=True).max()
    is_low = bars["low"] == bars["low"].rolling(window, center=True).min()

    # Age in bars of this timeframe, so half-lives read naturally per TF.
    age = np.arange(len(bars))[::-1]
    vote = config.TF_WEIGHT[tf] * 0.5 ** (age / config.HALF_LIFE_BARS[tf])

    pivots = []
    for i, (t, row) in enumerate(bars.iterrows()):
        if is_high.iloc[i]:
            pivots.append(Pivot(tf, "high", "swing", t, row["high"],
                                vote[i]))
        if is_low.iloc[i]:
            pivots.append(Pivot(tf, "low", "swing", t, row["low"], vote[i]))
    return pivots


def prior_day_pivots(d1: pd.DataFrame) -> list[Pivot]:
    """
    Return the prior day's high and low (PDH/PDL) as full-weight pivots.

    The day is the last CLOSED cTrader D1 bar, i.e. a New York-close
    session. PDH/PDL are among the most watched intraday obstacles but
    are rarely fractal swings, so they are added explicitly.

    Parameters
    ----------
    d1 : pd.DataFrame
        Closed D1 bars.

    Returns
    -------
    list of Pivot
        [PDH, PDL], or empty if no D1 bar is available.
    """
    if d1.empty:
        return []
    t, last = d1.index[-1], d1.iloc[-1]
    weight = config.TF_WEIGHT["D1"]
    return [
        Pivot("D1", "high", "PDH", t, last["high"], weight),
        Pivot("D1", "low", "PDL", t, last["low"], weight),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4-6: clustering, scoring and selection
# ─────────────────────────────────────────────────────────────────────────────


def cluster_zones(pivots: list[Pivot], atr_d1: float) -> list[Zone]:
    """
    Merge pivots into zones, strongest pivot first.

    Seeding from the strongest pivot keeps each zone centred on the
    level that matters most, and avoids the chaining of a plain
    sort-and-split pass, where a ladder of nearby pivots would merge
    into one tall, meaningless band.

    Parameters
    ----------
    pivots : list of Pivot
        Pivots from all timeframes.
    atr_d1 : float
        D1 ATR in price units; sets zone width.

    Returns
    -------
    list of Zone
        Unselected, role-less zones.
    """
    half_width = config.ZONE_WIDTH_ATR * atr_d1 / 2
    min_half = config.ZONE_MIN_WIDTH_ATR * atr_d1 / 2
    remaining = sorted(pivots, key=lambda p: p.vote, reverse=True)

    zones = []
    while remaining:
        seed = remaining[0]
        members = [p for p in remaining
                   if abs(p.price - seed.price) <= half_width]
        remaining = [p for p in remaining if p not in members]

        low = min(p.price for p in members)
        high = max(p.price for p in members)
        mid = (low + high) / 2
        low, high = min(low, mid - min_half), max(high, mid + min_half)

        n_tf = len({p.tf for p in members})
        score = (sum(p.vote for p in members)
                 * (1 + config.CONFLUENCE_BONUS * (n_tf - 1)))
        zones.append(Zone(low, high, tuple(members), score))
    return zones


def _with_role(zone: Zone, ref_price: float) -> Zone:
    """Return `zone` tagged as resistance, support or pivot."""
    if zone.low > ref_price:
        role = "resistance"
    elif zone.high < ref_price:
        role = "support"
    else:
        role = "pivot"
    return Zone(zone.low, zone.high, zone.pivots, zone.score, role)


def select_zones(zones: list[Zone], ref_price: float,
                 atr_d1: float) -> list[Zone]:
    """
    Keep the zones that act as nearby obstacles for the chart day.

    Parameters
    ----------
    zones : list of Zone
        Output of cluster_zones.
    ref_price : float
        As-of price the roles and distances are measured from.
    atr_d1 : float
        D1 ATR in price units; sets the search range.

    Returns
    -------
    list of Zone
        Selected zones with roles, sorted by price ascending.
    """
    reach = config.SELECT_RANGE_ATR * atr_d1
    nearby = [_with_role(z, ref_price) for z in zones
              if abs(z.mid - ref_price) <= reach]

    # The nearest obstacle on each side is always kept: even a single-TF
    # level is the first thing price meets.
    above = [z for z in nearby if z.role == "resistance"]
    below = [z for z in nearby if z.role == "support"]
    must_keep = {id(z) for z in nearby if z.role == "pivot"}
    if above:
        must_keep.add(id(min(above, key=lambda z: z.low)))
    if below:
        must_keep.add(id(max(below, key=lambda z: z.high)))

    eligible = [z for z in nearby
                if z.confluence >= config.MIN_CONFLUENCE
                or id(z) in must_keep]
    eligible.sort(key=lambda z: (id(z) in must_keep, z.score),
                  reverse=True)
    return sorted(eligible[:config.MAX_ZONES], key=lambda z: z.mid)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 7: regime
# ─────────────────────────────────────────────────────────────────────────────


def swing_regime(pivots: list[Pivot]) -> str:
    """
    Classify trend from the last two swing highs and lows.

    Parameters
    ----------
    pivots : list of Pivot
        Swing pivots of ONE timeframe (PDH/PDL excluded).

    Returns
    -------
    str
        'up' (HH + HL), 'down' (LH + LL), 'range' (mixed) or 'n/a'
        (fewer than two swings of either kind).
    """
    highs = [p.price for p in sorted(pivots, key=lambda p: p.time)
             if p.kind == "high"]
    lows = [p.price for p in sorted(pivots, key=lambda p: p.time)
            if p.kind == "low"]
    if len(highs) < 2 or len(lows) < 2:
        return "n/a"
    higher_high, higher_low = highs[-1] > highs[-2], lows[-1] > lows[-2]
    if higher_high and higher_low:
        return "up"
    if not higher_high and not higher_low:
        return "down"
    return "range"


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────


def build_level_map(htf: dict[str, pd.DataFrame], m1: pd.DataFrame,
                    as_of: pd.Timestamp) -> LevelMap:
    """
    Build the HTF support/resistance map for one chart day.

    Parameters
    ----------
    htf : dict
        'D1' / 'H4' / 'H1' -> OHLC frames (may include unclosed bars;
        they are cut here).
    m1 : pd.DataFrame
        M1 bars; only the last close before `as_of` is read.
    as_of : pd.Timestamp
        Chart day start, UTC.

    Returns
    -------
    LevelMap
        Selected zones, regimes and the sizing context.

    Raises
    ------
    ValueError
        If there is no M1 bar before `as_of` or too few D1 bars for ATR.
    """
    closed = {tf: closed_bars(htf[tf], tf, as_of)
              for tf in config.HTF_TIMEFRAMES}
    atr_d1 = last_atr(closed["D1"])

    before = m1[m1.index < as_of]
    if before.empty:
        raise ValueError(f"no M1 bar before {as_of}; widen the warm-up")
    ref_price = float(before["close"].iloc[-1])

    swings = {tf: find_pivots(closed[tf], tf)
              for tf in config.HTF_TIMEFRAMES}
    all_pivots = [p for tf_pivots in swings.values() for p in tf_pivots]
    all_pivots += prior_day_pivots(closed["D1"])

    zones = cluster_zones(all_pivots, atr_d1)
    return LevelMap(
        as_of=as_of,
        ref_price=ref_price,
        atr_d1=atr_d1,
        zones=tuple(select_zones(zones, ref_price, atr_d1)),
        regime={tf: swing_regime(swings[tf])
                for tf in config.HTF_TIMEFRAMES},
    )
