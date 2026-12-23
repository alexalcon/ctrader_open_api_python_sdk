"""
sma_crossover_backtest.py -- EURUSD M1 SMA crossover (Component: backtest)

Downloads EURUSD M1 trendbars from the cTrader Open API, trades a fast /
slow simple moving average crossover on them, and reports the equity
curve and its performance. Pipeline:

    cTrader M1 trendbars (memory only) -> fast / slow SMA
        -> crossover signals -> next-bar-open fills, bar-close marks
        -> equity curve -> metrics (console) + chart (plot window)

Strategy:
    - Buy when the fast SMA (default 50) crosses above the slow SMA
      (default 500); sell when it crosses below. By default a sell
      closes the long AND opens a short (stop-and-reverse: always in the
      market after the first cross). --long-only makes a sell a plain
      exit.
    - Lengths are in M1 bars by default (--unit bar): the 50 SMA is the
      mean of the last 50 M1 closes and the 500 SMA of the last 500, as
      on an M1 chart. --unit day reads the lengths as trading days of
      1,440 M1 bars instead, which tracks a D1-chart SMA.

Invariants:
    - Read-only against the cTrader Open API (demo host by default):
      only auth, symbol list and trendbar requests are sent.
    - Nothing is written to disk: no CSV, no cache, no image file. Data
      stays in memory; results go to the console and a plot window.
    - No look-ahead: a cross is detected on a bar's close and filled at
      the NEXT bar's open. Equity is marked at every bar close.
    - Trendbars are BID. Longs buy at ask (bid + spread) and sell at
      bid; shorts sell at bid and buy back at ask. Commission is charged
      on every round trip.
    - Days, dates and the backtest window are UTC (cTrader default).

Simplifications:
    - Size: notional = leverage x equity at entry, in fractional EUR
      units. A 100 USD account could not trade the 1,000-unit broker
      minimum at 1:1; the percentage results are what carry over.
    - No swap / rollover financing, no slippage beyond the spread, no
      margin-call model.

Usage (from the project root, conda env ctrader_open_api_python_sdk):
    cd scripts/08_backtesting/sma_crossover_strategy/forex
    python sma_crossover_backtest.py           # 50 / 500 M1-bar SMAs
    ...  --start 2025-01-01 --end 2026-11-30   # UTC dates, inclusive
    ...  --fast 50 --slow 200                  # other lengths, in M1 bars
    ...  --long-only --leverage 10
"""
   
from __future__ import annotations

import argparse
import math
import os
import signal
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas_ta_classic as ta
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num

# ─────────────────────────────────────────────────────────────────────────────
# Defaults (each one can be overridden from the command line)
# ─────────────────────────────────────────────────────────────────────────────

SYMBOL = "EURUSD"
PIP = 0.0001
PRICE_TICK = 1e-5  # trendbar price unit; EURUSD quotes on this grid

FAST_LENGTH = 50
SLOW_LENGTH = 500
SMA_UNIT = "bar"  # 'bar' (one M1 bar) or 'day' (1,440 M1 bars each)

# FX trades 24 h Monday-Friday, so a trading day is 1,440 M1 bars.
# Weekends have no bars, so an N-day window spans N trading days, the
# same span as an N-period SMA on a D1 chart.
BARS_PER_DAY = 1440

# Backtest window when --start is omitted: the TEST_DAYS calendar days
# ending at --end (which defaults to yesterday).
# Two years is about 742,000 M1 bars, which gives the 50 / 500 cross
# thousands of trades, enough to judge it. With --unit day it gives only
# a handful.
TEST_DAYS = 730

INITIAL_CAPITAL = 100.0  # USD; EURUSD P&L is in USD, so no conversion
LEVERAGE = 1.0  # notional per trade = LEVERAGE x equity at entry

# Raw-spread ECN-like costs, 0.8 pip round trip in total (the same
# assumption as the S01 backtest). Trendbars are BID, so the spread is
# paid on the ask side of every fill and mark.
SPREAD_PIPS = 0.2
COMMISSION_PIPS = 0.6  # round trip, per EUR unit traded

# Sharpe annualisation: about 260 FX trading days a year (52 x 5).
TRADING_DAYS_PER_YEAR = 260

# ─────────────────────────────────────────────────────────────────────────────
# Download settings
# ─────────────────────────────────────────────────────────────────────────────

# Calendar days fetched before the test start so the slow SMA is fully
# seeded on the first test bar: N trading days ~ N x 7/5 calendar days,
# plus slack for holidays and minutes without ticks.
WARMUP_SLACK = 1.15
WARMUP_EXTRA_DAYS = 3

# One trendbar request per UTC day (<= 1,440 bars), the chunk size the
# other sandbox fetchers use. Client-side throttle of 4 msg/s stays
# under the server's 5/s limit on historical data requests.
MESSAGES_PER_SECOND = 4
RETRYABLE_ERRORS = {"REQUEST_FREQUENCY_EXCEEDED",
                    "SERVER_IS_UNDER_MAINTENANCE"}

# Give up after this many seconds without a connection or a reply. The
# SDK reconnects forever on its own, so without a limit a missing
# network would hang the script instead of failing.
NETWORK_TIMEOUT_S = 30

# ─────────────────────────────────────────────────────────────────────────────
# Chart
# ─────────────────────────────────────────────────────────────────────────────

# Slots 1-2 of the validated categorical palette for the two SMAs; the
# rest are neutral inks so they cannot be confused with either SMA.
FAST_COLOR = "#257de0"
SLOW_COLOR = "#f47230"
PRICE_COLOR = "#9c9c9c"
EQUITY_COLOR = "#191919"
BENCHMARK_COLOR = "#666666"
DRAWDOWN_COLOR = "#ec4647"
MAX_TRADE_MARKERS = 60  # above this, entry markers would hide the price


# ─────────────────────────────────────────────────────────────────────────────
# Parameters and results
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Params:
    """
    One backtest configuration, in the units the simulator uses.

    `spread` and `commission` are in price units (USD per EUR unit), so
    a cost in USD is simply units x price-unit cost.
    """

    fast: int
    slow: int
    unit: str  # 'day' | 'bar'
    long_only: bool
    capital: float
    leverage: float
    spread: float
    commission: float  # round trip

    @property
    def bars_per_unit(self) -> int:
        """M1 bars in one SMA length unit."""
        return BARS_PER_DAY if self.unit == "day" else 1

    @property
    def fast_bars(self) -> int:
        """Fast SMA window in M1 bars."""
        return self.fast * self.bars_per_unit

    @property
    def slow_bars(self) -> int:
        """Slow SMA window in M1 bars."""
        return self.slow * self.bars_per_unit

    def label(self) -> str:
        """Short human-readable description of the signal."""
        if self.unit == "day":
            sma = (f"SMA {self.fast}d / {self.slow}d "
                   f"({self.fast_bars:,} / {self.slow_bars:,} M1 bars)")
        else:
            sma = f"SMA {self.fast} / {self.slow} M1 bars"
        mode = "long only" if self.long_only else "long / short"
        return f"{sma}, {mode}"


@dataclass
class BacktestResult:
    """
    Output of run_backtest for the test window only.

    `bars` holds, per M1 bar: open, close (bid), sma_fast, sma_slow,
    position (held from the bar's open), equity (marked at the close),
    drawdown (fraction below the running peak) and buy_hold equity.
    `trades` holds one row per closed trade.
    """

    bars: pd.DataFrame
    trades: pd.DataFrame
    params: Params


# ─────────────────────────────────────────────────────────────────────────────
# Download (cTrader Open API, Twisted)
# ─────────────────────────────────────────────────────────────────────────────


def load_ctrader_settings(host: str = "demo"):
    """
    Load credentials through the shared `common` package.

    The project `.env` stores CTRADER_DEMO_ACCOUNT_ID /
    CTRADER_LIVE_ACCOUNT_ID, while `common.load_settings` expects
    CTRADER_ACCOUNT_ID, so the matching one is mapped in-process (same
    approach as chart_kit.data).

    Parameters
    ----------
    host : str
        'demo' or 'live'; used only when CTRADER_HOST is unset.

    Returns
    -------
    common.Settings
        Validated credentials. Never print it: its repr shows the
        account id.
    """
    from dotenv import load_dotenv

    from common.config import PROJECT_ROOT, load_settings

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("CTRADER_ACCOUNT_ID"):
        key = f"CTRADER_{host.upper()}_ACCOUNT_ID"
        if os.getenv(key):
            os.environ["CTRADER_ACCOUNT_ID"] = os.environ[key]
    os.environ.setdefault("CTRADER_HOST", host)
    return load_settings()


def bars_to_frame(rows: list[tuple]) -> pd.DataFrame:
    """
    Turn decoded trendbar tuples into a UTC-indexed OHLCV frame.

    Wire format: `low` is absolute, open/high/close are deltas above
    `low`, all in 1e-5 price units; the timestamp is the bar OPEN time
    in minutes since the epoch.

    Parameters
    ----------
    rows : list of tuple
        (minutes, low, delta_open, delta_high, delta_close, volume).

    Returns
    -------
    pd.DataFrame
        Columns open/high/low/close/volume, sorted and de-duplicated.
    """
    columns = ["open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=columns,
                            index=pd.DatetimeIndex([], tz="UTC"))
    raw = np.asarray(rows, dtype=np.int64)
    low = raw[:, 1]
    frame = pd.DataFrame(
        {
            "open": (low + raw[:, 2]) / 1e5,
            "high": (low + raw[:, 3]) / 1e5,
            "low": low / 1e5,
            "close": (low + raw[:, 4]) / 1e5,
            "volume": raw[:, 5],  # tick volume, not traded size
        },
        index=pd.to_datetime(raw[:, 0] * 60, unit="s", utc=True),
    )
    frame.index.name = "time"
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame.sort_index()


def download_m1(symbol: str, start: datetime,
                end: datetime) -> pd.DataFrame:
    """
    Download M1 trendbars for [start, end) over one Open API connection.

    Parameters
    ----------
    symbol : str
        Broker symbol name, e.g. 'EURUSD'.
    start, end : datetime
        UTC-aware window; `end` is exclusive.

    Returns
    -------
    pd.DataFrame
        OHLCV frame indexed by UTC bar open time (BID prices).

    Raises
    ------
    RuntimeError
        On an unknown symbol, an expired token or any other
        non-retryable API error, when the server cannot be reached or
        stops replying, and when Ctrl+C interrupts the download. Partial
        data is never returned.

    Notes
    -----
    Starts and stops the Twisted reactor, so call once per process.
    """
    from ctrader_open_api import Client, Protobuf, TcpProtocol
    from ctrader_open_api.messages import OpenApiMessages_pb2 as msgs
    from ctrader_open_api.messages.OpenApiModelMessages_pb2 import (
        ProtoOATrendbarPeriod,
    )
    from twisted.internet import defer, reactor, task
    from twisted.internet.error import (
        ConnectError, ConnectionClosed, DNSLookupError,
    )

    settings = load_ctrader_settings()
    account = settings.account_id
    client = Client(settings.host, settings.port, TcpProtocol,
                    numberOfMessagesToSendPerSecond=MESSAGES_PER_SECOND)
    connected = defer.Deferred()
    client.setConnectedCallback(
        lambda _c: connected.called or connected.callback(None))
    outcome: dict = {"rows": [], "complete": False}

    # Saturdays (UTC) carry no EURUSD bars: the week closes Friday
    # ~21:00-22:00 and reopens Sunday at the same hour.
    n_days = (end - start).days
    days = [start + timedelta(days=k) for k in range(n_days)
            if (start + timedelta(days=k)).weekday() != 5]

    @defer.inlineCallbacks
    def send(request, retries: int = 4):
        """Send one request; back off and retry on throttling."""
        for attempt in range(retries + 1):
            try:
                raw = yield client.send(
                    request, responseTimeoutInSeconds=NETWORK_TIMEOUT_S)
            except (defer.TimeoutError, ConnectError, ConnectionClosed,
                    DNSLookupError):
                # Not retried: a new connection would have to
                # authenticate again before it could ask for data.
                raise RuntimeError(
                    f"no reply from {settings.host} within "
                    f"{NETWORK_TIMEOUT_S} s; check the network and run "
                    f"again") from None
            response = Protobuf.extract(raw)
            if type(response).__name__ != "ProtoOAErrorRes":
                return response
            if response.errorCode in RETRYABLE_ERRORS and attempt < retries:
                yield task.deferLater(reactor, 2 ** attempt, lambda: None)
                continue
            hint = ""
            if response.errorCode == "CH_ACCESS_TOKEN_INVALID":
                hint = (" -> put a fresh CTRADER_ACCESS_TOKEN in .env "
                        "(Open API playground)")
            raise RuntimeError(
                f"{type(request).__name__}: {response.errorCode} "
                f"{response.description}{hint}")

    @defer.inlineCallbacks
    def main():
        try:
            client.startService()
            connected.addTimeout(NETWORK_TIMEOUT_S, reactor)
            try:
                yield connected
            except defer.TimeoutError:
                raise RuntimeError(
                    f"could not connect to {settings.host}:"
                    f"{settings.port} within {NETWORK_TIMEOUT_S} s; "
                    f"check the network") from None
            yield send(msgs.ProtoOAApplicationAuthReq(
                clientId=settings.client_id,
                clientSecret=settings.client_secret))
            yield send(msgs.ProtoOAAccountAuthReq(
                ctidTraderAccountId=account,
                accessToken=settings.access_token))
            symbols = yield send(msgs.ProtoOASymbolsListReq(
                ctidTraderAccountId=account))
            ids = {s.symbolName.upper(): s.symbolId for s in symbols.symbol}
            if symbol.upper() not in ids:
                raise RuntimeError(f"unknown symbol {symbol}")

            for k, day_start in enumerate(days, start=1):
                day_end = day_start + timedelta(days=1)
                reply = yield send(msgs.ProtoOAGetTrendbarsReq(
                    ctidTraderAccountId=account,
                    symbolId=ids[symbol.upper()],
                    period=ProtoOATrendbarPeriod.Value("M1"),
                    fromTimestamp=int(day_start.timestamp() * 1000),
                    # -1 ms: the bar opening exactly at `day_end`
                    # belongs to the next request.
                    toTimestamp=int(day_end.timestamp() * 1000) - 1))
                # Decode per reply so a million protobuf objects are
                # never held at once.
                outcome["rows"].extend(
                    (b.utcTimestampInMinutes, b.low, b.deltaOpen,
                     b.deltaHigh, b.deltaClose, b.volume)
                    for b in reply.trendbar)
                if k % 20 == 0 or k == len(days):
                    print(f"\r[data] {k:>4}/{len(days)} days  "
                          f"{len(outcome['rows']):>9,} bars  "
                          f"(at {day_start:%Y-%m-%d})", end="", flush=True)
            outcome["complete"] = True
        except Exception as exc:
            outcome["error"] = exc
        finally:
            client.stopService()
            if reactor.running:
                reactor.stop()

    # Twisted takes over Ctrl+C and never gives it back, which would
    # leave the backtest and the chart window deaf to it.
    handlers = {sig: signal.getsignal(sig)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    reactor.callWhenRunning(main)
    reactor.run()
    for sig, handler in handlers.items():
        signal.signal(sig, handler)
    print()  # end the progress line
    if "error" in outcome:
        raise outcome["error"]
    # Ctrl+C only stops the reactor: no exception reaches main(). Check
    # for completion, or a partial download would be backtested as if it
    # were the whole window.
    if not outcome["complete"]:
        raise RuntimeError("download interrupted; partial data discarded")
    return bars_to_frame(outcome["rows"])


# ─────────────────────────────────────────────────────────────────────────────
# Signals
# ─────────────────────────────────────────────────────────────────────────────


def add_smas(m1: pd.DataFrame, params: Params) -> pd.DataFrame:
    """
    Return a copy of `m1` with sma_fast and sma_slow columns.

    Both SMAs are causal (window ends at the current close) and NaN
    until their window is full, so nothing trades on a half-seeded
    average.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV frame (warm-up + test window).
    params : Params
        Supplies the SMA lengths in M1 bars.

    Returns
    -------
    pd.DataFrame
        Input columns plus sma_fast and sma_slow.

    Raises
    ------
    RuntimeError
        If there are fewer bars than the slow SMA window.
    """
    if len(m1) < params.slow_bars:
        raise RuntimeError(
            f"{len(m1):,} M1 bars < slow SMA window "
            f"{params.slow_bars:,}; widen the window or shorten the SMA")
    frame = m1.copy()
    frame["sma_fast"] = ta.sma(frame["close"], length=params.fast_bars)
    frame["sma_slow"] = ta.sma(frame["close"], length=params.slow_bars)
    return frame


def desired_position(frame: pd.DataFrame, in_test: np.ndarray,
                     params: Params) -> pd.Series:
    """
    Position wanted after each test bar's close, from SMA crosses.

    Output contract: values in {+1, -1, 0} (long, short, flat), indexed
    like the test bars. The book stays flat until the first cross inside
    the window: the signal is the cross itself, not the side the SMAs
    happen to be on when the window opens.

    Parameters
    ----------
    frame : pd.DataFrame
        Output of add_smas (warm-up + test window).
    in_test : np.ndarray of bool
        Mask of the test bars in `frame`.
    params : Params
        SMA windows (for the tie tolerance) and the long-only switch: if
        set, a cross down means flat instead of short.

    Returns
    -------
    pd.Series
        Desired position per test bar.
    """
    # Prices sit on a 1e-5 grid, so the two SMAs can be EXACTLY equal;
    # the smallest non-zero gap between them is tick / lcm(fast, slow).
    # Anything below half of that is float noise around a true tie,
    # which would otherwise fire a random one-bar cross.
    tie_tol = 0.5 * PRICE_TICK / math.lcm(params.fast_bars,
                                          params.slow_bars)
    gap = frame["sma_fast"] - frame["sma_slow"]
    # Side: +1 fast above slow, -1 below. A tie keeps the previous side,
    # so a touch that does not break through is not a cross.
    side = np.sign(gap.where(gap.abs() > tie_tol, 0.0))
    side = side.replace(0.0, np.nan).ffill()
    previous = side.shift(1)
    # The bar before the first test bar comes from the warm-up, so a
    # cross on the very first test bar is still detected.
    cross = (side != previous) & side.notna() & previous.notna()
    side, cross = side[in_test], cross[in_test]

    wanted = side.where(cross.cumsum() > 0, 0.0)
    if params.long_only:
        wanted = wanted.clip(lower=0.0)
    return wanted


# ─────────────────────────────────────────────────────────────────────────────
# Simulation
# ─────────────────────────────────────────────────────────────────────────────


def simulate(test: pd.DataFrame, position: np.ndarray,
             params: Params) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Fill the position path bar by bar and mark equity at every close.

    Each change of `position` closes the open trade and opens the next
    one at that bar's OPEN. Units are fixed per trade (leverage x
    equity at entry / entry price), so P&L compounds trade to trade.

    Parameters
    ----------
    test : pd.DataFrame
        Test bars with open and close (bid).
    position : np.ndarray
        Position held from each bar's open, in {+1, -1, 0}.
    params : Params
        Capital, leverage and costs.

    Returns
    -------
    equity : np.ndarray
        Liquidation value at each bar close: what the account would be
        worth if the open trade were closed there, exit spread and full
        commission included, so it lands exactly on the realised value
        at the exit.
    trades : pd.DataFrame
        One row per trade, the last one closed at the final bar's close
        if still open.
    """
    opens = test["open"].to_numpy()
    closes = test["close"].to_numpy()
    times = test.index
    n = len(test)
    equity = np.empty(n)
    cash = params.capital
    records = []

    # Segments of constant position: bar 0 and every switch bar.
    starts = np.flatnonzero(np.r_[True, position[1:] != position[:-1]])
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends):
        direction = position[s]
        if direction == 0 or cash <= 0:  # flat, or account wiped out
            equity[s:e] = cash
            continue

        # Long fills at ask, short at bid; the exit is the other side.
        ask_entry = params.spread if direction > 0 else 0.0
        ask_exit = params.spread if direction < 0 else 0.0
        entry = opens[s] + ask_entry
        units = params.leverage * cash / entry
        commission = params.commission * units
        marks = closes[s:e] + ask_exit
        equity[s:e] = cash + direction * units * (marks - entry) - commission

        closed_at_end = e == n
        exit_price = marks[-1] if closed_at_end else opens[e] + ask_exit
        pnl = direction * units * (exit_price - entry) - commission
        records.append({
            "side": "LONG" if direction > 0 else "SHORT",
            "entry_time": times[s],
            "entry_price": entry,
            "exit_time": times[-1] if closed_at_end else times[e],
            "exit_price": exit_price,
            "units": units,
            "pnl_usd": pnl,
            "return_pct": 100.0 * pnl / cash,
            "costs_usd": units * (params.spread + params.commission),
            "bars_held": e - s,
            "closed_at_end": closed_at_end,
        })
        cash += pnl

    return equity, pd.DataFrame(records)


def run_backtest(m1: pd.DataFrame, test_start: datetime,
                 test_end: datetime, params: Params) -> BacktestResult:
    """
    Run the SMA crossover over [test_start, test_end).

    Bars before `test_start` only seed the SMAs. If the slow SMA is not
    seeded on the first test bar (too little warm-up), the window is
    trimmed to its first seeded bar and a warning is printed.

    Parameters
    ----------
    m1 : pd.DataFrame
        M1 OHLCV, BID, warm-up included.
    test_start, test_end : datetime
        UTC-aware test window; `test_end` is exclusive.
    params : Params
        Strategy and account configuration.

    Returns
    -------
    BacktestResult
        Per-bar equity path and trade list of the test window.

    Raises
    ------
    RuntimeError
        If no test bar has a seeded slow SMA.
    """
    frame = add_smas(m1, params)
    in_test = ((frame.index >= test_start) & (frame.index < test_end)
               & frame["sma_slow"].notna().to_numpy())
    if not in_test.any():
        raise RuntimeError("no test bar has a seeded slow SMA")
    first_bar = frame.index[in_test][0]
    if first_bar - pd.Timestamp(test_start) > pd.Timedelta(days=4):
        print(f"[warn] slow SMA seeded only at {first_bar}; the test "
              f"window starts there instead of {test_start:%Y-%m-%d}")

    wanted = desired_position(frame, in_test, params)
    test = frame.loc[in_test, ["open", "close", "sma_fast",
                               "sma_slow"]].copy()
    # Fill on the next bar's open: the position held during bar t is
    # the one decided at the close of bar t-1.
    test["position"] = wanted.shift(1, fill_value=0.0).to_numpy()

    equity, trades = simulate(test, test["position"].to_numpy(), params)
    test["equity"] = equity
    # Running peak starts at the initial capital, so an early loss
    # already counts as drawdown.
    peak = np.maximum.accumulate(np.maximum(equity, params.capital))
    test["drawdown"] = (peak - equity) / peak

    # Benchmark: long from the first open to the last close, same size
    # rule and costs, to show what the signal adds over holding EURUSD.
    entry = test["open"].iloc[0] + params.spread
    units = params.leverage * params.capital / entry
    test["buy_hold"] = (params.capital
                        + units * (test["close"] - entry)
                        - units * params.commission)
    return BacktestResult(bars=test, trades=trades, params=params)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────


def daily_equity(equity: pd.Series) -> pd.Series:
    """
    Return the equity at the last bar of each UTC trading day.

    Sunday's evening bars are folded into Monday, where the FX week
    starts, so each week has five trading days instead of five plus a
    two-hour Sunday stub that would distort the daily volatility.
    """
    idx = equity.index
    days = idx.normalize() + pd.to_timedelta(
        (idx.day_of_week == 6).astype(int), unit="D")
    return equity.groupby(days).last()


def compute_metrics(result: BacktestResult) -> dict:
    """
    Summarise the equity curve and the trade list.

    Parameters
    ----------
    result : BacktestResult
        Output of run_backtest.

    Returns
    -------
    dict
        final_equity, total_return, trades, wins, win_rate,
        max_drawdown, max_drawdown_time, sharpe, profit_factor,
        avg_trade_pct, exposure, costs_usd, buy_hold_return. Ratios are
        fractions (0.05 = 5 %); undefined values are NaN.
    """
    bars, trades = result.bars, result.trades
    capital = result.params.capital
    equity = bars["equity"]

    # Sharpe on daily returns (rf = 0). M1 returns would be dominated by
    # bid/ask noise and would not annualise cleanly with sqrt(time).
    daily = np.r_[capital, daily_equity(equity).to_numpy()]
    returns = np.diff(daily) / daily[:-1]
    std = returns.std(ddof=1) if returns.size > 1 else 0.0
    sharpe = (returns.mean() / std * math.sqrt(TRADING_DAYS_PER_YEAR)
              if std > 0 else np.nan)

    n_trades = len(trades)
    pnl = trades["pnl_usd"] if n_trades else pd.Series(dtype=float)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {
        "final_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / capital - 1.0),
        "trades": n_trades,
        "wins": int((pnl > 0).sum()),
        "win_rate": float((pnl > 0).mean()) if n_trades else np.nan,
        "max_drawdown": float(bars["drawdown"].max()),
        "max_drawdown_time": bars["drawdown"].idxmax(),
        "sharpe": float(sharpe),
        "profit_factor": float(gains / losses) if losses > 0 else np.nan,
        "avg_trade_pct": (float(trades["return_pct"].mean())
                          if n_trades else np.nan),
        "exposure": float((bars["position"] != 0).mean()),
        "costs_usd": float(trades["costs_usd"].sum()) if n_trades else 0.0,
        "buy_hold_return": float(bars["buy_hold"].iloc[-1] / capital - 1.0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Output: console report and chart
# ─────────────────────────────────────────────────────────────────────────────


def print_report(result: BacktestResult, metrics: dict) -> None:
    """Print the run configuration, the metrics and the trade list."""
    p, bars, trades = result.params, result.bars, result.trades
    m = metrics
    rule = "─" * 72
    print(f"\n{SYMBOL} M1 SMA crossover backtest")
    print(rule)
    print(f"Window (UTC)       {bars.index[0]:%Y-%m-%d %H:%M} -> "
          f"{bars.index[-1]:%Y-%m-%d %H:%M}  ({len(bars):,} M1 bars)")
    print(f"Signal             {p.label()}")
    print(f"Costs              {p.spread / PIP:g} pip spread + "
          f"{p.commission / PIP:g} pip commission per round trip")
    print(f"Initial capital    {p.capital:,.2f} USD, "
          f"leverage 1:{p.leverage:g}")
    print(rule)
    print(f"Final equity       {m['final_equity']:,.2f} USD")
    print(f"Total return       {100 * m['total_return']:+.2f} %")
    if m["trades"]:
        print(f"Win rate           {100 * m['win_rate']:.1f} %  "
              f"({m['wins']} of {m['trades']} trades)")
    else:
        print("Win rate           n/a  (no crossover in the window)")
    print(f"Max drawdown       {100 * m['max_drawdown']:.2f} %  "
          f"(trough {m['max_drawdown_time']:%Y-%m-%d %H:%M})")
    print(f"Sharpe ratio       {m['sharpe']:.2f}  "
          f"(annualised, daily returns, rf = 0)")
    print(rule)
    print(f"Profit factor      {m['profit_factor']:.2f}")
    print(f"Avg trade          {m['avg_trade_pct']:+.3f} % of equity")
    print(f"Exposure           {100 * m['exposure']:.1f} % of bars "
          f"in the market")
    print(f"Costs paid         {m['costs_usd']:,.2f} USD")
    print(f"Buy & hold return  {100 * m['buy_hold_return']:+.2f} %  "
          f"(same leverage and costs)")
    print(rule)

    if trades.empty:
        return
    shown = trades if len(trades) <= 20 else pd.concat(
        [trades.head(10), trades.tail(10)])
    title = ("Trades" if len(trades) <= 20
             else f"Trades (first 10 and last 10 of {len(trades)})")
    table = shown[["side", "entry_time", "entry_price", "exit_time",
                   "exit_price", "pnl_usd", "return_pct", "bars_held"]]
    print(title)
    print(table.to_string(
        index_names=False,
        formatters={
            "entry_time": "{:%Y-%m-%d %H:%M}".format,
            "exit_time": "{:%Y-%m-%d %H:%M}".format,
            "entry_price": "{:.5f}".format,
            "exit_price": "{:.5f}".format,
            "pnl_usd": "{:+.2f}".format,
            "return_pct": "{:+.3f}".format,
        }))
    if trades["closed_at_end"].iloc[-1]:
        print("(last trade still open at the window end: closed at the "
              "final bar's close)")


def to_plot_dates(times) -> np.ndarray:
    """Return matplotlib date numbers for UTC timestamps."""
    return date2num(pd.DatetimeIndex(times).tz_convert(None).to_numpy())


def plot_results(result: BacktestResult, metrics: dict) -> plt.Figure:
    """
    Draw price + SMAs, the equity curve and the drawdown on one figure.

    Three panels share the time axis:

        price      EURUSD bid close, fast and slow SMA, trade entries
                   (when few enough to stay readable)
        equity     strategy equity, buy & hold, initial capital
        drawdown   % below the running equity peak

    Parameters
    ----------
    result : BacktestResult
        Output of run_backtest.
    metrics : dict
        Output of compute_metrics, summarised in the title.

    Returns
    -------
    plt.Figure
        The figure; the caller decides whether to show it.
    """
    p, bars, trades = result.params, result.bars, result.trades
    m = metrics
    fast_label = f"SMA {p.fast}{'d' if p.unit == 'day' else ''}"
    slow_label = f"SMA {p.slow}{'d' if p.unit == 'day' else ''}"
    # Convert the UTC index to matplotlib date numbers once: letting
    # every plot call convert a million tz-aware timestamps is what
    # makes a large chart slow, not the drawing itself.
    x = to_plot_dates(bars.index)

    fig, (price_ax, eq_ax, dd_ax) = plt.subplots(
        3, 1, figsize=(15, 9.5), sharex=True,
        gridspec_kw={"height_ratios": (2.2, 2.2, 1.0)})

    price_ax.plot(x, bars["close"], color=PRICE_COLOR,
                  linewidth=0.6, label=f"{SYMBOL} close (bid)")
    price_ax.plot(x, bars["sma_fast"], color=FAST_COLOR,
                  linewidth=1.4, label=fast_label)
    price_ax.plot(x, bars["sma_slow"], color=SLOW_COLOR,
                  linewidth=1.4, label=slow_label)
    # Direction is carried by the marker shape, so the markers can stay
    # in a neutral ink that never competes with the two SMA colours.
    if 0 < len(trades) <= MAX_TRADE_MARKERS:
        for side, marker in (("LONG", "^"), ("SHORT", "v")):
            sel = trades[trades["side"] == side]
            if not sel.empty:
                price_ax.scatter(to_plot_dates(sel["entry_time"]),
                                 sel["entry_price"],
                                 marker=marker, s=70, color=EQUITY_COLOR,
                                 edgecolor="white", linewidth=0.8,
                                 zorder=3, label=f"{side.lower()} entry")
    price_ax.set_ylabel("Price")
    price_ax.legend(loc="upper left", fontsize=9, frameon=False)

    eq_ax.plot(x, bars["equity"], color=EQUITY_COLOR,
               linewidth=1.3, label="Strategy equity")
    eq_ax.plot(x, bars["buy_hold"], color=BENCHMARK_COLOR,
               linewidth=1.0, linestyle="--", label="Buy & hold")
    eq_ax.axhline(p.capital, color=PRICE_COLOR, linewidth=0.8,
                  linestyle=":", label="Initial capital")
    eq_ax.set_ylabel("Equity (USD)")
    eq_ax.legend(loc="upper left", fontsize=9, frameon=False)

    dd_ax.fill_between(x, -100.0 * bars["drawdown"], 0.0,
                       color=DRAWDOWN_COLOR, alpha=0.35, linewidth=0)
    dd_ax.plot(x, -100.0 * bars["drawdown"],
               color=DRAWDOWN_COLOR, linewidth=0.6)
    dd_ax.set_ylabel("Drawdown %")

    locator = AutoDateLocator()
    dd_ax.xaxis.set_major_locator(locator)
    dd_ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    dd_ax.set_xlabel("UTC")
    for ax in (price_ax, eq_ax, dd_ax):
        ax.grid(alpha=0.25, linewidth=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    win_rate = (f"{100 * m['win_rate']:.1f}%" if m["trades"] else "n/a")
    fig.suptitle(
        f"{SYMBOL} M1  {p.label()}  |  "
        f"{bars.index[0]:%Y-%m-%d} -> {bars.index[-1]:%Y-%m-%d}\n"
        f"{p.capital:,.0f} USD -> {m['final_equity']:,.2f} USD "
        f"({100 * m['total_return']:+.2f}%)   win rate {win_rate} of "
        f"{m['trades']} trades   max DD {100 * m['max_drawdown']:.2f}%   "
        f"Sharpe {m['sharpe']:.2f}",
        fontsize=11)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse the command line; every default comes from the constants."""
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    parser = argparse.ArgumentParser(
        description="Backtest a fast / slow SMA crossover on EURUSD M1 "
                    "bars from the cTrader Open API.")
    # --start has no fixed default: it is resolved after parsing, so it
    # follows a user-given --end instead of always ending at yesterday.
    parser.add_argument("--start", type=date.fromisoformat, default=None,
                        help="first UTC day of the test window "
                             f"(default: the {TEST_DAYS} days ending at "
                             "--end)")
    parser.add_argument("--end", type=date.fromisoformat, default=yesterday,
                        help="last UTC day, inclusive (default: yesterday)")
    parser.add_argument("--fast", type=int, default=FAST_LENGTH)
    parser.add_argument("--slow", type=int, default=SLOW_LENGTH)
    parser.add_argument("--unit", choices=("bar", "day"), default=SMA_UNIT,
                        help="SMA length unit: single M1 bars (default), "
                             "or trading days of 1,440 M1 bars")
    parser.add_argument("--long-only", action="store_true",
                        help="a cross down exits instead of reversing")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL)
    parser.add_argument("--leverage", type=float, default=LEVERAGE)
    parser.add_argument("--spread-pips", type=float, default=SPREAD_PIPS)
    parser.add_argument("--commission-pips", type=float,
                        default=COMMISSION_PIPS,
                        help="round-trip commission in pips")
    args = parser.parse_args()
    if args.start is None:
        args.start = args.end - timedelta(days=TEST_DAYS - 1)
    if not 0 < args.fast < args.slow:
        parser.error("need 0 < --fast < --slow")
    if args.start > args.end:
        parser.error("--start is after --end")
    if args.capital <= 0 or args.leverage <= 0:
        parser.error("--capital and --leverage must be positive")
    return args


def main() -> None:
    """Download the data, run the backtest, print and plot the results."""
    args = parse_args()
    params = Params(
        fast=args.fast, slow=args.slow, unit=args.unit,
        long_only=args.long_only, capital=args.capital,
        leverage=args.leverage, spread=args.spread_pips * PIP,
        commission=args.commission_pips * PIP)

    test_start = datetime.combine(args.start, time(0), tzinfo=timezone.utc)
    test_end = datetime.combine(args.end + timedelta(days=1), time(0),
                                tzinfo=timezone.utc)
    warmup_days = WARMUP_EXTRA_DAYS + math.ceil(
        params.slow_bars / BARS_PER_DAY * 7 / 5 * WARMUP_SLACK)
    fetch_start = test_start - timedelta(days=warmup_days)
    print(f"[data] {SYMBOL} M1 {fetch_start:%Y-%m-%d} -> {args.end} UTC "
          f"({warmup_days} warm-up days for the slow SMA)")

    try:
        m1 = download_m1(SYMBOL, fetch_start, test_end)
        result = run_backtest(m1, test_start, test_end, params)
    except RuntimeError as exc:  # API or data problem: one clean line
        raise SystemExit(f"[error] {exc}") from None
    metrics = compute_metrics(result)
    print_report(result, metrics)
    plot_results(result, metrics)
    plt.show()


if __name__ == "__main__":
    main()
