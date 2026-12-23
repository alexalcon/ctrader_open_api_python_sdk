"""
sma_crossover_backtest_m15.py -- EURUSD M15 SMA crossover
(Component: backtest)

M15 version of sma_crossover_backtest.py. Downloads EURUSD M15 trendbars
from the cTrader Open API, trades a fast / slow simple moving average
crossover on them, and reports the equity curve and its performance.
Pipeline:

    cTrader M15 trendbars (memory only) -> fast / slow SMA
        -> crossover signals -> next-bar-open fills, bar-close marks
        -> equity curve -> metrics (console) + chart (plot window)

Strategy:
    - Buy when the fast SMA (default 50) crosses above the slow SMA
      (default 500); sell when it crosses below. By default a sell
      closes the long AND opens a short (stop-and-reverse: always in the
      market after the first cross). --long-only makes a sell a plain
      exit.
    - Lengths are in M15 bars by default (--unit bar), as on an M15
      chart: 50 bars are 12.5 hours of trading and 500 bars are 125
      hours, about one trading week. --unit day reads the lengths as
      trading days of 96 M15 bars instead, which tracks a D1-chart SMA.

What differs from the M1 script:
    - The signal rules, simulator and metrics do not: they are imported
      from sma_crossover_backtest.py, not copied, so both timeframes
      trade by the same rules.
    - Bars are native M15 trendbars, fetched 145 days per request
      instead of one, so five years need 13 requests.
    - The default window is five years instead of two, because the same
      SMA periods cross about 15 times less often on M15 bars.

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
    - Those of the M1 script: fractional units, no swap / rollover
      financing, no slippage beyond the spread, no margin-call model.
      Swap matters more here, as trades last days instead of hours.
    - Equity is marked every 15 minutes, so a drawdown that opens and
      closes inside one bar is not seen.

Usage (conda env ctrader_open_api_python_sdk; the .env is found from
any folder):
    cd scripts/08_backtesting/sma_crossover/forex
    python sma_crossover_backtest_m15.py       # 50 / 500 M15-bar SMAs
    ...  --start 2025-01-01 --end 2026-11-30   # UTC dates, inclusive
    ...  --fast 50 --slow 200                  # other lengths, M15 bars
    ...  --long-only --leverage 10
"""

from __future__ import annotations

import argparse
import math
import signal
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

import matplotlib.pyplot as plt
import pandas as pd

# The M1 reference lives next to this file. Running this file as a
# script puts its folder first on sys.path, so it imports by name.
from sma_crossover_backtest import (
    COMMISSION_PIPS,
    INITIAL_CAPITAL,
    LEVERAGE,
    MESSAGES_PER_SECOND,
    NETWORK_TIMEOUT_S,
    PIP,
    RETRYABLE_ERRORS,
    SPREAD_PIPS,
    SYMBOL,
    WARMUP_EXTRA_DAYS,
    WARMUP_SLACK,
    BacktestResult,
    Params,
    bars_to_frame,
    compute_metrics,
    load_ctrader_settings,
    plot_results,
    run_backtest,
)

# ─────────────────────────────────────────────────────────────────────────────
# Defaults (each one can be overridden from the command line)
# ─────────────────────────────────────────────────────────────────────────────

TIMEFRAME = "M15"

# The periods of the M1 script, so the two timeframes compare period for
# period. The same count of bars spans 15 times more market time here.
FAST_LENGTH = 50
SLOW_LENGTH = 500
SMA_UNIT = "bar"  # 'bar' (one M15 bar) or 'day' (96 M15 bars each)

# FX trades 24 h Monday-Friday: 24 h x 4 bars per hour.
BARS_PER_DAY = 96

# Backtest window when --start is omitted: the TEST_DAYS calendar days
# ending at --end (which defaults to yesterday).
# Five years is about 124,000 M15 bars, which gives the 50 / 500 cross a
# few hundred trades. The two years of the M1 script would give fewer
# than 200, too few to tell a small edge from luck.
TEST_DAYS = 1826

# ─────────────────────────────────────────────────────────────────────────────
# Download settings
# ─────────────────────────────────────────────────────────────────────────────

# The server returns at most 14,000 bars per trendbar request. It does
# not report the cut: it keeps the newest bars and drops the oldest
# (measured on the demo host, 2026-12-22). A chunk that cannot hold more
# bars than that, even with no weekend in it, can never be cut.
MAX_BARS_PER_REPLY = 14_000
CHUNK_DAYS = MAX_BARS_PER_REPLY // BARS_PER_DAY  # 145


# ─────────────────────────────────────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class M15Params(Params):
    """
    Backtest configuration with the SMA lengths counted in M15 bars.

    Only the bar size changes. The imported signal and simulator code
    reads fast_bars / slow_bars, which follow from bars_per_unit.
    """

    @property
    def bars_per_unit(self) -> int:
        """M15 bars in one SMA length unit."""
        return BARS_PER_DAY if self.unit == "day" else 1

    def label(self) -> str:
        """Short human-readable description of the signal."""
        if self.unit == "day":
            sma = (f"SMA {self.fast}d / {self.slow}d ({self.fast_bars:,} / "
                   f"{self.slow_bars:,} {TIMEFRAME} bars)")
        else:
            sma = f"SMA {self.fast} / {self.slow} {TIMEFRAME} bars"
        mode = "long only" if self.long_only else "long / short"
        return f"{sma}, {mode}"


# ─────────────────────────────────────────────────────────────────────────────
# Download (cTrader Open API, Twisted)
# ─────────────────────────────────────────────────────────────────────────────


def warmup_calendar_days(slow_bars: int) -> int:
    """
    Return the calendar days to fetch before the test window.

    Enough for an SMA of `slow_bars` M15 bars to be seeded on the first
    test bar: N trading days ~ N x 7/5 calendar days, plus the slack of
    the M1 script for holidays and bars without ticks.
    """
    return WARMUP_EXTRA_DAYS + math.ceil(
        slow_bars / BARS_PER_DAY * 7 / 5 * WARMUP_SLACK)


def download_m15(symbol: str, start: datetime,
                 end: datetime) -> pd.DataFrame:
    """
    Download M15 trendbars for [start, end) over one Open API connection.

    Same connection handling as download_m1 of the M1 script, with the
    M15 period and CHUNK_DAYS days per request.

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

    chunk_starts = [start + timedelta(days=k)
                    for k in range(0, (end - start).days, CHUNK_DAYS)]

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

            for k, chunk_start in enumerate(chunk_starts, start=1):
                chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS), end)
                reply = yield send(msgs.ProtoOAGetTrendbarsReq(
                    ctidTraderAccountId=account,
                    symbolId=ids[symbol.upper()],
                    period=ProtoOATrendbarPeriod.Value(TIMEFRAME),
                    fromTimestamp=int(chunk_start.timestamp() * 1000),
                    # -1 ms: the bar opening exactly at `chunk_end`
                    # belongs to the next request.
                    toTimestamp=int(chunk_end.timestamp() * 1000) - 1))
                outcome["rows"].extend(
                    (b.utcTimestampInMinutes, b.low, b.deltaOpen,
                     b.deltaHigh, b.deltaClose, b.volume)
                    for b in reply.trendbar)
                print(f"\r[data] {k:>3}/{len(chunk_starts)} requests  "
                      f"{len(outcome['rows']):>9,} bars  "
                      f"(to {chunk_end:%Y-%m-%d})", end="", flush=True)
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


def require_seeded_window(m15: pd.DataFrame, test_start: datetime,
                          test_end: datetime, slow_bars: int) -> None:
    """
    Check that at least one test bar has the slow SMA seeded.

    The imported M1 code makes the same check but words its error for M1
    bars, so it is made here first.

    Raises
    ------
    RuntimeError
        If no bar of [test_start, test_end) has `slow_bars` closes.
    """
    seeded = m15.index[slow_bars - 1:]
    if not ((seeded >= test_start) & (seeded < test_end)).any():
        raise RuntimeError(
            f"{len(m15):,} {TIMEFRAME} bars leave no test bar with the "
            f"{slow_bars:,}-bar slow SMA seeded; widen the window or "
            f"shorten the SMA")


# ─────────────────────────────────────────────────────────────────────────────
# Output: console report and chart
# ─────────────────────────────────────────────────────────────────────────────


def print_report(result: BacktestResult, metrics: dict) -> None:
    """Print the run configuration, the metrics and the trade list."""
    p, bars, trades = result.params, result.bars, result.trades
    m = metrics
    rule = "─" * 72
    print(f"\n{SYMBOL} {TIMEFRAME} SMA crossover backtest")
    print(rule)
    print(f"Window (UTC)       {bars.index[0]:%Y-%m-%d %H:%M} -> "
          f"{bars.index[-1]:%Y-%m-%d %H:%M}  "
          f"({len(bars):,} {TIMEFRAME} bars)")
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


def retitle(fig: plt.Figure) -> plt.Figure:
    """
    Name the M15 timeframe in the title of an imported M1 chart.

    The M1 charts take every other text from the result and its Params,
    so the title is the only place where they name their timeframe.
    """
    fig.suptitle(fig.get_suptitle().replace(
        f"{SYMBOL} M1 ", f"{SYMBOL} {TIMEFRAME} ", 1), fontsize=11)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse the command line; every default comes from the constants."""
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    parser = argparse.ArgumentParser(
        description="Backtest a fast / slow SMA crossover on EURUSD M15 "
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
                        help="SMA length unit: single M15 bars (default), "
                             f"or trading days of {BARS_PER_DAY} M15 bars")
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
    params = M15Params(
        fast=args.fast, slow=args.slow, unit=args.unit,
        long_only=args.long_only, capital=args.capital,
        leverage=args.leverage, spread=args.spread_pips * PIP,
        commission=args.commission_pips * PIP)

    test_start = datetime.combine(args.start, time(0), tzinfo=timezone.utc)
    test_end = datetime.combine(args.end + timedelta(days=1), time(0),
                                tzinfo=timezone.utc)
    warmup_days = warmup_calendar_days(params.slow_bars)
    fetch_start = test_start - timedelta(days=warmup_days)
    print(f"[data] {SYMBOL} {TIMEFRAME} {fetch_start:%Y-%m-%d} -> "
          f"{args.end} UTC ({warmup_days} warm-up days for the slow SMA)")

    try:
        m15 = download_m15(SYMBOL, fetch_start, test_end)
        require_seeded_window(m15, test_start, test_end, params.slow_bars)
        result = run_backtest(m15, test_start, test_end, params)
    except RuntimeError as exc:  # API or data problem: one clean line
        raise SystemExit(f"[error] {exc}") from None
    metrics = compute_metrics(result)
    print_report(result, metrics)
    retitle(plot_results(result, metrics))
    plt.show()


if __name__ == "__main__":
    main()
