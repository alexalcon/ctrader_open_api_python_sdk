"""
data.py -- Trendbar download and CSV cache (Component: data_ingestion)

Fetches M1 (chart) and D1/H4/H1 (support/resistance context) trendbars
from the cTrader Open API in one connection, and caches each timeframe
as `data/<SYMBOL>_<TF>_<day>.csv` so re-runs and plot tweaks work
offline. Only missing timeframes are downloaded.

Invariants:
    - Read-only: only auth, symbol lookup and trendbar requests are sent.
    - Demo host by default; history is the same as live.
    - Trendbar prices are BID; timestamps are bar OPEN times in UTC.
    - HTF windows end at the chart day start, so cached HTF files never
      contain bars from the chart day (as-of rule).
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta

import pandas as pd

from chart_kit import config

# ─────────────────────────────────────────────────────────────────────────────
# Windows and cache
# ─────────────────────────────────────────────────────────────────────────────


def day_bounds(day: date) -> tuple[datetime, datetime]:
    """
    Return the [start, end) of `day` in CHART_TZ as aware datetimes.

    Parameters
    ----------
    day : date
        Chart day.

    Returns
    -------
    tuple of datetime
        Day start and exclusive day end.
    """
    start = datetime.combine(day, datetime.min.time(),
                             tzinfo=config.CHART_TZ)
    return start, start + timedelta(days=1)


def fetch_windows(day: date) -> dict[str, tuple[datetime, datetime]]:
    """
    Return the download window of every timeframe for one chart day.

    M1 covers the warm-up plus the day itself. HTF windows stop at the
    day start: the S/R map is what a trader could draw before the open.

    Parameters
    ----------
    day : date
        Chart day.

    Returns
    -------
    dict
        Timeframe -> (start, exclusive end).
    """
    start, end = day_bounds(day)
    windows = {"M1": (start - timedelta(days=config.M1_WARMUP_DAYS), end)}
    for tf in config.HTF_TIMEFRAMES:
        lookback = timedelta(days=config.HTF_LOOKBACK_DAYS[tf])
        windows[tf] = (start - lookback, start)
    return windows


def cache_path(tf: str, day: date):
    """Path of the cached CSV for one timeframe and chart day."""
    return config.DATA_DIR / f"{config.SYMBOL}_{tf}_{day.isoformat()}.csv"


def _read_csv(path) -> pd.DataFrame:
    """Read a cached OHLCV CSV back into a UTC-indexed frame."""
    frame = pd.read_csv(path, index_col="time", parse_dates=["time"])
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def load_or_download(day: date,
                     refresh: bool = False) -> dict[str, pd.DataFrame]:
    """
    Return M1 and HTF bars for `day`, downloading only what is missing.

    Parameters
    ----------
    day : date
        Chart day in CHART_TZ.
    refresh : bool
        If True, ignore every cached CSV and download again.

    Returns
    -------
    dict
        Timeframe ('M1', 'D1', 'H4', 'H1') -> OHLCV frame indexed by
        UTC bar open time.
    """
    windows = fetch_windows(day)
    frames: dict[str, pd.DataFrame] = {}
    missing: dict[str, tuple[datetime, datetime]] = {}
    for tf, window in windows.items():
        path = cache_path(tf, day)
        if path.exists() and not refresh:
            frames[tf] = _read_csv(path)
        else:
            missing[tf] = window

    if missing:
        downloaded = download_trendbars(config.SYMBOL, missing)
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        for tf, frame in downloaded.items():
            frame.to_csv(cache_path(tf, day))
            print(f"[data] {tf}: {len(frame):,} bars "
                  f"{frame.index.min()} -> {frame.index.max()}")
        frames.update(downloaded)
    return frames


# ─────────────────────────────────────────────────────────────────────────────
# Download (cTrader Open API, Twisted)
# ─────────────────────────────────────────────────────────────────────────────


def _load_settings(host: str = "demo"):
    """
    Load credentials through the shared `common` package.

    The project `.env` stores CTRADER_DEMO_ACCOUNT_ID /
    CTRADER_LIVE_ACCOUNT_ID, while `common.load_settings` expects
    CTRADER_ACCOUNT_ID, so the matching one is mapped in-process.

    Parameters
    ----------
    host : str
        'demo' or 'live'.

    Returns
    -------
    common.Settings
        Validated credentials and host selection.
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


def _trendbars_to_frame(trendbars: list) -> pd.DataFrame:
    """
    Decode ProtoOATrendbar messages into an OHLCV DataFrame.

    Wire format: `low` is absolute, open/high/close are deltas above
    `low`, all in 1e-5 price units.

    Parameters
    ----------
    trendbars : list of ProtoOATrendbar
        Raw bars from one or more ProtoOAGetTrendbarsRes replies.

    Returns
    -------
    pd.DataFrame
        Columns open/high/low/close/volume, indexed by UTC open time.
    """
    records = [
        {
            "time": pd.Timestamp(bar.utcTimestampInMinutes * 60, unit="s",
                                 tz="UTC"),
            "open": (bar.low + bar.deltaOpen) / 1e5,
            "high": (bar.low + bar.deltaHigh) / 1e5,
            "low": bar.low / 1e5,
            "close": (bar.low + bar.deltaClose) / 1e5,
            "volume": bar.volume,  # tick volume, not traded size
        }
        for bar in trendbars
    ]
    frame = pd.DataFrame(records, columns=["time", "open", "high", "low",
                                          "close", "volume"])
    frame = frame.drop_duplicates("time", keep="last")
    return frame.set_index("time").sort_index()


def download_trendbars(
    symbol: str,
    windows: dict[str, tuple[datetime, datetime]],
) -> dict[str, pd.DataFrame]:
    """
    Download several timeframes over one cTrader Open API connection.

    Parameters
    ----------
    symbol : str
        Broker symbol name, e.g. 'EURUSD'.
    windows : dict
        Timeframe -> (start, exclusive end), timezone-aware.

    Returns
    -------
    dict
        Timeframe -> OHLCV frame indexed by UTC bar open time.

    Raises
    ------
    RuntimeError
        On an unknown symbol or a non-retryable API error.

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

    settings = _load_settings()
    account = settings.account_id
    # 4 msg/s client-side throttle stays under the 5/s history limit.
    client = Client(settings.host, settings.port, TcpProtocol,
                    numberOfMessagesToSendPerSecond=4)
    connected = defer.Deferred()
    client.setConnectedCallback(
        lambda _c: connected.called or connected.callback(None))
    outcome: dict = {"frames": {}}
    retryable = {"REQUEST_FREQUENCY_EXCEEDED", "SERVER_IS_UNDER_MAINTENANCE"}

    @defer.inlineCallbacks
    def send(request, retries: int = 4):
        """Send one request; back off and retry on throttling."""
        for attempt in range(retries + 1):
            raw = yield client.send(request, responseTimeoutInSeconds=30)
            response = Protobuf.extract(raw)
            if type(response).__name__ != "ProtoOAErrorRes":
                return response
            if response.errorCode in retryable and attempt < retries:
                yield task.deferLater(reactor, 2 ** attempt, lambda: None)
                continue
            raise RuntimeError(
                f"{type(request).__name__}: {response.errorCode} "
                f"{response.description}")

    @defer.inlineCallbacks
    def main():
        try:
            client.startService()
            yield connected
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

            for tf, (start, end) in windows.items():
                bars = []
                step = timedelta(days=config.CHUNK_DAYS[tf])
                chunk_start = start
                while chunk_start < end:
                    chunk_end = min(chunk_start + step, end)
                    reply = yield send(msgs.ProtoOAGetTrendbarsReq(
                        ctidTraderAccountId=account,
                        symbolId=ids[symbol.upper()],
                        period=ProtoOATrendbarPeriod.Value(tf),
                        fromTimestamp=int(chunk_start.timestamp() * 1000),
                        # -1 ms: the bar opening exactly at `chunk_end`
                        # belongs to the next chunk.
                        toTimestamp=int(chunk_end.timestamp() * 1000) - 1))
                    bars.extend(reply.trendbar)
                    chunk_start = chunk_end
                outcome["frames"][tf] = _trendbars_to_frame(bars)
        except Exception as exc:
            outcome["error"] = exc
        finally:
            client.stopService()
            if reactor.running:
                reactor.stop()

    reactor.callWhenRunning(main)
    reactor.run()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["frames"]
