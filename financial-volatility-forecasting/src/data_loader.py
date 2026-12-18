"""Input data loading functions."""
from pathlib import Path
import pandas as pd
import yfinance as yf


def load_volare(path, symbol="ES", start_date=None, end_date=None):
    """Load one symbol from the VOLARE realised-variance CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"VOLARE file not found: {path}")

    frame = pd.read_csv(path, parse_dates=["date"])
    required = {
        "date", "symbol", "close_price", "high_price", "low_price",
        "rv1", "rv5", "rv5_ss", "rk"
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"VOLARE file is missing columns: {sorted(missing)}")

    if symbol not in frame["symbol"].unique():
        available = sorted(frame["symbol"].dropna().unique())
        raise ValueError(f"Symbol {symbol!r} not found. Available symbols: {available}")

    selected = frame.loc[frame["symbol"] == symbol].set_index("date").sort_index()
    if start_date:
        selected = selected.loc[start_date:]
    if end_date:
        selected = selected.loc[:end_date]
    if selected.index.has_duplicates:
        raise ValueError(f"Duplicate dates found for symbol {symbol!r}")
    return selected


def load_dax_daily(start_date, end_date, cache_path=None):
    """Load cached Yahoo Finance DAX daily data or download and cache it."""
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        frame = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        end_exclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)
        frame = yf.download(
            "^GDAXI",
            start=start_date,
            end=end_exclusive.strftime("%Y-%m-%d"),
            auto_adjust=False,
            progress=False,
        )
        if frame.empty:
            raise RuntimeError("Yahoo Finance returned no DAX data.")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(cache_path)

    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    return frame.loc[start_date:end_date].dropna(subset=["High", "Low", "Close"])
