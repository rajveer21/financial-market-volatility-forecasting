"""Data cleaning and realised-variance proxy construction."""
from pathlib import Path
import numpy as np
import pandas as pd


def parkinson(high, low, max_log_range=0.25):
    """Parkinson range-based daily variance estimate."""
    log_range = np.log(high / low)
    variance = log_range ** 2 / (4 * np.log(2))
    return variance.where((log_range > 0) & (log_range <= max_log_range))


def load_minute_bars(path, session=None):
    """Read one or more one-minute OHLC CSV files."""
    path = Path(path)
    csv_files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not csv_files or not all(file.exists() for file in csv_files):
        raise FileNotFoundError(f"No 1-minute data found at {path}")

    frames = []
    for file in csv_files:
        bars = pd.read_csv(file)
        bars.columns = [column.strip().lower() for column in bars.columns]
        time_col = next(
            (column for column in bars.columns
             if column in ("gmt time", "time", "timestamp", "datetime", "date")),
            None,
        )
        if time_col is None or not {"open", "high", "low", "close"} <= set(bars.columns):
            raise ValueError(
                f"{file.name}: expected a time column and open/high/low/close; "
                f"found {list(bars.columns)}"
            )
        bars.index = (
            pd.to_datetime(bars.pop(time_col), dayfirst=True, format="mixed", utc=True)
            .dt.tz_convert(None)
        )
        frames.append(bars[["open", "high", "low", "close"]])

    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated()]
    combined = combined[
        (combined["close"] > 0)
        & (combined["high"] >= combined["low"])
        & (combined["low"] > 0)
    ]
    return combined.between_time(*session) if session else combined


def daily_measures(bars, min_coverage=0.8):
    """Aggregate one-minute bars into daily 1- and 5-minute realised variance."""
    close = bars["close"]
    day = close.index.normalize()
    observed = close.groupby(day).count()
    complete = observed >= min_coverage * observed.median()

    grid = close.resample("1min").last()
    grid = grid.groupby(grid.index.normalize()).ffill()
    output = {}
    for label, step in (("rv1", 1), ("rv5", 5)):
        sampled = grid[grid.index.minute % step == 0]
        returns = np.log(sampled).groupby(sampled.index.normalize()).diff()
        output[label] = (returns ** 2).groupby(returns.index.normalize()).sum(min_count=1)

    daily = pd.DataFrame(output)
    daily = daily[complete.reindex(daily.index).fillna(False)]
    daily["ret"] = np.log(close.groupby(day).last().loc[daily.index]).diff()
    return daily


def align_variance_and_returns(variance, returns):
    """Keep only dates where both variance and return observations exist."""
    dates = variance.dropna().index.intersection(returns.dropna().index).sort_values()
    return pd.DataFrame({"rv": variance.loc[dates], "ret": returns.loc[dates]})
