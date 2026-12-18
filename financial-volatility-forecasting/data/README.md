# Data directory

Do not commit raw market data unless its licence explicitly permits redistribution.

## Required input

The current notebook expects a VOLARE realised-variance CSV containing at least:

- `date`
- `symbol`
- `close_price`
- `high_price`
- `low_price`
- `rv1`, `rv5`, `rv5_ss`, `rk`
- `rsp`, `rsn`, `bv` for the SHAR/HAR-J extensions

The default configuration selects symbol `ES` and target column `rv5`.

## DAX data

The notebook downloads daily `^GDAXI` data from Yahoo Finance when no local cache is found. The cache is generated at runtime. The optional DAX intraday experiment accepts one-minute OHLC CSV data with a timestamp column and `open`, `high`, `low`, `close` columns.

Place local input files under `data/raw/` and update the paths in the notebook configuration. Keep those data files out of Git unless redistribution is allowed.
