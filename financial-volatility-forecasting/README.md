# Forecasting Realised Volatility of the DAX and S&P 500

A reproducible research project comparing classical econometric models, recurrent neural networks, pretrained time-series foundation models, and forecast combinations for daily realised-volatility forecasting.

## Research question

Do recurrent neural networks, pretrained time-series models or forecast combinations forecast the realised variance of the S&P 500 and the DAX more accurately than HAR-RV, and does the answer depend on forecast horizon or volatility regime?

## Project scope

The research compares forecasts at 1-, 5- and 22-trading-day horizons using:

- Naive benchmark
- HAR-RV, SHAR and HAR-J
- GARCH(1,1)
- LSTM and GRU
- Amazon Chronos
- Google TimesFM 2.5
- Validation-selected forecast combinations and a regime-based ensemble

The primary forecast loss is QLIKE. The notebook also reports Diebold-Mariano tests, Holm-adjusted p-values, Model Confidence Set results, robustness checks and economic-significance discussion.

## Repository layout

```text
financial-volatility-forecasting/
├── data/
│   ├── raw/                 # Place source datasets here (not committed)
│   ├── processed/           # Optional cleaned/cached datasets (not committed)
│   └── README.md            # Dataset instructions and provenance
├── notebooks/
│   └── Forecasting_Volatility_Thesis_8.ipynb
├── output/
│   ├── figures/
│   └── tables/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── targets.py
│   ├── evaluation.py
│   ├── ensemble.py
│   └── models/
│       ├── __init__.py
│       ├── classical.py
│       ├── neural.py
│       └── foundation.py
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

## Data and comparability

The notebook currently uses different realised-variance constructions across markets. These should not be described as perfectly identical targets.

- **S&P 500 futures:** the VOLARE dataset, using E-mini S&P 500 futures (`ES`) and the `rv5` realised-variance column by default. This is a futures series, not the cash S&P 500 index.
- **S&P 500 range proxy:** Parkinson variance calculated from the futures high/low range.
- **DAX range proxy:** daily Yahoo Finance `^GDAXI` prices, with Parkinson variance calculated from daily high/low values.
- **Optional DAX intraday series:** the notebook can add a DAX intraday realised-variance series when one-minute OHLC CSV data is supplied and `CONFIG["dax_minute_path"]` is configured.

The default sample window in the notebook is 2013-09-30 to 2026-10-30. Confirm data availability and licensing before redistributing source data.

## Quick start (Google Colab)

1. Upload this repository to GitHub (or download/clone it).
2. Open `notebooks/Forecasting_Volatility_Thesis_8.ipynb` in Google Colab.
3. Upload the VOLARE CSV file to the Colab runtime, or change `CONFIG["volare_path"]` to the correct location.
4. The notebook downloads DAX daily data from Yahoo Finance on first run and caches it under `data/dax_yahoo_daily.csv` (the current notebook may use a Colab `/content` path depending on its configuration).
5. Run the notebook from top to bottom.

The notebook installs its main packages in the setup cell. For a local environment, use:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then launch Jupyter:

```bash
jupyter lab
```

## Configuration

The full experiment configuration is currently defined near the beginning of the notebook in `CONFIG`. Important settings include:

- `target_symbol`: defaults to `ES`
- `target_column`: defaults to `rv5`
- `start_date` / `end_date`
- `horizons`: `(1, 5, 22)`
- `split`: `(0.60, 0.20, 0.20)`
- `seq_len`: 22
- `ctx_len`: 128
- `regime_quantile`: 0.75
- `mcs_reps`: 1000

The small modules in `src/` expose reusable project functions. The notebook remains the authoritative end-to-end experiment because its analysis cells share fitted objects and intermediate results across sections.

## Outputs

The notebook's final export cell writes tables and forecast files to its configured output directory, including:

- `results.csv`
- `results_by_regime.csv`
- `results_by_seed.csv`
- `model_confidence_set.csv`
- `ensemble_sensitivity.csv`
- `hybrid_weights.csv`
- `regime_counts.csv`
- `diagnostics.csv`
- Forecast CSV files for each asset and horizon
- Figures showing volatility regimes, EDA, model performance, cumulative gains and ensemble sensitivity
- `run_info.json` with configuration and package versions

Move generated files into `output/figures/` and `output/tables/` before committing selected results. Do not commit raw data, credentials, model caches or very large generated files.

## Reproducibility and limitations

- The notebook uses a fixed random seed (`42`) for repeatability, but GPU and library differences can still affect results.
- Foundation-model weights are downloaded from their model repositories and require internet access and sufficient memory.
- DAX and S&P 500 targets are constructed from different data sources and measures; cross-market comparisons require this caveat.
- The notebook uses a time-ordered train/validation/test split. Do not shuffle time-series observations.
- The reported findings should be regenerated from the exact data and configuration before being used in a final thesis submission.

## Citation

If you use this repository in academic work, cite the underlying data providers and the academic methods used (for example HAR-RV, GARCH, QLIKE, Diebold-Mariano and Model Confidence Set). Add the final bibliography and dataset citations required by your university.

## Status

Research implementation in progress. The notebook contains the complete experimental workflow; `src/` contains reusable functions extracted and organised by responsibility.
