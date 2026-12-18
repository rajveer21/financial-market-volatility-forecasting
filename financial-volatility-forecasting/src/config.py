"""Default project configuration.

The original end-to-end notebook has its own CONFIG dictionary. Keep settings
consistent when changing either location.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"

DEFAULT_CONFIG = {
    "volare_path": RAW_DATA_DIR / "realized_variance_futures_20261030.csv",
    "target_symbol": "ES",
    "target_column": "rv5",
    "robustness_columns": ["rv1", "rv5", "rv5_ss", "rk"],
    "dax_minute_path": None,
    "dax_session": None,
    "min_coverage": 0.8,
    "start_date": "2013-09-30",
    "end_date": "2026-10-30",
    "dax_cache_path": PROCESSED_DATA_DIR / "dax_yahoo_daily.csv",
    "split": (0.60, 0.20, 0.20),
    "horizons": (1, 5, 22),
    "seq_len": 22,
    "n_seeds": 5,
    "n_seeds_long": 3,
    "ctx_len": 128,
    "chronos_models": {
        "tiny": "amazon/chronos-t5-tiny",
        "small": "amazon/chronos-t5-small",
    },
    "timesfm_model": "google/timesfm-2.5-200m-transformers",
    "regime_quantile": 0.75,
    "max_log_range": 0.25,
    "mcs_reps": 1000,
    "output_dir": OUTPUT_DIR,
}
