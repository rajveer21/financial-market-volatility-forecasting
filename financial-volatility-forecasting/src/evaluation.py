"""Forecast accuracy and statistical comparison utilities."""
import numpy as np
from scipy import stats
from arch.bootstrap import MCS


def qlike(actual, forecast):
    actual = np.asarray(actual)
    forecast = np.asarray(forecast)
    if np.any(actual <= 0) or np.any(forecast <= 0):
        raise ValueError("QLIKE requires strictly positive actuals and forecasts.")
    ratio = actual / forecast
    return ratio - np.log(ratio) - 1


def dm_lags(sample_size, horizon):
    return max(int(np.floor(4 * (sample_size / 100) ** (2 / 9))), horizon)


def dm_test(loss_base, loss_alt, horizon=1):
    """Newey-West style Diebold-Mariano test with Harvey-Leybourne-Newbold adjustment."""
    difference = np.asarray(loss_base) - np.asarray(loss_alt)
    sample_size = len(difference)
    lags = dm_lags(sample_size, horizon)
    centred = difference - difference.mean()
    long_run_variance = centred @ centred / sample_size
    for lag in range(1, lags + 1):
        long_run_variance += (
            2 * (1 - lag / (lags + 1))
            * (centred[lag:] @ centred[:-lag]) / sample_size
        )
    if long_run_variance <= 0:
        return 0.0, 1.0
    adjustment = np.sqrt(
        (sample_size + 1 - 2 * horizon + horizon * (horizon - 1) / sample_size)
        / sample_size
    )
    statistic = difference.mean() / np.sqrt(long_run_variance / sample_size) * adjustment
    p_value = 2 * (1 - stats.t.cdf(abs(statistic), df=sample_size - 1))
    return statistic, p_value


def run_mcs(losses, size=0.10, repetitions=1000, seed=42):
    """Compute Model Confidence Set p-values, accounting for duplicate loss columns."""
    keep, aliases = [], {}
    for column in losses.columns:
        twin = next(
            (existing for existing in keep
             if np.allclose(losses[column], losses[existing])),
            None,
        )
        if twin is None:
            keep.append(column)
        else:
            aliases[column] = twin

    mcs = MCS(losses[keep], size=size, reps=repetitions, seed=seed)
    mcs.compute()
    p_values = mcs.pvalues["Pvalue"]
    return {
        column: p_values[aliases.get(column, column)]
        for column in losses.columns
    }
