"""Classical econometric volatility forecasting models."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from ..targets import log_forecasts


def har_design(realised_variance):
    return pd.DataFrame({
        "daily": np.log(realised_variance),
        "weekly": np.log(realised_variance.rolling(5).mean()),
        "monthly": np.log(realised_variance.rolling(22).mean()),
    })


def shar_design(realised_variance, semivariance_positive, semivariance_negative):
    design = har_design(realised_variance).drop(columns="daily")
    design.insert(0, "daily_pos", np.log(semivariance_positive))
    design.insert(1, "daily_neg", np.log(semivariance_negative))
    return design


def harj_design(realised_variance, bipower_variation):
    design = har_design(realised_variance)
    design["jump_share"] = (
        (realised_variance - bipower_variation).clip(lower=0) / realised_variance
    )
    return design


def har_forecasts(realised_variance, train_end, validation_end, horizon=1):
    return log_forecasts(
        realised_variance, har_design(realised_variance),
        horizon, train_end, validation_end
    )


def garch_fit(returns, validation_end):
    return arch_model(
        returns * 100, vol="Garch", p=1, q=1, dist="normal"
    ).fit(last_obs=validation_end, disp="off")


def garch_forecast(result, returns, realised_variance, validation_end, horizon=1):
    """Generate aligned multi-step GARCH variance forecasts, rescaled to RV units."""
    n_obs = len(realised_variance)
    path = result.forecast(horizon=horizon, start=validation_end - 1).variance

    params = result.params
    scaled_returns = returns.values * 100
    manual_0 = (
        params["omega"]
        + params["alpha[1]"] * (scaled_returns[validation_end - 1] - params["mu"]) ** 2
        + params["beta[1]"] * result.conditional_volatility.iloc[validation_end - 1] ** 2
    )
    manual_1 = (
        params["omega"]
        + params["alpha[1]"] * (scaled_returns[validation_end] - params["mu"]) ** 2
        + params["beta[1]"] * manual_0
    )
    assert path.index[0] == realised_variance.index[validation_end - 1]
    assert np.allclose(
        path.iloc[:, 0].iloc[:2].values, [manual_0, manual_1], rtol=1e-4
    )

    rows = path.loc[realised_variance.index[validation_end - 1:n_obs - horizon]]
    assert rows.notna().all().all()
    average = rows.iloc[:, :horizon].mean(axis=1).values / 1e4
    fitted_var = (result.conditional_volatility.iloc[:validation_end] ** 2) / 1e4
    return average * (realised_variance.iloc[:validation_end].mean() / fitted_var.mean())
