"""Forecast target construction."""
import numpy as np


def make_targets(realised_variance, horizon):
    """Average realised variance over the next `horizon` trading days."""
    return realised_variance.rolling(horizon).mean().shift(-horizon)


def log_forecasts(realised_variance, design, horizon, train_end, validation_end):
    """Fit log-linear HAR-style forecasts with HAC standard errors and smearing."""
    import pandas as pd
    import statsmodels.api as sm

    n_obs = len(realised_variance)
    target = np.log(make_targets(realised_variance, horizon))
    output = {}
    for label, fit_end, origins in (
        ("val", train_end, np.arange(train_end - 1, validation_end - horizon)),
        ("test", validation_end, np.arange(validation_end - 1, n_obs - horizon)),
    ):
        fit_data = pd.concat(
            [
                design.iloc[:fit_end - horizon],
                target.iloc[:fit_end - horizon].rename("y"),
            ],
            axis=1,
        ).dropna()
        fit = sm.OLS(
            fit_data["y"], sm.add_constant(fit_data.drop(columns="y"))
        ).fit(cov_type="HAC", cov_kwds={"maxlags": max(5, horizon)})
        smearing = np.exp(fit.resid).mean()
        exog = sm.add_constant(design.iloc[origins], has_constant="add")
        output[label] = np.exp(fit.predict(exog).values) * smearing
        output["fit"] = fit
    return output
