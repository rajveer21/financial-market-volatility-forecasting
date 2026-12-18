"""Forecast-combination utilities."""
import itertools
import numpy as np
from .evaluation import qlike


def simplex_grid(number_of_models, step=0.1):
    """Generate non-negative model weights that sum to one."""
    divisions = int(round(1 / step))
    return [
        np.asarray(weights) / divisions
        for weights in itertools.product(
            range(divisions + 1), repeat=number_of_models
        )
        if sum(weights) == divisions
    ]


def best_weights(actual, forecasts, step=0.1):
    """Select combination weights by minimum validation-period mean QLIKE."""
    grid = simplex_grid(forecasts.shape[1], step)
    losses = [qlike(actual, forecasts @ weights).mean() for weights in grid]
    return grid[int(np.argmin(losses))]
