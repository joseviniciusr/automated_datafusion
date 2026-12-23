"""Figures of merit compared with values worked out by hand.

The synthetic data generator is deliberately not used here: a defect shared by the generator
and the metrics would remain unnoticed.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import iqr, ttest_1samp
from sklearn.metrics import mean_absolute_error, r2_score

from auto_datafusion.metrics import compute_regression_metrics

# Residuals: -1, 0, 1, 2 -> sum of squares 6, sum of absolute values 4, mean 0.5.
Y_TRUE = [2.0, 4.0, 6.0, 8.0]
Y_PRED = [3.0, 4.0, 5.0, 6.0]


def test_values_worked_out_by_hand():
    metrics = compute_regression_metrics(Y_TRUE, Y_PRED)
    assert metrics.n == 4
    assert metrics.RMSE == pytest.approx(math.sqrt(6 / 4))
    assert metrics.MAE == pytest.approx(1.0)
    assert metrics.R2 == pytest.approx(1 - 6 / 20)  # total sum of squares: 9 + 1 + 1 + 9
    assert metrics.r2_pearson == pytest.approx(1.0)  # y_pred = 2 + y_true / 2
    assert metrics.Bias == pytest.approx(0.5)
    assert metrics.SEP == pytest.approx(math.sqrt(5 / 3))  # 2.25 + 0.25 + 0.25 + 2.25
    assert metrics.tBias == pytest.approx(0.5 * 2 / math.sqrt(5 / 3))
    assert metrics.RPD == pytest.approx(math.sqrt(20 / 3) / math.sqrt(6 / 4))
    assert metrics.RPIQ == pytest.approx(3 / math.sqrt(6 / 4))  # quartiles 3.5 and 6.5


def test_ddof_changes_only_rpd():
    sample = compute_regression_metrics(Y_TRUE, Y_PRED, ddof=1).to_dict()
    population = compute_regression_metrics(Y_TRUE, Y_PRED, ddof=0).to_dict()
    assert population.pop("RPD") == pytest.approx(math.sqrt(20 / 4) / math.sqrt(6 / 4))
    sample.pop("RPD")
    assert sample == population


@pytest.mark.parametrize("seed", range(5))
def test_agreement_with_independent_implementations(seed):
    rng = np.random.RandomState(seed)
    y = rng.normal(5, 2, 37)
    p = y + rng.normal(0.3, 1, 37)
    metrics = compute_regression_metrics(y, p)
    assert metrics.R2 == pytest.approx(r2_score(y, p))
    assert metrics.MAE == pytest.approx(mean_absolute_error(y, p))
    assert metrics.r2_pearson == pytest.approx(np.corrcoef(y, p)[0, 1] ** 2)
    assert metrics.tBias == pytest.approx(abs(ttest_1samp(y - p, 0).statistic))
    assert metrics.RPIQ == pytest.approx(iqr(y) / metrics.RMSE)
    # Decomposition of the error into systematic and random parts.
    assert metrics.RMSE**2 == pytest.approx(metrics.Bias**2 + metrics.SEP**2 * 36 / 37)


def test_bias_is_positive_when_the_model_underestimates():
    assert compute_regression_metrics([1, 2, 3], [0, 1, 2]).Bias == 1


def test_change_of_unit_scales_errors_and_preserves_ratios():
    y, p = np.array(Y_TRUE), np.array(Y_PRED)
    original, scaled = compute_regression_metrics(y, p), compute_regression_metrics(y * 1e3, p * 1e3)
    for name in ("RMSE", "MAE", "Bias", "SEP"):
        assert getattr(scaled, name) == pytest.approx(1e3 * getattr(original, name))
    for name in ("R2", "r2_pearson", "tBias", "RPD", "RPIQ"):
        assert getattr(scaled, name) == pytest.approx(getattr(original, name))


def test_input_container_is_irrelevant():
    index = list("abcd")
    as_series = compute_regression_metrics(
        pd.Series(Y_TRUE, index=index), pd.Series(Y_PRED, index=index)
    )
    assert as_series == compute_regression_metrics(np.array(Y_TRUE), np.array(Y_PRED)[:, None])


def test_misaligned_series_are_refused():
    with pytest.raises(ValueError, match="y_true and y_pred"):
        compute_regression_metrics(pd.Series(Y_TRUE), pd.Series(Y_PRED, index=[1, 0, 2, 3]))


def test_degenerate_cases_are_defined():
    perfect = compute_regression_metrics(Y_TRUE, Y_TRUE)
    assert perfect.RMSE == 0 and perfect.R2 == 1 and perfect.RPD == math.inf
    assert math.isnan(perfect.tBias)
    single = compute_regression_metrics([1.0], [2.0])
    assert single.RMSE == 1 and single.Bias == -1
    assert all(math.isnan(value) for value in (single.R2, single.SEP, single.RPD))
    constant = compute_regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert constant.R2 == 0 and math.isnan(constant.r2_pearson)


def test_invalid_predictions_are_refused():
    with pytest.raises(ValueError, match="NaN"):
        compute_regression_metrics([1, 2], [1, np.nan])
    with pytest.raises(ValueError, match="inconsistent"):
        compute_regression_metrics([1, 2, 3], [1, 2])


def test_metrics_are_immutable():
    with pytest.raises(AttributeError):
        compute_regression_metrics(Y_TRUE, Y_PRED).RMSE = 0
