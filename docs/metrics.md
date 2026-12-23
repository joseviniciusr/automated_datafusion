# Metrics

`evaluate`, `fit_report` and `compute_regression_metrics` provide the same figures of merit. In the
expressions, $e_i = y_i - \hat{y}_i$.

| Name | Expression | Interpretation |
|---|---|---|
| `n` | | number of samples |
| `RMSE` | $\sqrt{\sum e_i^2 / n}$ | typical error, in the unit of `y` |
| `MAE` | $\sum \lvert e_i \rvert / n$ | mean absolute error |
| `R2` | $1 - \sum e_i^2 / \sum (y_i - \bar{y})^2$ | coefficient of determination; may be negative |
| `r2_pearson` | squared correlation between $y$ and $\hat{y}$ | ignores bias and slope |
| `Bias` | $\bar{e}$ | systematic error; **positive when the model underestimates** |
| `SEP` | $\sqrt{\sum (e_i - \bar{e})^2 / (n-1)}$ | error without the bias |
| `tBias` | $\lvert Bias \rvert \sqrt{n} / SEP$ | statistic of the t test of the bias |
| `RPD` | $s_y / RMSE$ | standard deviation of `y` relative to the error |
| `RPIQ` | $(Q_3 - Q_1) / RMSE$ | interquartile range of `y` relative to the error |

```python
from auto_datafusion import compute_regression_metrics

metrics = compute_regression_metrics([1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.2, 3.9])
print(metrics.RMSE)
print(metrics.to_dict())
```

## R2 and r2_pearson

They differ when predictions are biased. A model that always predicts 10 units too much may have a
`r2_pearson` of 1 and a negative `R2`. Prefer `R2` to judge predictions.

## Bias and its test

The bias is significant when `tBias` exceeds the critical value of the t distribution with `n - 1` degrees
of freedom:

```python
from scipy import stats

critical = stats.t.ppf(0.975, df=metrics.n - 1)
print(metrics.tBias > critical)
```

## Degrees of freedom

`ddof=1`, the default, uses the sample standard deviation of `y` in the RPD; `ddof=0` uses the population one.
The same value is applied to all sets. `RMSE` always divides by `n`, and `SEP` always by `n - 1`.
