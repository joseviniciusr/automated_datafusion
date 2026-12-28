"""Short names of the models that most tests use, with the settings of the default models of the package."""

from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

from auto_datafusion import Regressor


def pls_model(n_components=2, preprocessing=None, *, scale=False, **options):
    """Return PLS without autoscaling."""
    return Regressor(PLSRegression(n_components, scale=scale, **options), preprocessing)


def svr_model(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale", preprocessing=None, **options):
    """Return a support vector machine."""
    return Regressor(SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma, **options), preprocessing)


def rf_model(n_estimators=100, max_depth=None, preprocessing=None, **options):
    """Return a random forest."""
    return Regressor(RandomForestRegressor(n_estimators, max_depth=max_depth, **options), preprocessing)


def mlr_model(preprocessing=None, **options):
    """Return multiple linear regression."""
    return Regressor(LinearRegression(**options), preprocessing)


for _make in (pls_model, svr_model, rf_model, mlr_model):
    _make.default_space = _make().default_space
