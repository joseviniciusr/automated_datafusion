"""Any regressor with the usual methods goes through all pipelines, without being changed by the package.

The regressors of scikit-learn are compared with its own tools. The rules that depend on what the package
knows about a model (its profile) and on what the user wrote are verified one by one.
"""

import warnings

import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.utils import all_estimators

from auto_datafusion import (
    PROFILES, SNV, AutoScaler, GridSearch, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion, Profile,
    RandomSearch, Regressor, Tuner, explained_variance, fit_report, load_recipe, vip_scores,
)
from auto_datafusion.models.profiles import profile_of
from auto_datafusion.spaces import Integer, probe_values, resolve_space

SEVERAL_TARGETS = {
    "CCA", "MultiOutputRegressor", "MultiTaskElasticNet", "MultiTaskElasticNetCV", "MultiTaskLasso",
    "MultiTaskLassoCV", "PLSCanonical", "RegressorChain",
}
UNSUITABLE = {  # A single variable, samples without neighbors and models that require a list of others.
    "IsotonicRegression", "RadiusNeighborsRegressor", "StackingRegressor", "VotingRegressor",
}
KINDS = [kind for name, kind in all_estimators("regressor") if name not in SEVERAL_TARGETS | UNSUITABLE]
FUSIONS = [LowLevelFusion, MidLevelFusion, HighLevelFusion]
QUIET = {"random_state": 0, "verbose": 0, "cv": 3}


def by_name(kind):
    """Identify a test by the name of the class."""
    return kind.__name__


def quick(kind):
    """Create a model of any class that is fast to fit and always gives the same result."""
    values = {"n_estimators": 5, "random_state": 0}
    if kind().get_params().get("max_iter"):
        values["max_iter"] = 200
    return kind().set_params(**{name: v for name, v in values.items() if name in kind().get_params()})


def two(sources):
    """Return the calibration data of two sources."""
    X, y, *_ = sources
    return {name: X[name] for name in ("a", "b")}, y


# ------------------------------------------------------------------------ agreement with scikit-learn
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("steps", [[], [SNV(), AutoScaler()]], ids=["direct", "steps"])
@pytest.mark.parametrize("kind", KINDS, ids=by_name)
def test_individual_model_equals_the_pipeline_of_scikit_learn(kind, steps, small):
    X, y = small
    folds = KFold(3)
    model = Regressor(quick(kind), steps) if steps else quick(kind)
    result = fit_report(model, X[:30], y[:30], X[30:], y[30:], cv=folds, verbose=0)
    plain = make_pipeline(*steps, quick(kind))
    held_out = cross_val_predict(plain, X[:30], y[:30], cv=folds)
    sets = dict(tuple(result.predictions.groupby("set")))
    np.testing.assert_allclose(sets["cv"]["y_pred"], np.ravel(held_out), rtol=1e-9)
    external = plain.fit(X[:30], y[:30]).predict(X[30:])
    np.testing.assert_allclose(sets["pred"]["y_pred"], np.ravel(external), rtol=1e-9)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", KINDS, ids=by_name)
def test_low_and_high_level_equal_the_calculation_step_by_step(kind, sources):
    """The final model of a low-level fusion and the base models of a high-level one, for any regressor."""
    X, y = two(sources)
    folds = KFold(3)
    options = {**QUIET, "cv": folds, "tuner": None}
    joined = np.hstack([X["a"], X["b"]])
    expected = cross_val_predict(make_pipeline(AutoScaler(), quick(kind)), joined, y, cv=folds)
    low = LowLevelFusion(quick(kind), **options).run(X, y).best.predictions
    np.testing.assert_allclose(low.loc[low["set"] == "cv", "y_pred"], np.ravel(expected), rtol=1e-7)

    columns = np.column_stack(
        [np.ravel(cross_val_predict(quick(kind), X[name].to_numpy(), y, cv=folds)) for name in X]
    )
    high = HighLevelFusion(Ridge(3), quick(kind), **options).run(X, y).best.predictions
    expected = cross_val_predict(make_pipeline(AutoScaler(), Ridge(3)), columns, y, cv=folds)
    np.testing.assert_allclose(high.loc[high["set"] == "cv", "y_pred"], expected, rtol=1e-7)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", KINDS, ids=by_name)
def test_values_of_the_user_are_never_replaced(kind, small):
    model = quick(kind)
    result = fit_report(model, *small, cv=3, random_state=0)
    expected = {
        name: 0 if name.split("__")[-1] == "random_state" and value is None else value
        for name, value in model.get_params().items()
    }
    assert repr(result.metadata["parameters"]) == repr(expected)
    assert repr(result.model.estimator_.get_params()) == repr(expected)


# ------------------------------------------------------------------------- a model without Regressor
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("fusion", FUSIONS)
@pytest.mark.parametrize("kind", PROFILES, ids=by_name)
def test_a_direct_model_equals_the_one_within_a_regressor(fusion, kind, sources):
    X, y = two(sources)
    tuner = Tuner(search=RandomSearch(3))
    model = quick(kind)
    if kind is LinearRegression:
        X = {name: table.iloc[:, :3] for name, table in X.items()}
    results = [fusion(each, tuner=tuner, **QUIET).run(X, y) for each in (model, Regressor(model))]
    direct, wrapped = (result.best.predictions["y_pred"] for result in results)
    np.testing.assert_array_equal(direct, wrapped)
    assert results[0].metadata["arguments"]["model"].startswith(kind.__name__)  # As the user wrote it.


def test_direct_models_are_accepted_everywhere_and_not_modified(sources, small):
    X, y = two(sources)
    for given in (Ridge(3), {"a": Ridge(3), "b": SVR(C=5, epsilon=0.2)}, [Ridge(3), PLSRegression(2, scale=False)]):
        fusion = HighLevelFusion(source_models=given, tuner=None, **QUIET)
        fusion.run(X, y)
        assert fusion.source_models is given and clone(fusion).source_models is not given
    for extractor in (PLSRegression(3, scale=False), Regressor(PLSRegression(3, scale=False), SNV())):
        fusion = MidLevelFusion(Ridge(3), extractor, tuner=None, **QUIET)
        assert fusion.run(X, y).n_scores == {"a": 3, "b": 3} and fusion.extractor is extractor
    direct, wrapped = (
        Tuner(model, space={"alpha": (0.1, 9)}, search=RandomSearch(3), random_state=0, verbose=0).fit(*small)
        for model in (Ridge(), Regressor(Ridge()))
    )
    assert direct.best_params_ == wrapped.best_params_ and isinstance(direct.model, Ridge)


# ------------------------------------------------------------------------------- what a model must have
def twice(values):
    """Function that can be identified by its name."""
    return 2 * values


def halved(values):
    """Inverse of the previous function."""
    return values / 2


class Minimal:
    """Only the four methods that are required, without scikit-learn."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.mean = y.mean()
        inner = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.weights = np.linalg.solve(inner, X.T @ (y - self.mean))
        return self

    def predict(self, X):
        return X @ self.weights + self.mean

    def get_params(self, deep=True):
        return {"alpha": self.alpha}

    def set_params(self, **values):
        vars(self).update(values)
        return self


def incomplete(missing):
    """Create a model without one of the methods."""
    hidden = (missing, "__dict__", "__weakref__")
    return type("Incomplete", (), {n: v for n, v in vars(Minimal).items() if n not in hidden})()


@pytest.mark.parametrize("fusion", FUSIONS)
def test_four_methods_are_enough(fusion, sources):
    X, y = two(sources)
    tuner = Tuner(search=RandomSearch(3), space={"Minimal": {"alpha": (0.1, 10, "log")}})
    result = fusion(Minimal(), tuner=tuner, **QUIET).run(X, y)
    assert 0.1 <= result.best.best_params["alpha"] <= 10


@pytest.mark.parametrize("fusion", FUSIONS)
def test_functions_without_a_name_are_accepted(fusion, sources):
    """They cannot be identified by their content, so that nothing is reused, and the numbers are equal."""
    X, y = two(sources)

    def reports(double, half):
        step = FunctionTransformer(double)
        model = TransformedTargetRegressor(Ridge(alpha=2), func=double, inverse_func=half, check_inverse=False)
        candidates = [Regressor(model, step), model, PLSRegression(3, scale=False)]
        options = {"source_models": candidates} if fusion is HighLevelFusion else {}
        return fusion(model, preprocessing=step, tuner=None, **options, **QUIET).run(X, y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unnamed, named = reports(lambda v: 2 * v, lambda v: v / 2), reports(twice, halved)
    assert_frame_equal(unnamed.predictions, named.predictions)


REFUSED = {
    "class": (SVR, "SVR.*(instance|Create an instance).*SVR\\(\\)"),
    "classifier": (LogisticRegression(), "LogisticRegression is a classifier. Only regression"),
    "tuner": (lambda: Regressor(Tuner(SVR())), r"Tuner\(Regressor\("),
    "twice": (lambda: Regressor(Regressor(SVR())), "one list|a list"),
    "empty": (lambda: Regressor(None), "Regressor"),
    **{f"no-{m}": (incomplete(m), f"Incomplete cannot be used as a model, because it has no {m}")
       for m in ("get_params", "set_params", "fit", "predict")},
}


@pytest.mark.parametrize("case", REFUSED)
def test_objects_that_are_not_models_are_refused_before_any_fit(case, small, sources, fits, readable):
    given, message = REFUSED[case]
    X, y = two(sources)

    def model():
        """Create the object within the call that must refuse it."""
        return given() if callable(given) and given is not SVR else given

    calls = [
        lambda: fit_report(model(), *small),
        lambda: Tuner(model(), verbose=0).fit(*small),
        lambda: HighLevelFusion(source_models=model(), **QUIET).run(X, y),
        *(lambda fusion=fusion: fusion(model(), **QUIET).run(X, y) for fusion in FUSIONS),
    ]
    for call in calls:
        with pytest.raises((TypeError, ValueError, NotImplementedError), match=f"(?s){message}") as caught:
            call()
        readable(caught.value)
    assert not fits


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda values: np.c_[values, values], r"Wrong returned predictions of shape \(\d+, 2\)"),
        (lambda values: values[:-1], r"Wrong returned predictions of shape"),
        (
            lambda values: np.where(np.arange(values.size) == 0, np.nan, values),
            "Wrong predicted missing or infinite values for 1 of",
        ),
    ],
)
def test_unusable_predictions_are_explained(change, expected, small):
    kind = type("Wrong", (Minimal,), {"predict": lambda self, X: change(Minimal.predict(self, X))})
    with pytest.raises(ValueError, match=expected):
        fit_report(kind(), *small, cv=3, random_state=0)


# ------------------------------------------------------------------------- limit of iterations of the SVM
def iterations(model, space, data):
    """Return the limit used by the winner and by the candidates of a search."""
    tuner = Tuner(model, RandomSearch(2), space, random_state=0, verbose=0).fit(*data)
    assert "max_iter" not in tuner.best_params_
    return tuner.best_model_.max_iter


@pytest.mark.filterwarnings("ignore:Solver terminated early")
@pytest.mark.parametrize(
    ("model", "entry", "expected"),
    [
        (SVR(), {}, 100_000),
        (SVR(max_iter=5000), {}, 5000),
        (SVR(), {"max_iter": 300}, 300),
        (SVR(max_iter=5000), {"max_iter": 300}, 300),
        (SVR(), {"max_iter": -1}, -1),
    ],
)
def test_the_limit_of_iterations_never_replaces_the_one_of_the_user(model, entry, expected, small, sources):
    space = {"C": (1, 9), "epsilon": 0.2, **entry}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "max_iter=5000 set in SVR")
        assert iterations(model, space, small) == expected
        X, y = two(sources)
        result = LowLevelFusion(model, tuner=Tuner(None, RandomSearch(2), {"SVR": space}), **QUIET).run(X, y)
    assert result.best.metadata["parameters"]["max_iter"] == expected


def test_there_is_no_limit_of_iterations_without_a_search(small, sources):
    model = SVR(C=5, epsilon=0.2)
    assert fit_report(model, *small).metadata["parameters"]["max_iter"] == -1
    X, y = two(sources)
    for tuner in (None, Tuner(space={"SVR": {}})):
        result = LowLevelFusion(model, tuner=tuner, **QUIET).run(X, y)
        assert result.best.metadata["parameters"]["max_iter"] == -1


# ------------------------------------------------------------------------- models without a default space
def test_a_model_without_a_space_is_refused_by_the_tuner_with_an_example(small, fits, readable):
    with pytest.raises(ValueError, match=r"numeric hyperparameters are alpha=1\..*\{'alpha': \(low, high\)\}") as caught:
        Tuner(Ridge(), verbose=0).fit(*small)
    readable(caught.value)
    assert not fits


@pytest.mark.parametrize("fusion", FUSIONS)
def test_only_the_model_without_a_space_is_not_optimized(fusion, sources, readable):
    X, y = two(sources)
    with pytest.warns(UserWarning, match=r"^Ridge \(model\) is not going to be optimized, because") as caught:
        result = fusion(Ridge(), **QUIET).run(X, y)
    assert len(caught) == 1 and caught[0].filename == __file__
    readable(caught[0].message)
    assert result.best.metadata["parameters"]["alpha"] == 1
    if fusion is not LowLevelFusion:
        assert set(result.sources["a"].best_params) == {"n_components"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # The user chose the values, or confirmed those of the library.
        assert fusion(Ridge(alpha=10), **QUIET).run(X, y).best.metadata["parameters"]["alpha"] == 10
        fusion(Ridge(), tuner=Tuner(space={"Ridge": {}}), **QUIET).run(X, y)
    with warnings.catch_warnings(record=True) as caught:  # The user turned the optimization off.
        warnings.simplefilter("always")
        fusion(Ridge(), tuner=None, **QUIET).run(X, y)
    assert not [item for item in caught if "Ridge" in str(item.message)]


# ------------------------------------------------------------------------------------ names of the space
def test_one_tuner_serves_fusions_with_different_models(sources, readable):
    """A name that is not in one of the fusions only causes a warning."""
    X, y = two(sources)
    space = {"Ridge": {"alpha": (0.1, 9)}, "PLSRegression": {"n_components": (1, 3)}}
    tuner = Tuner(search=RandomSearch(2), space=space)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert MidLevelFusion(Ridge(), tuner=tuner, **QUIET).run(X, y).best.best_params.keys() == {"alpha"}
    for fusion, absent, present in (
        (LowLevelFusion(tuner=tuner, **QUIET), "Ridge", "PLSRegression"),
        (HighLevelFusion(source_models=Ridge(), tuner=tuner, **QUIET), "PLSRegression", "LinearRegression, Ridge"),
    ):
        expected = f"mentions {absent}, which is not used in this fusion. Models of this fusion: {present}"
        with pytest.warns(UserWarning, match=expected) as caught:
            assert fusion.run(X, y).best is not None
        (warning,) = [item for item in caught if "not used in this fusion" in str(item.message)]
        readable(warning.message)


@pytest.mark.parametrize(
    ("written", "meant"),
    [("Rigde", "Ridge"), ("ridge", "Ridge"), ("Rid", "Ridge"), ("Ridges", "Ridge"), ("SVM", "SVR"),
     ("svm", "SVR"), ("SVMRegressor", "SVR"), ("PLSRegressor", "PLSRegression"), ("PLS", "PLSRegression"),
     ("RF", "RandomForestRegressor"), ("RFRegressor", "RandomForestRegressor"), ("MLR", "LinearRegression")],
)  # fmt: skip
@pytest.mark.parametrize("fusion", FUSIONS)
def test_a_mistyped_name_is_refused(fusion, written, meant, sources, fits):
    X, y = two(sources)
    with pytest.raises(ValueError, match=f"mentions '{written}', which is not a model.* Did you mean '{meant}'"):
        fusion(Ridge(), tuner=Tuner(space={written: {"alpha": (0.1, 9)}}), **QUIET).run(X, y)
    assert not fits


@pytest.mark.parametrize("name", ["Lasso", "KNeighborsRegressor", "BayesianRidge", "MyModel"])
def test_the_name_of_another_model_is_not_a_mistake(name, sources):
    X, y = two(sources)
    tuner = Tuner(space={name: {"anything": 1}, "Ridge": {}})
    with pytest.warns(UserWarning, match=f"mentions {name}, which is not used in this fusion"):
        LowLevelFusion(Ridge(), tuner=tuner, **QUIET).run(X, y)


# ------------------------------------------------------------------------------- a model within another
COMPOSED = {
    "target": (TransformedTargetRegressor(Ridge(), transformer=StandardScaler()), "regressor__alpha"),
    "pipeline": (Pipeline([("pca", PCA(2, random_state=0)), ("ridge", Ridge())]), "ridge__alpha"),
    "bagging": (BaggingRegressor(Ridge(), n_estimators=3, random_state=0), "estimator__alpha"),
}


@pytest.mark.parametrize("fusion", FUSIONS)
@pytest.mark.parametrize("case", COMPOSED)
def test_a_model_within_another_is_optimized_without_false_warnings(case, fusion, sources, small):
    model, name = COMPOSED[case]
    owner, (X, y) = type(model).__name__, two(sources)
    tuner = Tuner(search=RandomSearch(3), space={owner: {name: (0.1, 10, "log")}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = fusion(model, tuner=tuner, **QUIET).run(X, y)
        single = Tuner(model, RandomSearch(3), {name: (0.1, 10, "log")}, random_state=0, verbose=0).fit(*small)
    for best in (result.best.best_params, single.best_params_):
        assert list(best) == [name] and 0.1 <= best[name] <= 10
    assert model.get_params()[name] == 1.0  # The object of the user is intact.
    direct = clone(model).set_params(**single.best_params_).fit(*small).predict(small[0])
    np.testing.assert_allclose(single.predict(small[0]), direct)


def test_a_value_of_the_inner_model_replaced_by_the_space_is_explained(small):
    model = TransformedTargetRegressor(Ridge(alpha=7), transformer=StandardScaler())
    tuner = Tuner(model, RandomSearch(2), {"regressor__alpha": (0.1, 9)}, random_state=0, verbose=0)
    with pytest.warns(UserWarning, match="^regressor__alpha=7 set in TransformedTargetRegressor will be ignored"):
        tuner.fit(*small)


# ------------------------------------------------------------------------------------------- profiles
@pytest.mark.parametrize("kind", PROFILES, ids=by_name)
def test_profiles_agree_with_scikit_learn(kind):
    """A new version that renames or refuses something of the table is noticed here."""
    profile, model = profile_of(kind()), Regressor(kind())
    names = set(kind().get_params())
    assert {*profile.space, *profile.fixed, *profile.main, *profile.technical} <= names
    if model.default_space():
        space = resolve_space(model, None, {"y_std": 2.0, "x_gamma": 0.1})
        for name, dimension in space.dimensions.items():
            for value in probe_values(dimension):
                clone(model).set_params(**{**space.fixed, name: value})._check_hyperparameters()


class PrincipalComponents(RegressorMixin, BaseEstimator):
    """Principal component regression, a model of the user."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.line_ = make_pipeline(PCA(self.n_components, random_state=0), LinearRegression()).fit(X, y)
        return self

    def predict(self, X):
        return self.line_.predict(X)


def test_a_profile_is_optional_and_gives_the_rules_of_the_models_of_the_package(small, monkeypatch):
    simplest = GridSearch(one_standard_error=True)
    options = {"random_state": 0, "verbose": 0}
    with pytest.raises(ValueError, match="nothing to be optimized"):
        Tuner(PrincipalComponents(), **options).fit(*small)
    with pytest.raises(ValueError, match="one_standard_error requires"):
        Tuner(PrincipalComponents(), simplest, {"n_components": (1, 5)}, **options).fit(*small)
    with pytest.warns(UserWarning, match="candidates failed"):  # Impossible numbers are discarded.
        without = Tuner(PrincipalComponents(), GridSearch(), {"n_components": (1, 9)}, **options).fit(*small)

    monkeypatch.setitem(PROFILES, PrincipalComponents, Profile(
        space={"n_components": Integer(1, 10)},
        main=("n_components",),
        limits=lambda n_samples, n_features: {"n_components": min(n_samples, n_features)},
        exhaustive=True,
    ))
    with_profile = Tuner(PrincipalComponents(), **options).fit(*small)
    assert with_profile.search_history_["n_components"].tolist() == [1, 2, 3, 4, 5, 6]
    assert with_profile.best_params_ == without.best_params_
    fewest = Tuner(PrincipalComponents(), simplest, **options).fit(*small).best_params_["n_components"]
    assert fewest <= with_profile.best_params_["n_components"]


# ------------------------------------------------------------------------------------ interpretation
def test_interpretation_is_available_only_for_pls(small):
    X, y = small
    model = PLSRegression(2, scale=False).fit(X, y)
    wrapped = Regressor(PLSRegression(2, scale=False), MeanCenter()).fit(X, y)
    np.testing.assert_allclose(vip_scores(model), vip_scores(wrapped))
    np.testing.assert_allclose(vip_scores(model) @ vip_scores(model), X.shape[1])  # Mean of the squares: 1.
    one, other = explained_variance(model, X, y), explained_variance(wrapped, X, y)
    assert set(one) == set(other)
    for name in one:
        np.testing.assert_allclose(one[name], other[name])
    for call in (lambda m: vip_scores(m), lambda m: explained_variance(m, X, y)):
        with pytest.raises(TypeError, match="PLSRegression"):
            call(Ridge().fit(X, y))
    with pytest.raises(ValueError, match="calibration"):
        explained_variance(model, X[:30], y[:30])


def test_the_data_of_the_recipes_are_accepted_by_a_direct_model():
    data = load_recipe("small_sample")
    assert len(LowLevelFusion(Ridge(5), random_state=0, verbose=0).run(data.X, data.y).ranking) == 3
