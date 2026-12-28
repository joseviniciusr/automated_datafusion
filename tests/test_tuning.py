"""Tuner: absence of leakage, scaling of the space, treatment of PLS and interface."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_regressor
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneOut,
    PredefinedSplit,
    ShuffleSplit,
    StratifiedKFold,
)
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC, SVR

from auto_datafusion import (
    MSC,
    SNV,
    AutoScaler,
    GeneticSearch,
    GridSearch,
    MeanCenter,
    MLRRegressor,
    PLSRegressor,
    PoissonScaler,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
)
from auto_datafusion.preprocessing import _XTransformer


pytestmark = pytest.mark.filterwarnings("ignore:Solver terminated early")

# The default intervals of all hyperparameters, except for the kernel.
RBF = {**SVMRegressor.default_space(), "kernel": "rbf"}


SEARCHES = [RandomSearch(4), GridSearch(), GeneticSearch(population_size=4, generations=2)]


def tuner(model, **options):
    """Silent tuner with a fixed seed."""
    return Tuner(model, **{"random_state": 0, "verbose": 0, **options})


# --------------------------------------------------------------------------------- leakage
class Spy(_XTransformer):
    """Record the data used to learn the preprocessing."""

    seen = []

    def _learn(self, X):
        Spy.seen.append(X.copy())

    def _apply(self, X):
        return X


def test_preprocessing_is_learned_from_the_training_folds_only(small):
    X, y = small
    Spy.seen = []
    fitted = tuner(PLSRegressor(preprocessing=Spy())).fit(X, y)
    sizes = [data.shape[0] for data in Spy.seen]
    # Only the inspection of the data and the final model use all samples.
    assert sizes.count(40) == 2
    assert sizes.count(32) == len(sizes) - 2 >= 5
    training = {X[train].tobytes() for train, _ in fitted.folds_}
    assert {data.tobytes() for data in Spy.seen if data.shape[0] == 32} == training


@pytest.mark.parametrize("preprocessing", [AutoScaler(), PoissonScaler(), MSC()])
def test_held_out_predictions_match_a_manual_cross_validation(preprocessing, linear):
    X, y = linear.X["source_1"].to_numpy(), linear.y.to_numpy()
    fitted = tuner(PLSRegressor(preprocessing=preprocessing)).fit(X, y)
    for train, test in fitted.folds_:
        scaler = clone(preprocessing).fit(X[train])
        model = PLSRegressor(**fitted.best_params_).fit(scaler.transform(X[train]), y[train])
        expected = model.predict(scaler.transform(X[test]))
        np.testing.assert_allclose(fitted.cv_predictions_[test], expected)


@pytest.mark.parametrize(
    ("model", "search"),
    [
        (PLSRegressor(preprocessing=AutoScaler()), None),
        (SVMRegressor(preprocessing=AutoScaler()), RandomSearch(15)),
    ],
)
def test_random_target_cannot_be_predicted(model, search):
    """Any leakage would create a relationship where there is none."""
    scores = []
    for seed in range(6):
        rng = np.random.RandomState(seed)
        X, y = rng.normal(size=(50, 200)), rng.normal(size=50)
        fitted = tuner(model, search=search).fit(X, y)
        scores.append(1 - np.mean((y - fitted.cv_predictions_) ** 2) / y.var())
    assert np.median(scores) < 0.1


def test_order_of_the_steps_is_kept_in_every_fold(linear):
    X, y = linear.X["source_1"].to_numpy()[:60], linear.y.to_numpy()[:60]
    fitted = tuner(PLSRegressor(preprocessing=[SNV(), MeanCenter(), AutoScaler()])).fit(X, y)
    assert fitted.best_model_.preprocessing_steps_ == ["SNV", "MeanCenter", "AutoScaler"]
    train, test = fitted.folds_[0]
    steps = [SNV(), AutoScaler()]  # Centering twice is redundant.
    A, B = X[train], X[test]
    for step in steps:
        A = step.fit_transform(A)
        B = step.transform(B)
    expected = PLSRegressor(**fitted.best_params_).fit(A, y[train]).predict(B)
    np.testing.assert_allclose(fitted.cv_predictions_[test], expected)


def test_invalid_order_fails_at_once_with_the_original_explanation(small):
    model = SVMRegressor(preprocessing=[MeanCenter(), PoissonScaler()])
    with pytest.raises(ValueError, match=r"^Preprocessing failed at PoissonScaler \(step 2 of 2\)"):
        tuner(model).fit(*small)


# ------------------------------------------------------------------------- scaling of space
def test_unit_of_the_target_does_not_affect_quality(linear):
    X, y = linear.X["source_2"].to_numpy(), linear.y.to_numpy()
    model = SVMRegressor(kernel="rbf", tol=1e-6, preprocessing=AutoScaler())
    reference = tuner(model, search=RandomSearch(15), space={**RBF, "tol": 1e-6}).fit(X, y)
    for unit in (0.001, 1000):
        other_model = clone(model).set_params(tol=1e-6 * unit)
        other = tuner(other_model, search=RandomSearch(15), space=RBF).fit(X, unit * y)
        assert other.best_score_ / unit == pytest.approx(reference.best_score_, rel=1e-3)
        assert other.best_params_["C"] / unit == pytest.approx(reference.best_params_["C"])


def test_scale_of_x_does_not_affect_quality(linear):
    X, y = linear.X["source_2"].to_numpy(), linear.y.to_numpy()
    model = SVMRegressor(preprocessing=MeanCenter())
    settings = {"search": RandomSearch(15), "space": RBF}
    scores = [tuner(model, **settings).fit(factor * X, y).best_score_ for factor in (1, 0.001, 50)]
    np.testing.assert_allclose(scores, scores[0], rtol=1e-3)
    rigid = tuner(model, scale_space_to_data=False, **settings).fit(0.001 * X, y)
    assert rigid.best_score_ > 1.3 * scores[0]


def test_scale_factors_are_stored(small):
    X, y = small
    scaled = tuner(SVMRegressor(preprocessing=AutoScaler()), search=RandomSearch(2)).fit(X, y)
    assert scaled.space_scale_["y_std"] == pytest.approx(y.std(ddof=1))
    assert scaled.space_scale_["x_gamma"] == pytest.approx(1 / (6 * 39 / 40))
    space = {**SVMRegressor.default_space(), "C": 1.0, "epsilon": 0.1}
    partial = tuner(SVMRegressor(), search=RandomSearch(2), space=space)
    assert set(partial.fit(X, y).space_scale_) == {"x_gamma"}
    typed = tuner(SVMRegressor(), search=RandomSearch(2), space={"C": (1, 10), "epsilon": 0.1})
    assert typed.fit(X, y).space_scale_ == {}
    fixed = tuner(SVMRegressor(), search=RandomSearch(2), scale_space_to_data=False)
    assert fixed.fit(X, y).space_scale_ == {}
    assert tuner(PLSRegressor()).fit(X, y).space_scale_ == {}


# ----------------------------------------------------------------- hyperparameters outside the defaults
ANY = {
    "forest": (RFRegressor(n_estimators=4), {
        "criterion": ["squared_error", "absolute_error"], "min_weight_fraction_leaf": (0, 0.2),
        "max_leaf_nodes": [None, 5], "min_impurity_decrease": (0, 0.5), "max_samples": (0.5, 0.9),
        "ccp_alpha": (0, 0.5), "min_samples_split": (0.1, 0.4), "bootstrap": [True],
        "monotonic_cst": [None, [1, -1, 0, 0, 0, 0]], "n_jobs": 2,
    }),
    "svm": (SVMRegressor(), {
        "C": 5, "epsilon": 0.2, "tol": (1e-4, 1e-2, "log"), "shrinking": [True, False], "max_iter": [500, -1],
        "coef0": (0, 1), "degree": (1, 2), "kernel": "poly", "cache_size": 50,
    }),
    "linear": (MLRRegressor(), {
        "positive": [True, False], "fit_intercept": [True, False], "tol": (1e-8, 0.5, "log"),
    }),
}  # fmt: skip


@pytest.mark.parametrize("search", SEARCHES, ids=["random", "grid", "genetic"])
@pytest.mark.parametrize("case", ANY)
def test_any_hyperparameter_is_optimized(case, search, small):
    """The best candidate, built by hand with scikit-learn, has the same error."""
    model, space = ANY[case]
    if isinstance(search, GridSearch):  # Intervals without a default number of points must be listed.
        space = {
            name: list(value[:2]) if isinstance(value, tuple) and not isinstance(value[0], int) else value
            for name, value in space.items()
        }
        space = {k: v for k, v in space.items() if not (isinstance(v, tuple) and k != "degree")}
        space = dict(list(space.items())[-7:])
    fitted = tuner(model, search=search, space=space).fit(*small)
    searched = {n for n, v in space.items() if isinstance(v, (tuple, list)) and len(v) > 1}
    history = fitted.search_history_
    assert set(history) - {"candidate", "rmsecv", "fold_sd"} == searched
    assert set(fitted.best_params_) <= searched
    X, y = small
    original = clone(fitted.best_model_.estimator_)
    held_out = np.empty(40)
    for train, test in fitted.folds_:
        held_out[test] = clone(original).fit(X[train], y[train]).predict(X[test])
    np.testing.assert_allclose(fitted.cv_predictions_, held_out)
    assert fitted.best_score_ == pytest.approx(np.sqrt(np.mean((y - held_out) ** 2)))
    for name, value in {**space, **fitted.best_params_}.items():
        if name not in searched or name in fitted.best_params_:
            expected = value[0] if isinstance(value, list) and len(value) == 1 else value
            assert original.get_params()[name] == expected


def test_threads_of_the_forest_do_not_change_the_result(small):
    X, y = small
    fitted = [
        tuner(RFRegressor(n_estimators=8, n_jobs=inner), search=RandomSearch(3), n_jobs=outer).fit(X, y)
        for inner, outer in ((None, 1), (1, 1), (2, 1), (2, 2), (None, 2))
    ]
    for other in fitted[1:]:
        pd.testing.assert_frame_equal(other.search_history_, fitted[0].search_history_, rtol=1e-12)
        assert other.best_params_ == fitted[0].best_params_
        np.testing.assert_allclose(other.predict(X), fitted[0].predict(X), rtol=1e-12)


def test_incompatible_combinations_are_discarded_with_the_reason_of_scikit_learn(small):
    space = {"bootstrap": [True, False], "max_samples": [0.5, 0.9]}
    with pytest.warns(UserWarning, match="2 of 4 candidates failed.*cannot be set if `bootstrap=False`"):
        fitted = tuner(RFRegressor(n_estimators=4), search=GridSearch(), space=space).fit(*small)
    assert fitted.best_params_["bootstrap"] is True


# ------------------------------------------------------------------------------------- PLS
@pytest.mark.parametrize("search", [RandomSearch(3), GeneticSearch()])
def test_pls_replaces_other_strategies_with_one_warning(search, small):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        fitted = tuner(PLSRegressor(), search=search).fit(*small)
    assert len(recorded) == 1
    message = str(recorded[0].message)
    assert type(search).__name__ in message and "n_components" in message
    assert recorded[0].filename == __file__
    assert ("n_iter was ignored" in message) == isinstance(search, RandomSearch)
    assert "options" not in message
    exhaustive = tuner(PLSRegressor(), search=GridSearch()).fit(*small)
    pd.testing.assert_frame_equal(fitted.search_history_, exhaustive.search_history_)
    assert fitted.best_params_ == exhaustive.best_params_
    assert isinstance(fitted.search_used_, GridSearch)
    assert fitted.search is search
    assert fitted.optimizer_ is None


def test_only_modified_options_are_listed(small):
    search = GeneticSearch(callbacks=[], ga_options={"local_search": True})
    with pytest.warns(UserWarning, match="The options callbacks and ga_options were ignored"):
        tuner(PLSRegressor(), search=search).fit(*small)


@pytest.mark.parametrize("search", [None, GridSearch()])
def test_pls_is_silent_with_the_recommended_strategy(search, small):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tuner(PLSRegressor(), search=search).fit(*small)


def test_number_of_components_is_limited_by_the_data(small):
    X, y = small
    assert tuner(PLSRegressor()).fit(X, y).search_history_["n_components"].max() == 6
    few = tuner(PLSRegressor(), cv=4).fit(np.hstack([X] * 5)[:8] + np.eye(8, 30), y[:8])
    assert few.search_history_["n_components"].max() == 5  # Folds with 6 training samples.
    with pytest.warns(UserWarning, match="limited to 6"):
        tuner(PLSRegressor(), space={"n_components": (1, 20)}).fit(X, y)
    with pytest.raises(ValueError, match="maximum is 6"):
        tuner(PLSRegressor(), space={"n_components": [10, 12]}).fit(X, y)


# ------------------------------------------------------------------------------- interface
def test_defaults(small):
    fitted = tuner(SVMRegressor()).fit(*small)
    assert len(fitted.search_history_) == 60
    assert fitted.criterion == "rmsecv"
    assert len(fitted.folds_) == 5
    assert Tuner(SVMRegressor()).verbose == 1


@pytest.mark.slow
def test_default_search_of_the_forest(small):
    fitted = tuner(RFRegressor(), n_jobs=4).fit(*small)
    assert len(fitted.search_history_) == 30
    assert fitted.best_model_.n_estimators == 100


def test_original_model_is_not_modified(small):
    model = SVMRegressor(preprocessing=AutoScaler())
    before = repr(model)
    tuner(model, search=RandomSearch(2)).fit(*small)
    assert repr(model) == before
    assert not hasattr(model, "estimator_")
    assert not hasattr(model.preprocessing, "scale_")


def test_final_model_uses_all_samples(small):
    X, y = small
    fitted = tuner(SVMRegressor(), search=RandomSearch(4)).fit(X, y)
    direct = SVMRegressor(**fitted.best_params_).fit(X, y)
    np.testing.assert_array_equal(fitted.predict(X), direct.predict(X))
    assert fitted.evaluate(X, y) == direct.evaluate(X, y)


@pytest.mark.parametrize("search", SEARCHES, ids=["random", "grid", "genetic"])
def test_only_the_content_of_the_space_is_optimized(search, small):
    """``C`` is searched, ``epsilon`` is fixed by the space and the rest is that of the model."""
    model = SVMRegressor(kernel="poly", degree=2, epsilon=9)
    fitted = tuner(model, search=search, space={"C": (1, 20), "epsilon": 0.5}).fit(*small)
    assert list(fitted.best_params_) == ["C"]
    history = fitted.search_history_
    assert list(history) == ["candidate", "C", "rmsecv", "fold_sd"]
    assert history["C"].between(1, 20).all() and history["C"].nunique() > 1
    estimator = fitted.best_model_.estimator_
    assert (estimator.kernel, estimator.degree, estimator.epsilon) == ("poly", 2, 0.5)
    assert estimator.C == fitted.best_params_["C"]
    # The criterion is the one of the model written by hand.
    expected = SVR(kernel="poly", degree=2, epsilon=0.5, C=estimator.C, max_iter=100_000)
    held_out = np.empty(40)
    for train, test in fitted.folds_:
        held_out[test] = clone(expected).fit(small[0][train], small[1][train]).predict(small[0][test])
    np.testing.assert_allclose(fitted.cv_predictions_, held_out)


@pytest.mark.parametrize("search", SEARCHES, ids=["random", "grid", "genetic"])
@pytest.mark.parametrize("model", [SVMRegressor(), RFRegressor(n_estimators=3)], ids=["svm", "forest"])
def test_default_space_written_explicitly_gives_the_same_result(model, search, small):
    X, y = small
    one, other = (
        tuner(model, search=search, space=space).fit(X, 1000 * y)
        for space in (None, model.default_space())
    )
    pd.testing.assert_frame_equal(one.search_history_, other.search_history_)
    np.testing.assert_array_equal(one.cv_predictions_, other.cv_predictions_)
    assert one.best_params_ == other.best_params_ and one.space_scale_ == other.space_scale_


def test_best_params_contain_only_what_has_an_effect(small):
    space = {"kernel": ["linear", "rbf"], "C": [5, 10], "gamma": [1e-9, 2e-9], "epsilon": 0.5}
    fitted = tuner(SVMRegressor(), space=space).fit(*small)  # Such values of gamma are useless.
    assert fitted.best_model_.kernel == "linear"
    assert list(fitted.best_params_) == ["kernel", "C"]


def test_values_in_the_unit_of_the_target_that_nobody_chose_generate_one_warning(small):
    with pytest.warns(UserWarning, match="C=1, epsilon=0.1, the default.*unit of y") as recorded:
        tuner(SVMRegressor(), search=RandomSearch(2), space={"gamma": (0.1, 1)}).fit(*small)
    assert len(recorded) == 1 and recorded[0].filename == __file__
    svm, options = SVMRegressor(preprocessing=AutoScaler()), {"search": RandomSearch(2)}
    chosen = clone(svm).set_params(C=5, epsilon=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ConvergenceWarning)
        tuner(svm, **options).fit(*small)
        tuner(svm, space=RBF, **options).fit(*small)
        tuner(chosen, space={"gamma": (0.1, 1)}, **options).fit(*small)
        tuner(RFRegressor(2), space={"max_depth": [1, 2]}, **options).fit(*small)


@pytest.mark.parametrize("space", [{}, {"C": 10}, {"kernel": "linear", "gamma": (1, 2)}], ids=str)
def test_nothing_to_be_optimized(space, small, fits, readable):
    with pytest.raises(ValueError, match="nothing to be optimized.*without a tuner") as caught:
        tuner(SVMRegressor(), space=space).fit(*small)
    assert not fits
    readable(caught.value)


def test_small_space_is_evaluated_once(small, caplog):
    space = {"C": [1, 5, 10], "epsilon": [0.1, 1]}
    with pytest.warns(UserWarning, match=r"RandomSearch\(n_iter=50\).*only 6 candidates") as recorded:
        fitted = tuner(SVMRegressor(), search=RandomSearch(50), space=space, verbose=1).fit(*small)
    assert len(recorded) == 1
    assert len(fitted.search_history_) == 6 == len(fitted.search_history_.drop_duplicates(["C", "epsilon"]))
    assert "6 candidates x 5 folds = 30 fits" in caplog.text
    assert "all 6 combinations of the space, fewer than n_iter=50" in caplog.text


def test_seed_is_drawn_once_and_recorded(small):
    X, y = small
    model = RFRegressor(n_estimators=5)
    settings = {"search": RandomSearch(2), "verbose": 0}
    first = Tuner(model, **settings).fit(X, y)
    again = Tuner(model, random_state=first.random_state_, **settings).fit(X, y)
    np.testing.assert_array_equal(first.predict(X), again.predict(X))
    assert first.best_score_ == again.best_score_
    assert first.best_score_ == pytest.approx(first.search_history_["rmsecv"].min())
    kept = Tuner(RFRegressor(n_estimators=5, random_state=9), random_state=1, **settings)
    assert kept.fit(X, y).best_model_.random_state == 9


@pytest.mark.parametrize(("model", "search"), [(PLSRegressor(), None), (SVMRegressor(), RandomSearch(2))])
def test_each_execution_without_a_seed_draws_another_one(model, search, small):
    """Equal seeds would suggest that the result does not depend on the folds."""

    def executions():
        np.random.seed(4)  # As in scikit-learn, the global seed makes the program reproducible.
        return [Tuner(model, search=search, verbose=0).fit(*small) for _ in range(4)]

    fitted = executions()
    assert len({each.random_state_ for each in fitted}) == 4
    assert len({each.folds_[0][1].tobytes() for each in fitted}) == 4
    assert len({each.best_score_ for each in fitted}) == 4
    assert [each.best_score_ for each in executions()] == [each.best_score_ for each in fitted]


@pytest.mark.parametrize(
    "cv", [3, KFold(4), LeaveOneOut(), PredefinedSplit(np.arange(40) % 3)], ids=str
)
def test_accepted_folds(cv, small):
    fitted = tuner(PLSRegressor(), cv=cv).fit(*small)
    assert np.isfinite(fitted.cv_predictions_).all()


NUMBERS = np.arange(40) % 3
REFUSED_FOLDS = {
    "one": (1, "cv must be between 2 and the number of samples, got cv=1"),
    "too-many": (41, "cv=41 with n_samples = 40"),
    "true": (True, "cv must be an integer or a scikit-learn splitter, got True"),
    "text": ("five", "splitter, got 'five'"),
    "real": (5.0, "splitter, got 5.0"),
    "class": (KFold, r"cv received the class KFold; create an instance.*KFold\(5\)"),
    "numbers": (NUMBERS, r"got an object of the type ndarray\. To define.*PredefinedSplit\(numbers\)"),
    "pairs": (list(KFold(4).split(NUMBERS)), r"of the type list\. .*PredefinedSplit\(numbers\)"),
    "groups": (GroupKFold(4), r"GroupKFold cannot be used.*'groups'.*replicates.*PredefinedSplit"),
    "classes": (StratifiedKFold(4), "StratifiedKFold cannot be used here.*'continuous'.*To define"),
    "repeated": (ShuffleSplit(3), "ShuffleSplit does not hold out each sample exactly once.*Use"),
    "single": (PredefinedSplit(0 * NUMBERS), "at least 2 folds, got PredefinedSplit with 1"),
    "none": (PredefinedSplit(0 * NUMBERS - 1), "at least 2 folds, got PredefinedSplit with 0"),
}


@pytest.mark.parametrize("case", REFUSED_FOLDS)
def test_refused_folds(case, small, fits):
    cv, expected = REFUSED_FOLDS[case]
    with pytest.raises((ValueError, TypeError), match=expected) as caught:
        tuner(PLSRegressor(), cv=cv).fit(*small)
    assert not fits and "array(" not in str(caught.value)


def test_external_transformers_are_accepted(linear):
    from scipy.signal import savgol_filter

    smoothing = FunctionTransformer(
        savgol_filter, kw_args={"window_length": 7, "polyorder": 2, "deriv": 1}
    )
    fitted = tuner(PLSRegressor(preprocessing=[smoothing, AutoScaler()]))
    fitted.fit(linear.X["source_1"], linear.y)
    assert np.isfinite(fitted.predict(linear.X["source_1"])).all()


def test_data_frames(linear):
    X, y = linear.X["source_2"], linear.y
    fitted = tuner(PLSRegressor()).fit(X, y)
    assert list(fitted.feature_names_in_) == list(X.columns)
    with pytest.raises(ValueError, match="(?i)feature names"):
        fitted.predict(X[X.columns[::-1]])
    with pytest.raises(ValueError, match="index"):
        tuner(PLSRegressor()).fit(X, y.iloc[::-1])


def test_scikit_learn_sees_the_type_of_the_model():
    assert is_regressor(Tuner(SVMRegressor()))
    assert hasattr(Tuner(PLSRegressor()), "transform")
    assert not hasattr(Tuner(SVMRegressor()), "transform")


def test_mistakes_are_explained(small):
    with pytest.raises(NotFittedError):
        tuner(PLSRegressor()).predict(small[0])
    with pytest.raises(TypeError, match="instance"):
        tuner(PLSRegressor).fit(*small)
    with pytest.raises(NotImplementedError, match="regression"):
        tuner(SVC()).fit(*small)
    with pytest.raises(TypeError, match="no search space"):
        tuner(SVR()).fit(*small)
    with pytest.raises(TypeError, match="search must be"):
        tuner(SVMRegressor(), search="random").fit(*small)
    with pytest.raises(TypeError, match="search must be"):
        tuner(SVMRegressor(), search=RandomSearch).fit(*small)
    with pytest.raises(ValueError, match="rmsecv, maecv"):
        tuner(SVMRegressor(), criterion="r2").fit(*small)
    with pytest.raises(ValueError, match="random_state"):
        tuner(SVMRegressor(), random_state="seed").fit(*small)
