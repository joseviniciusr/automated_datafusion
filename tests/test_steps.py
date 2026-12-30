"""Before the training, the user is told which preprocessing steps are executed, when and in which order.

The list is compared with the steps that the trained models contain. The notes about steps without effect,
undone or repeated are verified in several data sets, since they depend on what the steps do to the data.
"""

import re
import warnings

import numpy as np
import pytest
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVR

from auto_datafusion import (
    MSC, SNV, AutoScaler, FrobeniusScaler, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion,
    MinMaxScaler, ParetoScaler, PoissonScaler, RandomSearch, Regressor, Tuner, fit_report, load_recipe,
)
from auto_datafusion import _steps
from auto_datafusion._steps import describe_path, find_notes
from auto_datafusion.preprocessing import PreprocessingChain

PLS = PLSRegression(2, scale=False)
SVM = SVR(C=5, epsilon=0.2)
FIXED = {"tuner": None, "random_state": 0, "cv": 3}


def savgol(derivative, window=5):
    """Return a Savitzky-Golay filter."""
    options = {"window_length": window, "polyorder": 2, "deriv": derivative}
    return FunctionTransformer(savgol_filter, kw_args=options)


def jitter(X):
    """Add noise with the global generator of random numbers."""
    return X + 0.1 * np.random.normal(size=X.shape)


def above_zero(X):
    """Add a constant."""
    return X + 1


def reciprocal(X):
    """Refuse data that are not positive."""
    if (X <= 0).any():
        raise ValueError("negative values")
    return 1 / X


def minus_100(X):
    """Subtract a constant."""
    return X - 100


def root_below_150(X):
    """Refuse data in which 100 was subtracted fewer than two times."""
    if (X > -150).any():
        raise ValueError("values that are too large")
    return np.sqrt(-150 - X)


@pytest.fixture
def listed(caplog):
    """Function that executes an action and returns the lines about the steps, and its warnings and result."""

    def execute(action):
        caplog.clear()
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            result = action()
        lines = [record.getMessage() for record in caplog.records]
        lines = [re.sub(r"^\[\w+\] ", "", line) for line in lines]
        starts = [k for k, line in enumerate(lines) if line.startswith("Preprocessing")]
        assert len(starts) <= 1  # Internal tuners do not repeat the list.
        found = []
        for line in lines[starts[0]:] if starts else ():
            if found and not line.startswith("  "):
                break
            found.append(line)
        texts = [str(item.message) for item in recorded if item.category is UserWarning]
        return found, [text for text in texts if "twice" in text or "scaling of" in text], result

    return execute


# ------------------------------------------------------------------------------------------- the list
def test_high_level(sources, listed):
    X, y, *_ = sources
    fusion = HighLevelFusion(
        source_models={"a": Regressor(SVM, [AutoScaler()]), "b": PLS, "c": PLS},
        preprocessing={"a": PoissonScaler(), "b": SNV(), "c": SNV()},
        **FIXED,
    )
    lines, found, _ = listed(lambda: fusion.run(X, y))
    assert lines == [
        "Preprocessing, in order of execution",
        "  1. Each source, before its base model",
        "     a: PoissonScaler() [preprocessing] -> AutoScaler() [source_models] -> SVR",
        "     b, c: SNV() [preprocessing] -> PLSRegression",
        "  2. Fused matrix, before the final model",
        "     AutoScaler() [fused_preprocessing] -> LinearRegression",
        "  Notes",
        "     a: PoissonScaler() has no effect, because of the steps that follow it",
    ]
    assert not found


def test_high_level_with_candidates(sources, listed):
    """One line per candidate, since each one has its own steps."""
    X, y, *_ = sources
    models = [PLS, Regressor(SVM, [savgol(1), AutoScaler(ddof=0)])]
    fusion = HighLevelFusion(source_models=models, preprocessing=SNV(), fused_preprocessing=None, **FIXED)
    assert listed(lambda: fusion.run(X, y))[0][2:] == [
        "     a, b, c: SNV() [preprocessing] -> PLSRegression",
        "     a, b, c: SNV() [preprocessing] -> savgol_filter(window_length=5, polyorder=2, deriv=1) "
        "[source_models] -> AutoScaler(ddof=0) [source_models] -> SVR",
        "  2. Fused matrix, before the final model",
        "     none -> LinearRegression",
    ]


def test_mid_level(sources, listed):
    X, y, *_ = sources
    extractor = Regressor(PLSRegression(1), MeanCenter())
    fusion = MidLevelFusion(Ridge(3), extractor, preprocessing={"b": SNV()}, **FIXED)
    lines, *_ = listed(lambda: fusion.run(X, y))
    scaled = "PLSRegression, which also autoscales the columns (scale=True)"
    assert lines == [
        "Preprocessing, in order of execution",
        "  1. Each source, before its extractor",
        f"     a, c: MeanCenter() [extractor] -> {scaled}",
        f"     b: SNV() [preprocessing] -> MeanCenter() [extractor] -> {scaled}",
        "  2. Fused matrix, before the final model",
        "     AutoScaler() [fused_preprocessing] -> Ridge",
        "  Notes",
        "     a, b, c: MeanCenter() has no effect, because of the autoscaling of PLSRegression (scale=True)",
    ]


def test_low_level(sources, listed):
    X, y, *_ = sources
    steps = {"a": [SNV(), SNV()], "b": AutoScaler()}
    lines, *_ = listed(lambda: LowLevelFusion(PLS, preprocessing=steps, **FIXED).run(X, y))
    assert lines == [
        "Preprocessing, in order of execution",
        "  1. Each source, before the variables are joined",
        "     a: SNV() [preprocessing] -> SNV() [preprocessing]",
        "     b: AutoScaler() [preprocessing]",
        "     c: none",
        "  2. Fused matrix, or each source on its own, before the final model",
        "     AutoScaler() [fused_preprocessing] -> PLSRegression",
        "  Notes",
        "     a: SNV() is executed twice, and only the first time changes the data",
        "     b: AutoScaler() has no effect, because of what is done to the fused matrix",
    ]
    fused = [FrobeniusScaler(), savgol(0)]
    lines, *_ = listed(lambda: LowLevelFusion(PLS, fused_preprocessing=fused, **FIXED).run(X, y))
    assert lines[4:] == [
        "     FrobeniusScaler() (each source separately) [fused_preprocessing] -> "
        "savgol_filter(window_length=5, polyorder=2, deriv=0) (each source separately) [fused_preprocessing] "
        "-> PLSRegression"
    ]


@pytest.mark.parametrize("kind", ["report", "tuner"])
def test_individual_models(kind, small, listed):
    X, y = small

    def run(model, **options):
        """Train with or without a tuner."""
        if kind == "report":
            return listed(lambda: fit_report(model, X, y, cv=3, random_state=0, **options))[:2]
        tuner = Tuner(model, space={"n_components": (1, 3)}, random_state=0, **options)
        return listed(lambda: fit_report(tuner, X, y))[:2]

    assert run(Regressor(PLS, [SNV(), AutoScaler()])) == (["Preprocessing: SNV() -> AutoScaler() -> PLSRegression"], [])
    lines, found = run(Regressor(PLSRegression(2), [ParetoScaler(), AutoScaler()]))
    assert lines[0].endswith("AutoScaler() -> PLSRegression, which also autoscales the columns (scale=True)")
    assert len(found) == 1 and found[0].startswith("The scaling of ParetoScaler has no effect: PLSRegression(scale=T")
    lines, found = run(Regressor(PLS, [AutoScaler(), SNV()]))
    assert lines[1:] == [
        "  Note: AutoScaler() is partly undone by the steps that follow it: the columns no longer have mean 0 "
        "and equal deviations"
    ]
    assert run(Regressor(PLS, [AutoScaler(), SNV()]), verbose=0) == ([], [])
    assert run(PLS)[0] == ([] if kind == "report" else ["Preprocessing: none -> PLSRegression"])


def test_verbose_belongs_to_the_tuner(small, fits):
    with pytest.raises(ValueError, match="cv, random_state and verbose apply only to models that are not tuned"):
        fit_report(Tuner(PLS), *small, verbose=1)
    for value in (3, True, "yes"):
        with pytest.raises(ValueError, match="verbose must be 0"):
            fit_report(PLS, *small, verbose=value)
    assert not fits


# --------------------------------------------------------------------- what is announced is what is done
@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_the_order_announced_is_the_one_executed(fusion, sources, listed):
    X, y, *_ = sources
    own = {
        LowLevelFusion: {},
        MidLevelFusion: {"extractor": Regressor(PLS, [MeanCenter()])},
        HighLevelFusion: {"source_models": Regressor(PLS, [MeanCenter()])},
    }[fusion]
    steps = {"a": [SNV(), savgol(1)], "b": [savgol(0, 3), MSC()], "c": PoissonScaler()}
    fused = [MinMaxScaler(), MeanCenter()]
    call = fusion(preprocessing=steps, fused_preprocessing=fused, **own, **FIXED)
    lines, _, result = listed(lambda: call.run(X, y))

    def announced(line):
        """Return the steps of a line, without their origin and without the model."""
        content = line.strip().split(": ", 1)[-1]
        return [part.split(" [")[0] for part in content.split(" -> ") if part.endswith("]")]

    model = result["a", "b", "c"].model
    for line, name in zip(lines[2:5], X, strict=True):
        assert line.strip().startswith(f"{name}: ")
        assert announced(line) == model.source_preprocessing_[name].descriptions
    assert announced(lines[6]) == model.fused_preprocessing_.descriptions


@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_the_list_does_not_change_the_result(fusion, sources):
    """Not even with a step that uses the global random numbers."""
    X, y, *_ = sources
    steps = [FunctionTransformer(jitter), AutoScaler(), AutoScaler()]
    results = [
        fusion(preprocessing=steps, tuner=Tuner(search=RandomSearch(2)), random_state=0, verbose=v, cv=3).run(X, y)
        for v in (0, 1, 2)
    ]
    for other in results[1:]:
        np.testing.assert_array_equal(
            results[0].best.predictions["y_pred"], other.best.predictions["y_pred"]
        )


# ------------------------------------------------------------------------------------------- the notes
NOTHING, UNDONE, TWICE = "has no effect", "partly undone", "executed twice"
SEQUENCES = [
    ([SNV(), AutoScaler()], []),
    ([SNV(), MeanCenter(), AutoScaler()], [("MeanCenter", NOTHING)]),
    ([SNV(), SNV()], [("SNV", f"{TWICE}, and only the first time")]),
    ([MSC(), MSC()], [("MSC", TWICE)]),
    ([ParetoScaler(), ParetoScaler()], [("ParetoScaler", TWICE)]),
    ([ParetoScaler(), AutoScaler()], [("ParetoScaler", NOTHING)]),
    ([MeanCenter(), AutoScaler()], [("MeanCenter", NOTHING)]),
    ([MinMaxScaler(), AutoScaler()], [("MinMaxScaler", NOTHING)]),
    ([PoissonScaler(), AutoScaler()], [("PoissonScaler", NOTHING)]),
    ([AutoScaler(), ParetoScaler()], [("ParetoScaler", f"{NOTHING}, because of the steps that precede it")]),
    ([AutoScaler(), MinMaxScaler()], [("AutoScaler", NOTHING)]),
    ([AutoScaler(), SNV()], [("AutoScaler", UNDONE)]),
    ([MeanCenter(), SNV()], [("MeanCenter", UNDONE)]),
    ([AutoScaler(), FrobeniusScaler()], []),
    ([PoissonScaler(), FrobeniusScaler()], []),
    ([savgol(0), savgol(1)], []),
    ([savgol(1), savgol(1)], [("savgol_filter", TWICE)]),
    ([SNV(), savgol(1), MeanCenter()], []),
    ([MSC(), SNV()], [("MSC", NOTHING)]),
    ([AutoScaler()], []),
]


@pytest.mark.parametrize("recipe", ["reference_linear", "small_sample", "scatter"])
@pytest.mark.parametrize(("steps", "expected"), SEQUENCES, ids=lambda v: "-".join(type(s).__name__ for s in v))
def test_notes_depend_on_what_the_steps_do(steps, expected, recipe):
    data = load_recipe(recipe)
    for X in data.X.values():
        notes = find_notes(steps, X, data.y)
        assert len(notes) == len(expected), notes
        for note, (name, effect) in zip(notes, expected, strict=True):
            assert note.startswith(name) and effect in note


def test_a_note_about_no_effect_is_true():
    """Removing a step that the note describes gives the same predictions."""
    data = load_recipe("small_sample")
    X, y = data.X["source_2"], data.y
    for steps, useless in (([PoissonScaler(), AutoScaler()], 0), ([SNV(), SNV()], 1), ([MSC(), SNV()], 0)):
        assert find_notes(steps, X, y)
        one = fit_report(Regressor(PLS, steps), X, y, random_state=0, verbose=0)
        kept = [step for k, step in enumerate(steps) if k != useless]
        other = fit_report(Regressor(PLS, kept), X, y, random_state=0, verbose=0)
        np.testing.assert_allclose(one.predictions["y_pred"], other.predictions["y_pred"], rtol=1e-6)


def test_steps_of_a_source_are_judged_by_the_joined_matrix(sources, listed):
    """An SNV of the whole fused matrix makes a previous MSC useless for one source alone, not for several.

    If the SNV is executed in each source, the MSC is useless in all cases.
    """
    X, y, *_ = sources
    spectra = load_recipe("small_sample")
    for own in (MSC(), SNV()):
        options = {"preprocessing": own, "fused_preprocessing": [SNV()], **FIXED}
        together = LowLevelFusion(PLS, fused_per_source=False, **options)
        separate = LowLevelFusion(PLS, **options)
        for data in ((X, y), (spectra.X, spectra.y)):
            assert "  Notes" not in listed(lambda data=data, fusion=together: fusion.run(*data))[0]
        lines = listed(lambda fusion=separate: fusion.run(spectra.X, spectra.y))[0]
        assert lines[lines.index("  Notes") + 1 :] == [
            f"     source_1, source_2: {own} has no effect, because of what is done to the fused matrix"
        ]


def test_a_note_never_prevents_the_training(sources, listed):
    """The second step cannot be calculated without the first, and the third changes the columns."""
    X, y, *_ = sources
    steps = [MinMaxScaler(), FunctionTransformer(above_zero), FunctionTransformer(reciprocal), PCA(2)]
    X = {name: table - table.mean() for name, table in X.items()}
    lines, found, result = listed(lambda: HighLevelFusion(SVM, PLS, preprocessing=steps, **FIXED).run(X, y))
    assert result.best is not None and not found and lines[2].endswith("-> PLSRegression")


def test_a_step_required_by_another_does_not_hide_the_notes(small):
    """Without the second subtraction, the third step fails. The other notes are given all the same."""
    X, y = small
    steps = [FunctionTransformer(minus_100), FunctionTransformer(minus_100), FunctionTransformer(root_below_150)]
    assert find_notes([*steps, SNV(), SNV()], X - X.mean(axis=0), y) == [
        "minus_100() is executed twice",
        "SNV() is executed twice, and only the first time changes the data",
    ]


@pytest.mark.parametrize("pipeline", ["fusion", "report"])
def test_an_unexpected_failure_of_the_notes_is_ignored(pipeline, sources, listed, monkeypatch):
    def failure(*arguments):
        raise MemoryError("not enough memory for the notes")

    monkeypatch.setattr(_steps, "_find_notes", failure)
    X, y, *_ = sources
    steps = [SNV(), SNV()]
    actions = {
        "fusion": lambda: HighLevelFusion(PLS, PLS, preprocessing=steps, **FIXED).run(X, y).best,
        "report": lambda: fit_report(Regressor(PLS, steps), X["a"], y),
    }
    lines, _, result = listed(actions[pipeline])
    assert lines and not any("twice" in line for line in lines) and result is not None


def test_functions_without_a_name_are_compared_by_identity(small):
    double, half = (lambda X: 2 * X), (lambda X: X / 2)
    steps = [FunctionTransformer(double), FunctionTransformer(half), SNV(), FunctionTransformer(double)]
    (note,) = [text for text in find_notes(steps, *small) if "twice" in text]
    assert note.startswith("<lambda>()")
    assert not any("twice" in text for text in find_notes(steps[:3], *small))


def test_warnings_of_the_steps_are_not_issued_by_the_notes(small):
    def noisy(X):
        """Issue a warning whenever it is applied."""
        warnings.warn("noise of the step", UserWarning, stacklevel=1)
        return X * 2

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert find_notes([FunctionTransformer(noisy), AutoScaler()], *small)


# ----------------------------------------------------------------------------------------- the warnings
@pytest.mark.parametrize("verbose", [0, 1])
def test_a_step_of_the_fusion_and_of_the_model_causes_a_warning(verbose, sources, listed, readable):
    X, y, *_ = sources
    steps = {"a": ParetoScaler(), "b": [SNV(), savgol(0)], "c": ParetoScaler()}
    own = Regressor(PLS, [ParetoScaler(), savgol(1)])
    for fusion, argument in ((HighLevelFusion, "source_models"), (MidLevelFusion, "extractor")):
        call = fusion(preprocessing=steps, **{argument: own}, verbose=verbose, **FIXED)
        lines, found, result = listed(lambda call=call: call.run(X, y))
        derivative = "savgol_filter(window_length=5, polyorder=2, deriv=1)"
        assert found == [
            f"ParetoScaler() is executed twice in a, c: once from preprocessing and once from the model given in "
            f"{argument}. Order of execution: ParetoScaler() [preprocessing] -> ParetoScaler() [{argument}] -> "
            f"{derivative} [{argument}] -> PLSRegression. If this is not intended, keep it in only one of them."
        ]
        readable(found[0])
        assert not any("twice" in line for line in lines)  # It is not repeated in the notes.
        assert bool(lines) == bool(verbose)
        # Nothing was removed: the two steps are executed.
        executed = result["a", "c"].model.source_preprocessing_["a"].descriptions
        assert executed == ["ParetoScaler()", "ParetoScaler()", derivative]


def test_repeated_steps_of_one_candidate_mention_its_model(sources, listed):
    X, y, *_ = sources
    models = [PLS, Regressor(SVM, [SNV(), AutoScaler()])]
    call = HighLevelFusion(source_models=models, preprocessing={"b": SNV()}, verbose=0, **FIXED)
    (text,) = listed(lambda: call.run(X, y))[1]
    assert text.startswith("SNV() is executed twice in b: ") and "AutoScaler() [source_models] -> SVR." in text


@pytest.mark.parametrize("space", [None, {"n_components": (1, 2), "scale": True}], ids=["constructor", "space"])
def test_scaling_undone_by_the_model_itself(space, sources, listed, readable):
    """PLS autoscales the columns with ``scale=True``, given in the constructor or in the space."""
    X, y, *_ = sources
    pls = PLSRegression(2) if space is None else PLSRegression(scale=False)
    options = {"tuner": Tuner(space={"PLSRegression": space or {}}), "random_state": 0, "verbose": 0}
    expected = "The scaling of {} has no effect: PLSRegression(scale=True) gives all columns the same variance"
    for call, where in (
        (LowLevelFusion(pls, {"b": ParetoScaler()}, None, **options), "ParetoScaler (b)"),
        (LowLevelFusion(pls, None, FrobeniusScaler(), **options), "FrobeniusScaler (fused matrix)"),
        (LowLevelFusion(pls, None, [AutoScaler(), ParetoScaler()], **options), "ParetoScaler (fused matrix)"),
        (MidLevelFusion(extractor=pls, preprocessing={"c": PoissonScaler()}, **options), "PoissonScaler (c)"),
        (HighLevelFusion(source_models=Regressor(pls, ParetoScaler()), **options), "ParetoScaler (a, b, c)"),
        (HighLevelFusion(pls, PLS, fused_preprocessing=MinMaxScaler(), **options), "MinMaxScaler (fused matrix)"),
    ):
        (text,) = listed(lambda call=call: call.run(X, y))[1]
        assert text.startswith(expected.format(where)) and text.endswith("use PLSRegression(scale=False).")
        readable(text)


def test_scaling_that_the_model_preserves_causes_no_warning(sources, listed):
    X, y, *_ = sources
    for call in (
        LowLevelFusion(PLS, ParetoScaler(), None, **FIXED),
        LowLevelFusion(PLSRegression(2), [ParetoScaler(), SNV()], None, **FIXED),  # Not only columns.
        LowLevelFusion(PLSRegression(2), AutoScaler(), None, **FIXED),  # The same operation.
        MidLevelFusion(extractor=PLS, preprocessing=ParetoScaler(), **FIXED),
    ):
        assert not listed(lambda call=call: call.run(X, y))[1]


# --------------------------------------------------------------------------------------------- the text
def test_description_of_a_path():
    assert describe_path([]) == "none"
    assert describe_path([SNV(), AutoScaler(ddof=0)], origins=["p", "q"]) == "SNV() [p] -> AutoScaler(ddof=0) [q]"
    assert PreprocessingChain([SNV()]).fit(np.eye(4) + 1).descriptions == ["SNV()"]
