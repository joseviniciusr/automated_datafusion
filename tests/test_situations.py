"""The page about tuning states what happens in each situation. Every numbered case is executed.

The code of each row is read from ``docs/tuning.md`` and executed, and the outcome is compared with the
other cells of the row: what is optimized, the values used, the number of candidates and the response.
The tables of warnings and messages are verified in both directions: each explanation occurs in the cases
stated there, and nothing that occurs is missing from them.
"""

import re
import warnings
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import auto_datafusion
from auto_datafusion import Regressor, Tuner, fit_report
from auto_datafusion.fusion.base import BaseFusion

PAGE = Path(__file__).parents[1] / "docs" / "tuning.md"
SECTION = "## What happens in each situation\n"
NOTHING = ("–", "")
SEARCH_COLUMNS = ["candidate", "rmsecv", "maecv", "fold_sd"]
MAIN = {"PLS": PLSRegression, "SVM": SVR, "RF": RandomForestRegressor, "MLR": LinearRegression}
OTHERS = (Ridge, TransformedTargetRegressor, StandardScaler, KFold)


def _tables():
    """Return the rows of the section as dictionaries, with the title of the subsection."""
    text = PAGE.read_text(encoding="utf-8").split(SECTION)[1].split("\n## ")[0]
    rows = []
    for part in text.split("\n### ")[1:]:
        title, header = part.split("\n")[0], None
        for line in part.splitlines():
            if not line.startswith("|"):
                header = None
                continue
            cells = [cell.strip() for cell in line.strip("|").split(" | ")]
            if header is None:
                header = [cell.strip("`").strip() for cell in cells]
            elif not set(line) <= set("|- "):
                rows.append({"title": title, **dict(zip(header, cells, strict=True))})
    return rows


ROWS = _tables()
CASES = {int(row["#"]): row for row in ROWS if "#" in row}
EXPLANATIONS = [row for row in ROWS if "Cases" in row]


def _code(cell):
    """Return the pieces of a cell that are written as code."""
    return re.findall(r"`([^`]+)`", cell)


def _pattern(text):
    """Convert a text of the page, in which ``...`` stands for anything, to a regular expression."""
    return ".*?".join(re.escape(piece.strip()) for piece in text.split("..."))


@pytest.fixture(scope="module", autouse=True)
def quick():
    """Reduce the size of the forests, which does not affect the cases."""
    with pytest.MonkeyPatch.context() as patch:
        original = RandomForestRegressor.fit

        def small(self, X, y):
            requested = self.n_estimators
            try:
                return original(self.set_params(n_estimators=min(requested, 3)), X, y)
            finally:
                self.n_estimators = requested

        patch.setattr(RandomForestRegressor, "fit", small)
        yield


@lru_cache
def _data():
    """Data with the sizes stated in the page."""
    rng = np.random.RandomState(5)
    latent = rng.normal(size=(100, 4))
    X = {
        name: pd.DataFrame(latent @ rng.normal(size=(4, size)) + 0.3 * rng.normal(size=(100, size)))
        for name, size in {"xrf": 20, "nir": 12}.items()
    }
    return X, pd.Series(30 + 5 * latent[:, 0] - 3 * latent[:, 1] + rng.normal(size=100))


def _run(row):
    """Execute the code of a row."""
    X, y = _data()
    names = {**vars(auto_datafusion), **{kind.__name__: kind for kind in (*MAIN.values(), *OTHERS)}}
    if "Fusion" in row:
        fusion = eval(_code(row["Fusion"])[0], names)
        assert isinstance(fusion, BaseFusion)
        if row.get("space", "omitted") != "omitted":
            fusion.set_params(tuner=Tuner(space=eval(_code(row["space"])[0], names)))
        return fusion.set_params(random_state=0).run(X, y)
    model = eval(_code(row["Model"])[0], names)
    columns = re.search(r"(\d+) variables?", row["Model"])
    matrix = X["xrf"].iloc[:, : int(columns[1])] if columns else X["xrf"]
    if row["title"] != "Individual model without a tuner":
        options = {
            name: eval(_code(row[name])[0], names)
            for name in ("search", "space")
            if row.get(name, "omitted") != "omitted"
        }
        return fit_report(Tuner(model, random_state=0, **options), matrix, y)
    return fit_report(model, matrix, y, random_state=0)


@pytest.fixture
def outcome(monkeypatch, caplog):
    """Function that executes a case and gathers what was used and what was shown."""

    def execute(row):
        if "Candidates" not in row:
            monkeypatch.setattr(Regressor, "default_n_iter", 4)
        error = result = None
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            try:
                result = _run(row)
            except (ValueError, TypeError) as caught:
                error = str(caught)
        texts = [str(item.message) for item in recorded if item.category is UserWarning]
        messages = [record.getMessage() for record in caplog.records]
        places = {}
        if error is None and "Fusion" in row:
            # At the mid level, the extractor and the source on its own are the same model.
            places = {name: [result[name]] for name in _data()[0]}
            for name, extractor in (result.extractors or {}).items():
                places[name].append(extractor)
            places |= {"sources": [each for group in places.values() for each in group], "fusion": [result.best]}
        elif error is None:
            places = {"": [result]}
        return SimpleNamespace(error=error, warnings=texts, messages=messages, result=result, places=places)

    return execute


def _by_place(cell):
    """Separate a cell such as ``xrf: `C`; fusion: nothing``."""
    if cell in NOTHING:
        return {}
    found = {}
    for piece in cell.split("; "):
        place, _, content = piece.rpartition(": ")
        found[place] = content
    return found


@pytest.mark.parametrize("number", CASES)
def test_case_of_the_page(number, outcome):
    row = CASES[number]
    observed = outcome(row)
    response = row["Response"]
    kind = re.match(r"\**(\w+|–)", response)[1]

    if kind == "error":
        (excerpt,) = _code(response)
        assert observed.error and re.search(_pattern(excerpt), observed.error), observed.error
        assert all(row.get(name, "–") in NOTHING for name in ("Optimized", "Values used", "Candidates"))
        return
    assert observed.error is None, observed.error

    # Response: the warnings are exactly those stated, in number and content.
    excerpts = _code(response) if kind == "warning" else []
    assert len(observed.warnings) == len(excerpts), observed.warnings
    for excerpt in excerpts:
        found = [text for text in observed.warnings if re.match(_pattern(excerpt), text)]
        assert len(found) == 1, observed.warnings
    if kind == "message":
        (excerpt,) = _code(response)
        assert any(re.search(_pattern(excerpt), text) for text in observed.messages), observed.messages

    # Lists of warnings and messages, in both directions.
    for group, texts in (("Warning", observed.warnings), ("Message", observed.messages)):
        for listed in (each for each in EXPLANATIONS if group in each):
            pattern = _pattern(_code(listed[group])[0])
            stated = str(number) in re.split(r", ", listed["Cases"])
            assert any(re.search(pattern, text) for text in texts) == stated, (listed[group], texts)
            assert kind != "–" or not stated, "A request used as it was written needs no explanation."
    for text in observed.warnings:
        patterns = [_pattern(_code(each["Warning"])[0]) for each in EXPLANATIONS if "Warning" in each]
        assert sum(bool(re.search(pattern, text)) for pattern in patterns) == 1, text

    # What is optimized and the values used.
    for place, content in _by_place(row.get("Optimized", "")).items():
        if searches := re.match(r"(\d+) searches", content):
            assert observed.result.metadata["n_optimizations"]["sources"] == int(searches[1])
            continue
        assert content == "nothing" or _code(content), content
        for each in observed.places[place]:
            history = each.search_history
            searched = [] if history is None else [n for n in history if n not in SEARCH_COLUMNS]
            assert sorted(searched) == sorted(_code(content)), (place, searched)
            if limits := re.search(r"(\d+) to (\d+)", content):
                (name,) = searched
                assert (history[name].min(), history[name].max()) == (int(limits[1]), int(limits[2]))
    for place, content in _by_place(row.get("Values used", "")).items():
        if compared := re.match(r"(\d+) candidates compared", content):
            assert len(observed.result.source_selection) == int(compared[1])
            continue
        assert _code(content), content
        for item in _code(content):
            name, value = item.split("=")
            for each in observed.places[place]:
                assert each.metadata["parameters"][name] == eval(value), (place, name)
    if "Candidates" in row:
        assert len(observed.result.search_history) == int(row["Candidates"])


def test_the_tables_are_complete():
    """Cases are numbered in sequence, and every explanation has at least one case."""
    assert list(CASES) == list(range(1, len(CASES) + 1)) and len(CASES) > 100
    assert len(EXPLANATIONS) > 15
    for row in EXPLANATIONS:
        numbers = [int(number) for number in row["Cases"].split(", ")]
        assert numbers == sorted(set(numbers)) and set(numbers) <= set(CASES)


def test_default_values_of_the_page_equal_the_code():
    """The table of the default spaces and values describes what the classes state."""
    rows = {row["Model"]: row for row in ROWS if "Default space" in row}
    assert set(rows) == set(MAIN)
    for name, row in rows.items():
        model = Regressor(MAIN[name]())
        assert _code(row["Default space"]) == list(model.default_space())
        for item in _code(row["Default of the library"]):
            parameter, value = item.split("=")
            assert getattr(model, parameter) == eval(value)
        if name in ("SVM", "RF"):
            assert f"random, {model.default_n_iter} candidates" == row["Default search"]
