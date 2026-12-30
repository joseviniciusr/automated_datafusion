"""Documentation: completeness of docstrings and execution of all examples."""

import ast
import doctest
import importlib
import importlib.util
import inspect
import json
import os
import pkgutil
import re
import tomllib
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import RandomForestRegressor

import auto_datafusion
from auto_datafusion.models.profiles import PROFILES

ROOT = Path(__file__).parents[1]
PACKAGE = auto_datafusion.__name__
MODULES = [PACKAGE] + [
    info.name for info in pkgutil.walk_packages(auto_datafusion.__path__, PACKAGE + ".")
]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
NOTEBOOKS = sorted((ROOT / "examples").glob("*.ipynb"))
REPOSITORY = "https://github.com/joseviniciusr/automated_datafusion"
FILES_OF_THE_REPOSITORY = (  # Addresses of a formatted page and of the content of a file.
    f"{REPOSITORY}/blob/main/",
    "https://raw.githubusercontent.com/joseviniciusr/automated_datafusion/main/",
)


def _public_objects():
    """Yield every public class, function and method defined in the package."""
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        for name, item in vars(module).items():
            if name.startswith("_") or getattr(item, "__module__", None) != module_name:
                continue
            if inspect.isfunction(item):
                yield f"{module_name}.{name}", item
            elif inspect.isclass(item):
                yield f"{module_name}.{name}", item
                for method_name, method in vars(item).items():
                    if isinstance(method, (classmethod, staticmethod)):
                        method = method.__func__
                    if method_name.startswith("_") or not inspect.isfunction(method):
                        continue
                    yield f"{module_name}.{name}.{method_name}", method


OBJECTS = dict(_public_objects())


def _is_internal(name):
    """Tell whether a module or object belongs to a module whose name starts with an underscore."""
    return any(part.startswith("_") for part in name.split("."))


def _section(docstring, title):
    """Return the content of a section in the NumPy format, or None."""
    pattern = rf"^{title}\n-{{{len(title)}}}\n(.*?)(?=^\S[^\n]*\n-{{3,}}\n|\Z)"
    found = re.search(pattern, docstring, flags=re.DOTALL | re.MULTILINE)
    return found and found.group(1)


def _documented_names(section):
    """Return the parameter names of a section."""
    names = re.findall(r"^(\*{0,2}\w+(?:, \w+)*)(?: :.*)?$", section or "", flags=re.MULTILINE)
    return [name.strip("*") for group in names for name in group.split(", ")]


@pytest.mark.parametrize("name", MODULES)
def test_modules_explain_themselves(name):
    docstring = inspect.getdoc(importlib.import_module(name)) or ""
    assert "Purpose\n-------" in docstring
    if name.rsplit(".", 1)[-1].startswith("_"):
        return  # Internal modules.
    if name not in (PACKAGE, PACKAGE + ".models"):
        assert "Position in the architecture\n" in docstring
        assert "Examples\n--------" in docstring


@pytest.mark.parametrize("name", OBJECTS)
def test_docstrings_match_the_signatures(name):
    item = OBJECTS[name]
    docstring = inspect.getdoc(item) or ""
    assert docstring, "missing docstring"
    if _is_internal(name):
        return
    if inspect.isclass(item):
        signature = [] if item.__init__ is object.__init__ else inspect.signature(item).parameters
    else:
        signature = inspect.signature(item).parameters
    if name.endswith((".SearchStrategy", ".BaseFusion", ".SavedResult")):
        signature = []  # Abstract classes without a constructor of their own.
    expected = [parameter for parameter in signature if parameter not in ("self", "cls")]
    assert _documented_names(_section(docstring, "Parameters")) == expected
    if inspect.isfunction(item):
        assert _section(docstring, "Returns") or _section(docstring, "Yields") or (
            "preserved_random_state" in name
        )
    is_method = name.count(".") - PACKAGE.count(".") > (
        3 if ".models." in name or ".fusion." in name else 2
    )
    if not is_method and "preserved_random_state" not in name:
        assert _section(docstring, "Examples"), "missing example"


def _evaluated(text):
    """Return the value of a literal, such as 1e-3 or "all", or the text of any other expression."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


@pytest.mark.parametrize("name", OBJECTS)
def test_defaults_of_the_docstrings_equal_the_signatures(name):
    documented = re.findall(
        r"^(\w+) : .*\bdefault=(.+)$", _section(inspect.getdoc(OBJECTS[name]) or "", "Parameters") or "",
        flags=re.MULTILINE,
    )
    signature = inspect.signature(OBJECTS[name]).parameters if documented else {}
    for parameter, text in documented:
        assert _evaluated(text) == _evaluated(repr(signature[parameter].default)), parameter


def test_every_function_has_a_docstring():
    """Private functions included."""
    missing = []
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            is_code = isinstance(node, (ast.FunctionDef, ast.ClassDef))
            special = is_code and node.name.startswith("__") or getattr(node, "name", "") == "handler"
            if is_code and not special and not ast.get_docstring(node):
                missing.append(f"{path.name}:{node.lineno} {node.name}")
    assert not missing


def test_public_names_exist():
    for name in auto_datafusion.__all__:
        assert hasattr(auto_datafusion, name)


@pytest.mark.parametrize("name", MODULES)
def test_examples_of_the_docstrings(name):
    module = importlib.import_module(name)
    failures, _ = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert failures == 0


def _code_blocks(page):
    """Return the Python blocks of a page, which form a single program."""
    text = page.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)


@pytest.mark.filterwarnings("ignore:Solver terminated early")
@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_examples_of_the_pages(page, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "example"}
    with warnings.catch_warnings():
        if page.stem in ("README", "getting_started"):  # The first examples that a user executes.
            warnings.simplefilter("error", UserWarning)
        for block in _code_blocks(page):
            exec(compile(block, str(page), "exec"), namespace)


def _cells(notebook, kind):
    """Return the cells of a notebook that contain code or text."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return [cell for cell in cells if cell["cell_type"] == kind]


def _text(page):
    """Return the text of a page or of a notebook, without the code and the results of the latter."""
    if page.suffix != ".ipynb":
        return page.read_text(encoding="utf-8")
    return "\n\n".join("".join(cell["source"]) for cell in _cells(page, "markdown"))


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebooks(notebook, tmp_path, monkeypatch, capsys):
    """The code works without warnings, and the stored results come from one complete execution."""
    monkeypatch.chdir(tmp_path)
    plt.switch_backend("Agg")  # Figures are drawn, but no window is opened.
    cells = _cells(notebook, "code")
    assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1))
    stored = [output for cell in cells for output in cell["outputs"]]
    assert not [item for item in stored if item["output_type"] == "error" or item.get("name") == "stderr"]
    namespace = {"__name__": "example"}
    option = "display.max_colwidth"  # The notebooks change it, which must not affect the other tests.
    with warnings.catch_warnings(), pd.option_context(option, pd.get_option(option)):
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", FutureWarning)
        for cell in cells:
            exec(compile("".join(cell["source"]), f"{notebook} {cell['id']}", "exec"), namespace)
    plt.close("all")


def _links(page):
    """Return the targets of the links and images of a page, in Markdown and in HTML."""
    text = _text(page)
    return re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'\b(?:src|href)="([^"]+)"', text)


def _local(page, target):
    """Return the file and the section to which a link refers, or None for another site."""
    address, _, section = target.partition("#")
    for prefix in FILES_OF_THE_REPOSITORY:
        if address.startswith(prefix):
            return ROOT / address.removeprefix(prefix), section
    if address.startswith(("http://", "https://", "mailto:")):
        return None
    return page.parent / address if address else page, section


def _exists(path):
    """Tell whether a file exists with the same capital letters, which GitHub requires and Windows does not."""
    written = Path(os.path.normpath(path)).relative_to(ROOT)
    return path.exists() and path.resolve().relative_to(ROOT.resolve()).as_posix() == written.as_posix()


@pytest.mark.parametrize("page", PAGES + NOTEBOOKS, ids=lambda p: p.stem)
def test_links_between_pages(page):
    for target in _links(page):
        if found := _local(page, target):
            assert _exists(found[0]), target


def _headings(page):
    """Return the anchors that GitHub creates for the headings of a page."""
    text = re.sub(r"^```.*?^```", "", _text(page), flags=re.DOTALL | re.MULTILINE)
    titles = re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


@pytest.mark.parametrize("page", PAGES + NOTEBOOKS, ids=lambda p: p.stem)
def test_links_to_sections(page):
    for target in _links(page):
        file, section = _local(page, target) or (None, "")
        if section:
            assert section in _headings(file), target


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_equations_are_shown_correctly_by_github(page):
    r"""Outside a math block, GitHub removes the backslash before punctuation: 0.2\, z becomes 0.2, z."""
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL)
    equations = re.findall(r"\$\$.+?\$\$|\$[^$\n]+\$", text, flags=re.DOTALL)
    assert [e for e in equations if re.search(r"\\[!-/:-@\[-`{-~]", e)] == []


def test_links_of_the_readme_are_absolute():
    """PyPI shows the text of the README without the other files, so that relative links would not work."""
    assert [target for target in _links(PAGES[0]) if not target.startswith("https://")] == []


def test_links_to_the_repository_use_the_main_branch():
    """An address with a mistake would be taken for another site and would not be verified."""
    addresses = [target for target in _links(PAGES[0]) if "github" in target.lower()]
    assert addresses
    assert [target for target in addresses if target.startswith("https://") and not _local(PAGES[0], target)] == []


def test_addresses_of_the_project_file():
    """PyPI shows these addresses beside the README."""
    urls = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["urls"]
    assert urls.pop("Repository") == REPOSITORY
    assert set(urls) == {"Documentation", "Changelog"}
    for address in urls.values():
        assert address.startswith(FILES_OF_THE_REPOSITORY[0]) and _exists(_local(PAGES[0], address)[0]), address


# ----------------------------------------------------------------- version, citation and license
def _project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_current_version_is_in_the_citations_and_in_the_changelog():
    version = _project()["version"]
    citation, readme, changelog = (
        (ROOT / name).read_text(encoding="utf-8") for name in ("CITATION.cff", "README.md", "CHANGELOG.md")
    )
    solution = "execute: python tools/update_version.py"
    assert re.findall(r'^version: "(.*)"$', citation, flags=re.MULTILINE) == [version], solution
    assert re.findall(r"Python package, version (.*?)\}", readme) == [version], solution
    assert re.findall(r"^## (\S+)", changelog, flags=re.MULTILINE)[0] == version, "write its section in CHANGELOG.md"


def _copy_with_version(folder, version):
    """Copy the files that contain the version and change it only in the project file."""
    for name in ("pyproject.toml", "CITATION.cff", "README.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        if name == "pyproject.toml":
            text = text.replace(f'\nversion = "{_project()["version"]}"\n', f'\nversion = "{version}"\n')
        (folder / name).write_text(text, encoding="utf-8", newline="\n")


def test_a_new_version_changes_only_the_citations(tmp_path):
    _copy_with_version(tmp_path, "12.34.5rc1")
    tool = _tool("update_version")
    assert tool.update(tmp_path, year=2099) == ["CITATION.cff", "README.md"]
    changed = {}
    for name in ("CITATION.cff", "README.md"):
        before = (ROOT / name).read_text(encoding="utf-8").splitlines()
        after = (tmp_path / name).read_text(encoding="utf-8").splitlines()
        changed[name] = [new.strip() for old, new in zip(before, after, strict=True) if old != new]
    assert changed == {
        "CITATION.cff": ['version: "12.34.5rc1"'],
        "README.md": ["year         = {2099},", "note         = {Python package, version 12.34.5rc1}"],
    }
    assert tool.update(tmp_path, year=2100) == []  # The year is that of the version, and not of the last execution.


def test_nothing_is_written_if_a_citation_has_another_format(tmp_path):
    _copy_with_version(tmp_path, "12.34.5")
    readme = (tmp_path / "README.md").read_bytes()
    (tmp_path / "CITATION.cff").write_text("cff-version: 1.2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CITATION.cff: expected exactly one line"):
        _tool("update_version").update(tmp_path)
    assert (tmp_path / "README.md").read_bytes() == readme


def test_author_and_license_are_the_same_in_all_files():
    project = _project()
    (author,) = project["authors"]
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    family, given = (re.search(rf'{part}-names: "(.+)"', citation)[1] for part in ("family", "given"))
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert author["name"] == f"{given} {family}"
    assert text.startswith("MIT License\n")
    assert re.search(r"^Copyright \(c\) \d{4} (.+)$", text, flags=re.MULTILINE)[1] == author["name"]
    assert project["license"] == re.search(r"^license: (.+)$", citation, flags=re.MULTILINE)[1] == "MIT"


# ------------------------------------------------------------------------------ lists of pages
def test_all_pages_are_listed_in_the_index():
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    for page in PAGES[1:]:
        if page.stem != "index":
            assert f"({page.name})" in index
    assert len(NOTEBOOKS) == 4
    for notebook in NOTEBOOKS:
        assert f"(../examples/{notebook.name})" in index


def test_all_notebooks_are_listed_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for notebook in NOTEBOOKS:
        assert f"/examples/{notebook.name})" in readme


# ------------------------------------------------------------------------ tables of the pages
FUSIONS = [
    auto_datafusion.LowLevelFusion,
    auto_datafusion.MidLevelFusion,
    auto_datafusion.HighLevelFusion,
]
ARGUMENTS = list(dict.fromkeys(name for f in FUSIONS for name in inspect.signature(f).parameters))


def _defaults():
    """Return the table of defaults of the page about fusion: column, then argument."""
    text = (ROOT / "docs" / "fusion.md").read_text(encoding="utf-8")
    section = text.split("### Defaults\n")[1].split("\n### ")[0]
    header, _, *rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    return {
        title.strip("`"): {row[0].strip("`"): row[column] for row in rows}
        for column, title in enumerate(header)
    }


@pytest.mark.parametrize("fusion", FUSIONS)
def test_table_of_defaults_equals_the_code(fusion):
    documented = {name: cell.strip("`") for name, cell in _defaults()[fusion.__name__].items() if cell}
    signature = inspect.signature(fusion).parameters
    assert documented == {name: repr(parameter.default) for name, parameter in signature.items()}


@pytest.mark.parametrize("value", [None, False])
@pytest.mark.parametrize("argument", ARGUMENTS)
def test_effect_of_none_and_false_is_the_documented_one(argument, value):
    effect = _defaults()[f"If `{value}"][argument]
    fusion = next(f for f in FUSIONS if argument in inspect.signature(f).parameters)
    data = auto_datafusion.load_recipe("small_sample")
    arguments = {"random_state": 0, "verbose": 0, argument: value}
    if effect == "error":
        with pytest.raises((ValueError, TypeError), match=argument):
            fusion(**arguments).run(data.X, data.y)
    else:
        assert fusion(**arguments).run(data.X, data.y).best_combination == tuple(data.X)


MODEL_NAMES = ["PLSRegression", "SVR", "RandomForestRegressor", "LinearRegression"]


def _use(model, name):
    """Return the use of a parameter in the words of the page about models."""
    if name not in model.parameter_kinds:
        return "–"
    if name in model.technical_parameters:
        return "technical"
    if name in model.default_space():
        return "default"
    return "single value" if model.exhaustive_search_only else "space"


@pytest.mark.parametrize("owner", MODEL_NAMES)
def test_table_of_parameters_equals_the_code(owner):
    """Names, default values, types and use of all parameters."""
    section = (ROOT / "docs" / "models.md").read_text(encoding="utf-8").split(f"### {owner}\n")[1]
    rows = [
        [cell.strip() for cell in line.strip("|").split(" | ")]
        for line in section.split("\n### ")[0].splitlines()
        if line.startswith("| `")
    ]
    kind = next(kind for kind in PROFILES if kind.__name__ == owner)
    model = auto_datafusion.Regressor(kind())
    signature = inspect.signature(kind).parameters
    types = {"categorical": "options"}
    expected = [
        [
            f"`{name}`",
            f"`{parameter.default!r}`",
            types.get(kind := model.parameter_kinds.get(name, "–"), kind),
            _use(model, name),
        ]
        for name, parameter in signature.items()
        if name != "preprocessing"
    ]
    assert sorted(row[:4] for row in rows) == sorted(expected)
    assert all(row[4] for row in rows)


def test_versions_of_scikit_learn_stated_in_the_pages():
    """The range of the project file is the one of the pages and contains the version in use."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (required,) = [item for item in project["dependencies"] if item.startswith("scikit-learn")]
    for page in ("docs/models.md", "README.md"):
        assert re.findall(r"scikit-learn[>=<][^`]*", (ROOT / page).read_text(encoding="utf-8")) == [required]
    low, high = (
        tuple(map(int, limit.split("."))) for limit in re.fullmatch(r"scikit-learn>=(.+),<(.+)", required).groups()
    )
    frozen = re.search(r"^scikit-learn==(.+)$", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.MULTILINE)
    for version in (frozen[1], sklearn.__version__):
        assert low <= tuple(map(int, version.split(".")[:2])) < high


def test_number_of_variables_per_split_of_the_page():
    """The table of ``max_features`` in the page about models is that of the trees of scikit-learn."""
    text = (ROOT / "docs" / "models.md").read_text(encoding="utf-8")
    header, _, *rows = [
        [cell.strip(" `") for cell in line.strip("|").split("|")]
        for line in text.split("With few variables, different fractions")[1].split("\n\n")[1].splitlines()
    ]
    assert len(rows) == 4
    for variables, *numbers in rows:
        X = np.random.RandomState(0).normal(size=(20, int(variables)))
        for fraction, number in zip(header[1:], numbers, strict=True):
            forest = RandomForestRegressor(1, max_features=float(fraction))
            model = auto_datafusion.Regressor(forest).fit(X, X[:, 0])
            assert model.estimator_.estimators_[0].max_features_ == int(number)


def _tool(name="build_fusion_tables"):
    """Import one of the scripts that generate the content of the pages: by default, the numerical tables."""
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _numerical_tables():
    """Return the content of every generated table found in the pages."""
    pattern = r"<!-- table: (\w+) -->\n(.*?)<!-- end of table -->"
    return [
        (name, content.strip())
        for page in PAGES
        for name, content in re.findall(pattern, page.read_text(encoding="utf-8"), flags=re.DOTALL)
    ]


def test_numerical_tables_come_from_the_tool():
    tables = _numerical_tables()
    assert sorted(name for name, _ in tables) == sorted(_tool().TABLES)
    assert [name for name, content in tables if not content] == []


QUICK_TABLES = [
    "messages",
    "summary",
    "mistakes",
    "steps",
    "repeated_steps",
    "fold_values",
    "filter_window",
    "filter_ends",
    "oof_table",
    "oof_weights",
    "oof_new_sample",
    "replicates",
    "synthetic_samples",
    "synthetic_target",
    "synthetic_overlap",
    "synthetic_roles",
    "synthetic_nonlinear",
]


@pytest.mark.parametrize("name", QUICK_TABLES)
def test_numerical_tables_are_up_to_date(name):
    """Only the tables that are quick to calculate and whose numbers are discussed in the text."""

    def without_times(text):
        return re.sub(r"\d+\.\d+s\b", "", text)

    page = dict(_numerical_tables())[name]
    assert without_times(page) == without_times(_tool().TABLES[name]())


# --------------------------------------------------------------------- page about synthetic data
def test_every_figure_is_generated_and_used():
    files = {path.name for path in (ROOT / "docs" / "images").iterdir()}
    assert files == {f"synthetic_{name}.png" for name in _tool("build_synthetic_figures").FIGURES}
    cited = {Path(target).name for page in PAGES for target in _links(page) if target.startswith("images/")}
    assert files == cited


@pytest.mark.parametrize("recipe", auto_datafusion.list_recipes())
def test_steps_drawn_in_the_figures_lead_to_the_data_of_the_package(recipe):
    data = auto_datafusion.load_recipe(recipe)
    for name, block in data.X.items():
        steps = _tool("build_synthetic_figures").stages(data, name)  # Verifies the measured signal.
        np.testing.assert_allclose(steps["centers"], data.truth.peaks[name]["center"])
        summed = steps["heights"] @ steps["shapes"]
        intensity = data.recipe["sources"][list(data.X).index(name)]["intensity"] or 1
        np.testing.assert_allclose(steps["pure"], intensity * summed + steps["baseline"])
        assert steps["measured"].shape == block.shape


def test_figures_are_not_drawn_if_the_generator_changed():
    data = auto_datafusion.load_recipe("small_sample")
    data.X["source_1"].iloc[0, 0] += 1e-3
    with pytest.raises(RuntimeError, match="source_1"):
        _tool("build_synthetic_figures").stages(data, "source_1")


def _effects():
    """Return the table with the effect of each argument on the synthetic data: argument, then column."""
    text = (ROOT / "docs" / "synthetic_data.md").read_text(encoding="utf-8")
    section = text.split("### What changes and what remains\n")[1].split("\n> ")[0]
    header, _, *rows = [
        [cell.strip(" `") for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    return {name: dict(zip(header[1:], cells, strict=True)) for name, *cells in rows}


OTHER_VALUES = {
    "noise": 0.5,
    "scatter": 0.2,
    "peak_width": 0.02,
    "intensity": 50,
    "n_features": 60,
    "kinds": "counts",
    "n_interferents": 5,
    "r2_max": 0.8,
    "response": "nonlinear",
    "n_samples": 90,
    "n_shared": 2,
    "n_unique": 3,
    "random_state": 1,
}


def test_effects_of_all_arguments_are_documented():
    generator = inspect.signature(auto_datafusion.make_multisource_regression).parameters
    source = inspect.signature(auto_datafusion.SourceSpec).parameters
    explained_elsewhere = {"sources", "roles", "name", "kind", "role", "redundant_of"}
    assert set(_effects()) == set(OTHER_VALUES) == {*generator, *source} - explained_elsewhere


@pytest.mark.parametrize("argument", OTHER_VALUES)
def test_effect_of_each_argument_is_the_documented_one(argument):
    generator = inspect.signature(auto_datafusion.make_multisource_regression).parameters
    source = {"n_features": 80, "kind": "counts" if argument == "intensity" else "spectral"}
    changed, other = dict(source), {}
    if argument in generator and argument not in ("n_features", "kinds"):
        other[argument] = OTHER_VALUES[argument]
    else:
        changed[argument.replace("kinds", "kind")] = OTHER_VALUES[argument]
    before, after = (
        auto_datafusion.make_multisource_regression(
            **{"n_samples": 60, **arguments},
            sources=[auto_datafusion.SourceSpec(name, **values) for name in ("one", "two")],
        )
        for values, arguments in ((source, {}), (changed, other))
    )

    def same(get):
        first, second = np.asarray(get(before)), np.asarray(get(after))
        return first.shape[1:] == second.shape[1:] and np.allclose(first, second[: len(first)])

    observed = {
        "Concentrations": same(lambda data: data.truth.concentrations),
        "y": same(lambda data: data.y),
        "Positions of the peaks": same(lambda data: data.truth.peaks["one"][["center"]].T),
        "X": same(lambda data: data.X["one"]),
    }
    assert {name: "same" if equal else "changes" for name, equal in observed.items()} == _effects()[argument]


def test_working_directory_is_not_polluted():
    assert not [name for name in os.listdir(ROOT) if name.endswith((".joblib", ".json", ".csv"))]
