"""Verify that the tests detect defects.

Purpose
-------
A suite that always passes proves little. This tool copies the project to a temporary folder,
introduces **one defect at a time** and runs the related tests, which must fail. A defect that
survives reveals a gap in the tests. The project itself is never modified.

Procedure
---------
1. The selected tests are run on an intact copy and must pass; otherwise the failures observed
   afterwards would prove nothing.
2. For each defect, one excerpt of the code is replaced and the tests are run again. Only a failing
   test counts: a copy that cannot even be imported is reported as invalid.

Usage
-----
::

    python tools/check_bug_detection.py            # all defects
    python tools/check_bug_detection.py --list     # names only
    python tools/check_bug_detection.py poisson    # names that contain a text
    python tools/check_bug_detection.py --jobs 2   # number of simultaneous copies

The exit code is 0 only if every defect is detected.

Adding a defect
---------------
Append a :class:`Defect` to ``DEFECTS`` with the excerpt of the code, its defective version and the
test files expected to notice it. The excerpt must occur exactly once in the file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Defect:
    """One deliberate defect: excerpt of a file, defective version and tests to be run."""

    name: str
    file: str
    original: str
    defective: str
    tests: tuple[str, ...]


PRE, MET, TUN = ("preprocessing",), ("metrics",), ("tuning",)

DEFECTS = [
    # Preprocessing
    Defect(
        "scaling methods subtract the mean of the original data",
        "preprocessing.py",
        "self.center_ = scaled.mean(axis=0) if",
        "self.center_ = X.mean(axis=0) if",
        PRE,
    ),
    Defect(
        "poisson divides by zero",
        "preprocessing.py",
        "return _divide(X, self.scale_) - self.center_",
        "return X / self.scale_ - self.center_",
        PRE,
    ),
    Defect(
        "poisson accepts centered data",
        "preprocessing.py",
        "invalid = (magnitude > 0) & (mean <= _CANCELLATION * magnitude)",
        "invalid = np.zeros(mean.size, dtype=bool)",
        PRE,
    ),
    Defect(
        "poisson tolerates means that are zero only up to rounding",
        "preprocessing.py",
        "(mean <= _CANCELLATION * magnitude)\n        if",
        "(mean <= 0)\n        if",
        PRE,
    ),
    Defect(
        "msc uses the mean of the set being corrected",
        "preprocessing.py",
        "centered_reference = self.reference_ - self.reference_.mean()",
        "self.reference_ = X.mean(axis=0)\n"
        "        centered_reference = self.reference_ - self.reference_.mean()",
        PRE,
    ),
    Defect(
        "steps are applied in the reverse order",
        "preprocessing.py",
        "fitted = [clone(step) for step in as_steps(self.steps)]",
        "fitted = [clone(step) for step in as_steps(self.steps)][::-1]",
        PRE,
    ),
    Defect(
        "prediction applies the steps in the reverse order",
        "preprocessing.py",
        "enumerate(self.steps_, start=1)",
        "enumerate(self.steps_[::-1], start=1)",
        PRE,
    ),
    Defect(
        "every step learns from the original data",
        "preprocessing.py",
        "lambda s, d: s.fit(d, y).transform(d), data",
        "lambda s, d: s.fit(check_X(self, X, reset=True), y).transform(d), data",
        PRE,
    ),
    Defect(
        "steps of the user are modified",
        "preprocessing.py",
        "fitted = [clone(step) for step in as_steps(self.steps)]",
        "fitted = list(as_steps(self.steps))",
        ("models", "preprocessing"),
    ),
    # Validation and metrics
    Defect(
        "different indexes are ignored",
        "_validation.py",
        "    if len(a) != len(b) or a.index.equals(b.index):",
        "    if True:",
        ("validation",),
    ),
    Defect(
        "exchanged columns are ignored",
        "_validation.py",
        "        X = X.set_axis([str(column) for column in X.columns], axis=1)",
        "        X = X.to_numpy()",
        ("validation",),
    ),
    Defect(
        "the RPD ignores ddof",
        "metrics.py",
        "reference.std(ddof=ddof)",
        "reference.std(ddof=0)",
        MET,
    ),
    Defect(
        "the sign of the bias is inverted",
        "metrics.py",
        "bias = float(residuals.mean())",
        "bias = -float(residuals.mean())",
        MET,
    ),
    # Models
    Defect(
        "variance of y is not centered",
        "models/pls.py",
        "np.sum((y - self._y_mean) ** 2)",
        "np.sum(y**2)",
        ("models",),
    ),
    Defect(
        "PLS standardizes y",
        "models/pls.py",
        "scale=False)",
        "scale=True)",
        ("models",),
    ),
    # Tuning
    Defect(
        "preprocessing is learned from all samples",
        "tuning.py",
        "                X=features,\n",
        "                X=processed,\n",
        TUN,
    ),
    Defect(
        "held-out samples take part in the fit",
        "search.py",
        "clone(model).fit(X[train], y[train]).predict(X[test])",
        "clone(model).fit(X, y).predict(X[test])",
        TUN,
    ),
    Defect(
        "gamma does not follow the variance of X",
        "tuning.py",
        '"x_gamma": 1.0 / (processed.shape[1] * variance) if variance > 0 else 1.0',
        '"x_gamma": 1.0',
        TUN,
    ),
    Defect(
        "C and epsilon do not follow the unit of y",
        "tuning.py",
        '"y_std": float(np.std(target, ddof=1))',
        '"y_std": 1.0',
        TUN,
    ),
    Defect(
        "intervals given by the user are scaled",
        "spaces.py",
        "            dimensions[name] = parsed\n",
        "            dimensions[name] = (\n"
        "                Real(parsed.low * (factors or {}).get('y_std', 1),\n"
        "                     parsed.high * (factors or {}).get('y_std', 1), parsed.log)\n"
        "                if isinstance(parsed, Real) else parsed\n"
        "            )\n",
        ("spaces",),
    ),
    Defect(
        "PLS accepts the random search without a warning",
        "tuning.py",
        "        problem.reporter.warn(message)\n        return GridSearch()",
        "        return self.search",
        TUN,
    ),
    Defect(
        "a test set is required",
        "results.py",
        "    if X_test is None and y_test is not None:",
        "    if X_test is None:",
        ("known_bugs",),
    ),
    Defect(
        "the seed of the tuner does not reach the forest",
        "tuning.py",
        "            model.set_params(random_state=seed)",
        "            pass",
        ("search", "tuning"),
    ),
    # Search
    Defect(
        "the criterion is the plain average of the folds",
        "search.py",
        "finalize(losses.sum(axis=1) / problem.y.size)",
        "finalize((losses / sizes).mean(axis=1))",
        ("search",),
    ),
    Defect(
        "the genetic search averages folds without weights",
        "search.py",
        "return -total * n_folds / problem.y.size if np.isfinite(total) else np.nan",
        "return -total / len(y) if np.isfinite(total) else np.nan",
        ("search",),
    ),
    Defect(
        "the plateau is never recognized",
        "search.py",
        "        if self.reference - current > self.tolerance:",
        "        if True:",
        ("search",),
    ),
    Defect(
        "the plateau does not follow the unit of y",
        "search.py",
        "strategy.min_delta * float(np.std(problem.y, ddof=1))",
        "strategy.min_delta",
        ("search",),
    ),
    Defect(
        "the genetic search ignores Ctrl+C",
        "search.py",
        "        if interrupted:\n            raise KeyboardInterrupt",
        "        if False:\n            raise KeyboardInterrupt",
        ("search",),
    ),
    Defect(
        "global random generators are modified",
        "search.py",
        "        np.random.set_state(numpy_state)",
        "        pass",
        ("search",),
    ),
    Defect(
        "the worst candidate is selected",
        "search.py",
        "return int(np.nanargmin(scores))",
        "return int(np.nanargmax(scores))",
        ("search",),
    ),
    Defect(
        "the number of latent variables is shifted by one",
        "search.py",
        "columns = np.asarray(values) - 1",
        "columns = np.asarray(values) - 2",
        ("search",),
    ),
    # Messages, results and data
    Defect(
        "verbose=0 still writes messages",
        "_logging.py",
        "        if self.verbose >= level:",
        "        if True:",
        ("messages",),
    ),
    Defect(
        "cross-validated predictions are those of calibration",
        "results.py",
        '("cv", labels, target, held_out)',
        '("cv", labels, target, final.predict(X_cal))',
        ("results",),
    ),
    Defect(
        "the noise source contains information",
        "datasets.py",
        '            seen[spec.name] = []',
        '            seen[spec.name] = seen[specs[0].name]',
        ("datasets",),
    ),
]


def copy_project(folder: Path) -> None:
    """Copy only what the tests need."""
    for name in ("src", "tests"):
        ignored = shutil.ignore_patterns("__pycache__", "*.egg-info")
        shutil.copytree(ROOT / name, folder / name, ignore=ignored)
    shutil.copy(ROOT / "pyproject.toml", folder)


def run_tests(folder: Path, tests: tuple[str, ...]) -> tuple[int, str]:
    """Run test files with the copy of the package and return the exit code and the output."""
    environment = {
        **os.environ,
        "PYTHONPATH": str(folder / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
    }
    origin = "import auto_datafusion as a; print(a.__file__)"
    location = subprocess.run(
        [sys.executable, "-c", origin], env=environment, cwd=folder, capture_output=True, text=True
    )
    if location.returncode:
        return 2, location.stderr
    if not Path(location.stdout.strip()).is_relative_to(folder):
        raise RuntimeError("The tests would not use the modified copy of the package.")
    files = [f"tests/test_{name}.py" for name in tests]
    options = ["-x", "-q", "--tb=no", "-p", "no:cacheprovider", "-m", "not slow"]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", *options, *files],
        env=environment,
        cwd=folder,
        capture_output=True,
        text=True,
    )
    return done.returncode, done.stdout + done.stderr


def check(defect: Defect) -> tuple[str, str]:
    """Introduce one defect and return the verdict and its details."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name).resolve()
        copy_project(folder)
        path = folder / "src" / "auto_datafusion" / defect.file
        code = path.read_text(encoding="utf-8")
        if code.count(defect.original) != 1:
            return "INVALID", f"the excerpt occurs {code.count(defect.original)} times"
        path.write_text(code.replace(defect.original, defect.defective), encoding="utf-8")
        status, output = run_tests(folder, defect.tests)
    failed = [line for line in output.splitlines() if line.startswith("FAILED")]
    if status == 1 and failed:
        return "detected", failed[0].removeprefix("FAILED ").split(" - ")[0]
    if status == 0:
        return "SURVIVED", "no test failed"
    return "INVALID", output.strip().splitlines()[-1] if output.strip() else f"exit code {status}"


def check_intact(tests: list[str], jobs: int) -> bool:
    """Confirm that the selected tests pass without defects."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name).resolve()
        copy_project(folder)
        with ThreadPoolExecutor(jobs) as pool:
            outcomes = list(pool.map(lambda test: run_tests(folder, (test,)), tests))
    for test, (status, output) in zip(tests, outcomes, strict=True):
        if status:
            print(f"The tests of {test} fail without any defect:\n{output}")
    return not any(status for status, _ in outcomes)


def main() -> int:
    """Run the verification from the command line."""
    parser = argparse.ArgumentParser(description="Verify that the tests detect defects.")
    parser.add_argument("text", nargs="?", default="", help="part of the name of the defects")
    parser.add_argument("--list", action="store_true", help="show the names and exit")
    parser.add_argument("--jobs", type=int, default=4, help="simultaneous copies (default: 4)")
    options = parser.parse_args()
    selected = [defect for defect in DEFECTS if options.text.lower() in defect.name.lower()]
    if options.list or not selected:
        print("\n".join(defect.name for defect in selected) or "No defect has this name.")
        return 0 if selected else 2

    start = time.perf_counter()
    needed = sorted({test for defect in selected for test in defect.tests})
    if not check_intact(needed, options.jobs):
        return 2
    print(f"Intact copy: tests pass ({', '.join(needed)}).", flush=True)
    missed = 0
    with ThreadPoolExecutor(options.jobs) as pool:
        for defect, (verdict, detail) in zip(selected, pool.map(check, selected), strict=True):
            missed += verdict != "detected"
            print(f"{verdict:9s} {defect.name}  [{detail}]", flush=True)
    detected = len(selected) - missed
    print(f"{detected} of {len(selected)} defects detected in {time.perf_counter() - start:.0f}s.")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
