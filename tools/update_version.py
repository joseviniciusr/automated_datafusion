"""Write the version of the package in the citations.

Purpose
-------
The version is defined only in ``pyproject.toml``. The package reads it from the installation, but
``CITATION.cff`` and the BibTeX entry of the README are plain text, and this script updates them.

Usage
-----
After a change of ``version`` in ``pyproject.toml``::

    python tools/update_version.py

If the version changed, the year of the BibTeX entry becomes the current one. Nothing is written if
a file does not have the expected format.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The value to be replaced is what lies between the two groups. ``cff-version`` is that of the format.
CITATION = re.compile(r'^(version: ").*(")$', flags=re.MULTILINE)
NOTE = re.compile(r"^( *note += \{Python package, version ).*(\},?)$", flags=re.MULTILINE)
YEAR = re.compile(r"^( *year += \{).*(\},?)$", flags=re.MULTILINE)


def _replace(pattern: re.Pattern[str], value: str, text: str, file: str) -> str:
    """Replace the only occurrence of a value; none or several would mean an unexpected format."""
    updated, count = pattern.subn(lambda match: f"{match[1]}{value}{match[2]}", text)
    if count != 1:
        raise ValueError(f"{file}: expected exactly one line in the format {pattern.pattern!r}, found {count}.")
    return updated


def update(root: Path = ROOT, year: int | None = None) -> list[str]:
    """Write the version of ``pyproject.toml`` in the citations and return the names of the files changed."""
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    old = {name: (root / name).read_text(encoding="utf-8") for name in ("CITATION.cff", "README.md")}
    readme = _replace(NOTE, version, old["README.md"], "README.md")
    dated = _replace(YEAR, str(year or date.today().year), readme, "README.md")
    new = {
        "CITATION.cff": _replace(CITATION, version, old["CITATION.cff"], "CITATION.cff"),
        "README.md": dated if readme != old["README.md"] else readme,
    }
    changed = [name for name in new if new[name] != old[name]]
    for name in changed:
        (root / name).write_text(new[name], encoding="utf-8", newline="\n")
    return changed


def main() -> int:
    """Run the script from the command line."""
    argparse.ArgumentParser(description="Write the version of pyproject.toml in the citations.").parse_args()
    changed = update()
    print(f"Updated: {', '.join(changed)}" if changed else "The citations already have the current version.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
