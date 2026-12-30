"""Files that take the place of previous ones only when they are complete (internal module).

Purpose
-------
Writing directly to an existing file erases its content at once. If the writing is then interrupted,
by an error, by Ctrl+C or by a full disk, both the previous and the new content are lost.
:func:`complete_files` prevents this: the new content is written to a temporary file, which takes the
place of the previous one at the end.

Position in the architecture
----------------------------
``_files`` sits at the bottom of the package: it imports no other module, and is used by ``results``
and ``export``.

Limits
------
* The content is not forced to reach the disk, so that a power failure may still cause losses.
* If the process is terminated by the operating system, a temporary file may remain in the folder.
* On Windows, a file that is open in another program cannot be replaced, which is reported.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

__all__ = ["complete_files"]


def _refusal(path: Path, replaced: list[Path]) -> PermissionError:
    """Return the error about a file that cannot be replaced, with what has already been changed."""
    names = " and ".join(item.name for item in replaced)
    changed = f"{names} had already been replaced." if replaced else "No file was changed."
    return PermissionError(
        f"{path} cannot be replaced. Close it in other programs, such as Excel, verify that it is not "
        f"read-only, or use another name. {changed}"
    )


def _check_destination(path: Path, target: Path) -> None:
    """Verify a destination before anything is written. Errors contain the path given by the user."""
    if not target.parent.is_dir():
        raise FileNotFoundError(
            f"The folder of {path} does not exist. Create it, or use a folder that exists."
        )
    if target.is_dir():
        raise IsADirectoryError(f"{path} is a folder, and the name of a file is required.")
    if target.exists():
        try:
            target.open("ab").close()  # Nothing is written; only the permission is verified.
        except PermissionError as error:
            raise _refusal(path, []) from error


@contextlib.contextmanager
def complete_files(*destinations: Path) -> Iterator[list[Path]]:
    """Provide temporary files, which take the place of the destinations if no error occurs.

    The temporary files are in the folder of each destination, because a file cannot always be moved
    to another disk, and have the same extension, from which joblib chooses the format. All of them
    must be written within the context. The destinations are replaced at the end, one after the other.
    After an error, the temporary files are removed.

    Parameters
    ----------
    *destinations : pathlib.Path
        Files to be created or replaced. If one of them is a link, the file to which it leads is
        replaced, and the link remains.

    Yields
    ------
    list of pathlib.Path
        One temporary file for each destination, in the same order.

    Raises
    ------
    FileNotFoundError
        If the folder of a destination does not exist.
    IsADirectoryError
        If a destination is a folder.
    PermissionError
        If a destination cannot be replaced.
    """
    targets = [Path(os.path.realpath(path)) for path in destinations]
    for path, target in zip(destinations, targets, strict=True):
        _check_destination(path, target)
    # The files of the module tempfile would be private to the user, even after the replacement.
    temporary = [
        target.with_name(f"{target.stem}-{uuid.uuid4().hex[:8]}.tmp{target.suffix}") for target in targets
    ]
    replaced: list[Path] = []
    try:
        yield temporary
        for path, target, new in zip(destinations, targets, temporary, strict=True):
            try:
                os.replace(new, target)
            except PermissionError as error:
                raise _refusal(path, replaced) from error
            replaced.append(path)
    finally:
        for new in temporary:
            with contextlib.suppress(OSError):  # The original error is more important.
                new.unlink(missing_ok=True)
