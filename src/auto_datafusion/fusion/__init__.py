"""Data fusion at three levels.

Purpose
-------
Several techniques often describe the same samples. This subpackage joins their data, evaluates the
combinations of sources and compares them with each source alone.

Position in the architecture
----------------------------
The subpackage uses the models, the tuner and the reports of the individual models. None of them
depends on it. Modules whose names start with an underscore are internal.

Examples
--------
Combinations are named after their sources:

>>> from auto_datafusion.fusion._checks import label_of
>>> label_of(("xrf", "nir"))
'xrf+nir'
"""
