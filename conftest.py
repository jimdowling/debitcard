"""
pytest bootstrap: put the src/ program directories on sys.path so tests can
import the pipeline modules by their top-level name (e.g. `compute_derived_features`,
`synth_utils`) — the same flat import names the modules use among themselves and
that Hopsworks co-locates at job/app runtime.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_ROOT, "src")

for _sub in (
    "utils",
    "batch-features",
    "streaming-features",
    "dbt-fraud",
    "governance",
    "train",
    "inference",
):
    _path = os.path.join(_SRC, _sub)
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)
