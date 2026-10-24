"""Shared paths. Importing this module also makes the package importable without installation."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = pathlib.Path(os.environ.get("DBT_RESULTS", ROOT / "results")).resolve()  # override with DBT_RESULTS
RESULTS.mkdir(parents=True, exist_ok=True)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "figures" / "out"
OUT.mkdir(exist_ok=True)
