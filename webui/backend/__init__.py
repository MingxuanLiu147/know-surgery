"""FastAPI backend for the Know-Surgery research workbench."""

from importlib.util import find_spec
from pathlib import Path
import sys

# The WebUI also runs directly from an unpacked source checkout.
if find_spec("know_surgery") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
