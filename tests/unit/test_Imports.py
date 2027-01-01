"""Tests that a module loads no library it does not need."""

import subprocess
import sys
from pathlib import Path

import hyperdrive

# The modules about a heavy library, or that import one of them.
HEAVY_MODULES = {
    "Broker",
    "Exchange",
    "History",
    "OrderGuard",
    "Precognition",
    "Rebalance",
}
HEAVY_LIBRARIES = {
    "autogluon.tabular",
    "binance",
    "icosphere",
    "imblearn",
    "matplotlib",
    "numba",
    "plotly",
    "robin_stocks",
    "scipy",
    "sklearn",
    "torch",
    "vectorbt",
}
# Prints each module with the heavy libraries loaded by its import.
SCRIPT = """
import importlib
import sys

heavy = set(sys.argv[1].split(","))
for name in sys.argv[2:]:
    importlib.import_module(name)
    print(name, *sorted(heavy & set(sys.modules)))
"""


def test_light_modules_load_no_heavy_library() -> None:
    """Import every other module in a fresh interpreter."""
    root = Path(hyperdrive.__file__).parent
    modules = [
        ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for path in sorted(root.rglob("*.py"))
        if path.stem not in HEAVY_MODULES | {"__init__"}
    ]
    assert "hyperdrive.sources.Polygon" in modules
    output = subprocess.run(
        [sys.executable, "-c", SCRIPT, ",".join(HEAVY_LIBRARIES), *modules],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert output.splitlines() == modules
