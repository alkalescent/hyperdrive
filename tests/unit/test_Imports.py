"""Tests that a module loads no library it does not need."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from smoke import EXTRA_MODULES, get_plain_modules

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
    "transformers",
    "vectorbt",
}
# Prints each module with the heavy libraries loaded by its import.
LOADED = """
import importlib
import sys

heavy = set(sys.argv[1].split(","))
for name in sys.argv[2:]:
    importlib.import_module(name)
    print(name, *sorted(heavy & set(sys.modules)))
"""
# Runs the smoke test of a plain install where no heavy library can be imported.
MISSING = """
import sys

sys.modules.update(dict.fromkeys(sys.argv[1].split(",")))
sys.path.insert(0, "tests")
import smoke

smoke.test_plain_install()
"""


def run(script: str, *args: str) -> list[str]:
    """Run a script in a fresh interpreter and return the lines it prints."""
    command = [sys.executable, "-c", script, ",".join(HEAVY_LIBRARIES), *args]
    output = subprocess.run(command, check=True, capture_output=True, text=True)
    return output.stdout.splitlines()


def test_light_modules_load_no_heavy_library() -> None:
    """Import every module that a plain install can, with the extras installed."""
    modules = get_plain_modules()
    assert "hyperdrive.sources.Polygon" in modules
    assert run(LOADED, *modules) == modules


def test_a_missing_extra_is_named() -> None:
    """The other modules say what to install, and the light ones need nothing."""
    assert len(run(MISSING)) == len(get_plain_modules()) + len(EXTRA_MODULES)


def test_all_holds_every_extra() -> None:
    """`hyperdrive[all]` installs what each extra does."""
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    (requirement,) = extras.pop("all")
    assert requirement == f"hyperdrive[{','.join(extras)}]"
    assert set(EXTRA_MODULES.values()) <= set(extras)


def test_the_backtest_extra_holds_what_vectorbt_loads_on_demand() -> None:
    """Vectorbt imports `ta` inside a function, where no search for imports looks."""
    vbt = pytest.importorskip("vectorbt")
    assert vbt.IndicatorFactory.get_ta_indicators()
