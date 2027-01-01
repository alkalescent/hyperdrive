"""Tests for the Utils module."""

import importlib
import os

import pytest

from hyperdrive import Constants as C
from hyperdrive.Utils import SwissArmyKnife, extra

knife = SwissArmyKnife()


def test_extra_names_the_command() -> None:
    """A missing library ends in the command that installs it."""
    with pytest.raises(ImportError, match=r'pip install "hyperdrive\[ml\]"') as raised:
        with extra("ml"):
            importlib.import_module("no_such_library")
    assert raised.value.name == "no_such_library"


def test_extra_leaves_other_errors_alone() -> None:
    """Installing an extra does not mend a library that fails to load."""
    with pytest.raises(ImportError, match="^broken$"):
        with extra("ml"):
            raise ImportError("broken")


class Bucket:
    """An object that holds the attribute to replace."""

    def __init__(self) -> None:
        """Start on the live bucket."""
        self.bucket_name = "live-bucket"


class Source:
    """An object that reaches the attribute through another one."""

    def __init__(self) -> None:
        """Hold a store, a module, and plain values, as the brokers do."""
        self.api = os
        self.provider = "polygon"
        self.free = True
        self.store = Bucket()


class TestSwissArmyKnife:
    """Tests for the SwissArmyKnife utility class."""

    def test_replace_attr(self) -> None:
        """Test an attribute is replaced on the object and on nested ones."""
        source = Source()
        knife.replace_attr(source, "provider", "alpaca")
        assert source.provider == "alpaca"
        knife.replace_attr(source, "bucket_name", "dev-bucket")
        assert source.store.bucket_name == "dev-bucket"

    def test_replace_attr_adds_nothing(self) -> None:
        """Test an attribute found nowhere is not created."""
        source = Source()
        knife.replace_attr(source, "absent", "present")
        assert not hasattr(source, "absent")
        assert not hasattr(source.store, "absent")

    @pytest.mark.parametrize(
        ("ci", "bucket"), [(False, "dev-bucket"), (True, "live-bucket")]
    )
    def test_use_dev(
        self, monkeypatch: pytest.MonkeyPatch, ci: bool, bucket: str
    ) -> None:
        """Test a nested store moves to the dev bucket, except in CI."""
        monkeypatch.setattr(C, "CI", ci)
        monkeypatch.setenv("S3_DEV_BUCKET", "dev-bucket")

        assert knife.use_dev(Source()).store.bucket_name == bucket
