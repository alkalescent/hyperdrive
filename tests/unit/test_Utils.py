"""Tests for the Utils module."""

import os

import pytest

from hyperdrive import Constants as C
from hyperdrive.Utils import SwissArmyKnife

knife = SwissArmyKnife()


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
