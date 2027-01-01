"""Utilities for optional imports, object manipulation and the dev environment."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from types import ModuleType
from typing import Any, TypeVar

from . import Constants as C

T = TypeVar("T")


@contextmanager
def extra(name: str) -> Generator[None, None, None]:
    """Say how to install a library that the imports in the block do not find.

    Args:
        name: The extra in pyproject.toml that installs the library.

    Raises:
        ImportError: If a library is not installed.
    """
    try:
        yield
    except ModuleNotFoundError as error:
        raise ImportError(
            f'{error}. To install it: pip install "hyperdrive[{name}]"',
            name=error.name,
        ) from error


class SwissArmyKnife:
    """Multi-purpose utility class for object manipulation.

    Provides methods for recursively replacing object attributes
    and configuring objects for development environments.
    """

    def replace_attr(self, obj: T, find_key: str, replace_val: Any) -> T:
        """Recursively replace an attribute value in an object.

        Searches for the specified attribute on the object and its nested
        attributes, replacing all occurrences with the new value.

        Args:
            obj: The object to modify.
            find_key: The attribute name to search for.
            replace_val: The new value to set.

        Returns:
            The modified object with replaced attribute values.
        """
        if hasattr(obj, find_key):
            setattr(obj, find_key, replace_val)
        # A plain value, such as a str or a bool, has no __dict__. A module, such
        # as Robinhood.api, leads to other modules and back to itself.
        elif hasattr(obj, "__dict__") and not isinstance(obj, ModuleType):
            for value in vars(obj).values():
                self.replace_attr(value, find_key, replace_val)
        return obj

    def use_dev(self, obj: T) -> T:
        """Configure an object to use the development S3 bucket.

        Replaces the bucket_name attribute with the dev bucket when not in CI.

        Args:
            obj: The object to configure for development.

        Returns:
            The object configured with dev bucket name (or unchanged in CI).
        """
        # or simply make DevStore class that has s3 dev bucket name
        dev_obj = obj
        if not C.CI:
            dev_bucket = os.environ["S3_DEV_BUCKET"]
            dev_obj = self.replace_attr(obj, "bucket_name", dev_bucket)
        return dev_obj
