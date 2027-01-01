"""Unit tests for Storage module using moto to mock S3.

This test file uses moto to create an in-memory S3 environment,
eliminating the need for real AWS credentials and network calls.
"""

import os
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from moto import mock_aws

from hyperdrive import Constants as C
from hyperdrive.Storage import Store

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture(scope="module")
def s3() -> Generator[Any, None, None]:
    """Reuse the mock S3 service and boto resource within each worker."""
    with pytest.MonkeyPatch.context() as env, mock_aws():
        env.setenv("AWS_ACCESS_KEY_ID", "testing")
        env.setenv("AWS_SECRET_ACCESS_KEY", "testing")
        env.setenv("AWS_DEFAULT_REGION", "us-east-1")
        env.setenv("S3_BUCKET", "test-bucket")
        env.setenv("S3_DEV_BUCKET", "test-dev-bucket")
        env.setenv("DEV", "true")
        yield boto3.resource("s3", region_name="us-east-1")


@pytest.fixture
def mock_s3(
    s3: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[Store, Any], None, None]:
    """Seed a fresh bucket and isolate local downloads for each test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "DEV", True)
    bucket = s3.create_bucket(Bucket="test-dev-bucket")
    bucket.put_object(Key="data/symbols.csv", Body=b"Symbol,Name\nAAPL,Apple")
    bucket.put_object(Key="README.md", Body=b"# Test README")
    try:
        yield Store(), bucket
    finally:
        bucket.objects.all().delete()
        bucket.delete()


@pytest.fixture
def store(mock_s3: Any) -> Store:
    """Create a Store instance with mocked S3."""
    return mock_s3[0]


@pytest.fixture
def s3_bucket(mock_s3: Any) -> Any:
    """Get the mocked S3 bucket."""
    return mock_s3[1]


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for file operations."""
    test_dir = tmp_path / "dev"
    test_dir.mkdir()
    return test_dir


# ============================================================
# Test Class
# ============================================================


class TestStore:
    """Unit tests for Store class with mocked S3."""

    def test_init(self, store: Store) -> None:
        """Test Store initialization."""
        assert type(store).__name__ == "Store"
        assert hasattr(store, "bucket_name")
        assert hasattr(store, "finder")
        assert store.bucket_name == "test-dev-bucket"

    def test_get_bucket_name(self, store: Store) -> None:
        """Test bucket name resolution from environment."""
        assert store.get_bucket_name() == "test-dev-bucket"

    def test_get_bucket(self, store: Store) -> None:
        """Test getting S3 bucket resource."""
        bucket = store.get_bucket()
        assert hasattr(bucket, "Object")

    def test_upload_file(self, store: Store, tmp_path: Path) -> None:
        """Test uploading a file to S3."""
        # Create a test file
        test_file = tmp_path / "test_upload.txt"
        test_file.write_text("test content")

        # Upload it
        store.upload_file(str(test_file))

        # Verify it exists
        assert store.key_exists(str(test_file))

    def test_upload_dir(self, store: Store, tmp_path: Path) -> None:
        """Test uploading a directory to S3."""
        # Create test directory with files
        test_dir = tmp_path / "test_dir"
        test_dir.mkdir()
        (test_dir / "file1.txt").write_text("content1")
        (test_dir / "file2.txt").write_text("content2")

        store.upload_dir(path=str(test_dir))

        # Verify files were uploaded
        keys = store.get_keys(str(test_dir).replace(os.sep, "/"))
        assert len(keys) >= 2

    def test_upload_dir_raises_on_worker_failure(
        self, store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a failed upload surfaces instead of being silently dropped."""
        test_dir = tmp_path / "failing_dir"
        test_dir.mkdir()
        (test_dir / "file1.txt").write_text("content1")

        def explode(path: str) -> None:
            """Fail the way a rejected S3 upload would."""
            raise OSError(f"upload rejected: {path}")

        monkeypatch.setattr(store, "upload_file", explode)

        with pytest.raises(OSError, match="upload rejected"):
            store.upload_dir(path=str(test_dir))

    def test_get_bucket_follows_renamed_bucket(
        self, store: Store, s3_bucket: Any
    ) -> None:
        """Test a cached thread session still honors a later bucket rename."""
        original = store.get_bucket().name
        store.bucket_name = "renamed-bucket"
        assert store.get_bucket().name == "renamed-bucket"
        assert original != "renamed-bucket"

    def test_get_session_is_reused_within_a_thread(self, store: Store) -> None:
        """Test the per-thread session is built once and then reused."""
        assert store.get_session() is store.get_session()

    def test_get_session_is_distinct_between_threads(self, store: Store) -> None:
        """Keep directory workers from sharing a boto3 session."""
        session = store.get_session()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(store.get_session).result() is not session

    def test_get_keys(self, store: Store, s3_bucket: Any) -> None:
        """Test listing keys from S3."""
        keys = store.get_keys()

        # Should include the pre-seeded files
        assert "data/symbols.csv" in keys
        assert "README.md" in keys

    def test_get_keys_with_filter(self, store: Store, s3_bucket: Any) -> None:
        """Test listing keys with prefix filter."""
        keys = store.get_keys(filter="data/")

        assert "data/symbols.csv" in keys
        assert "README.md" not in keys

    def test_key_exists_true(self, store: Store, s3_bucket: Any) -> None:
        """Test key_exists returns True for existing keys."""
        assert store.key_exists("data/symbols.csv") is True
        assert store.key_exists("README.md") is True

    def test_key_exists_false(self, store: Store, s3_bucket: Any) -> None:
        """Test key_exists returns False for non-existing keys."""
        assert store.key_exists("non_existent_file.txt") is False

    def test_download_file(self, store: Store, s3_bucket: Any, tmp_path: Path) -> None:
        """Test a key is saved under the same relative path."""
        saved = tmp_path / "data" / "symbols.csv"
        saved.parent.mkdir()
        saved.write_text("old copy")

        store.download_file("data/symbols.csv")
        assert saved.read_bytes() == b"Symbol,Name\nAAPL,Apple"

    def test_download_file_not_found(
        self, store: Store, s3_bucket: Any, tmp_path: Path
    ) -> None:
        """Test downloading non-existent file raises ClientError."""
        with pytest.raises(ClientError):
            store.download_file("non_existent_file.txt")

    @pytest.mark.parametrize("local", [{}, {"prices.csv": "old"}], ids=["new", "old"])
    @pytest.mark.parametrize(
        "error",
        [
            EndpointConnectionError(endpoint_url="https://s3.amazonaws.com"),
            ClientError({"Error": {"Code": "403"}}, "HeadObject"),
            ClientError({"Error": {"Code": "404"}}, "HeadObject"),
        ],
        ids=["offline", "refused", "missing"],
    )
    def test_failed_download_changes_no_local_file(
        self,
        store: Store,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        error: Exception,
        local: dict[str, str],
    ) -> None:
        """Test a failed download keeps the local copy and leaves no partial file."""
        for name, text in local.items():
            (tmp_path / name).write_text(text)

        def fail(key: str, file: Any) -> None:
            file.write(b"Time,Open\n2026-01-01,1.0\n")
            raise error

        bucket = MagicMock()
        bucket.download_fileobj.side_effect = fail
        monkeypatch.setattr(store, "get_bucket", MagicMock(return_value=bucket))

        with pytest.raises(type(error)):
            store.download_file("prices.csv")

        assert {path.name: path.read_text() for path in tmp_path.iterdir()} == local

    def test_create_object_keeps_the_first(self, store: Store, s3_bucket: Any) -> None:
        """Tell the writer that created a key from one that came later."""
        assert store.create_object(r"models\latest\orders\a.json", "first") is True
        assert store.create_object("models/latest/orders/a.json", "second") is False

        saved = s3_bucket.Object("models/latest/orders/a.json").get()["Body"].read()
        assert saved == b"first"

    def test_create_object_raises_when_s3_refuses(self, store: Store) -> None:
        """A write that S3 refuses for another reason says nothing about the key."""
        conflict = ClientError(
            {"Error": {"Code": "ConditionalRequestConflict"}}, "PutObject"
        )
        store.get_bucket = MagicMock()
        store.get_bucket.return_value.put_object.side_effect = conflict

        with pytest.raises(ClientError, match="ConditionalRequestConflict"):
            store.create_object("models/latest/orders/a.json", "first")

    def test_delete_objects(self, store: Store, s3_bucket: Any) -> None:
        """Test deleting objects from S3."""
        # Add a test file first
        s3_bucket.put_object(Key="to_delete.txt", Body=b"delete me")
        assert store.key_exists("to_delete.txt")

        # Delete it
        store.delete_objects(["to_delete.txt"])

        # Verify it's gone
        assert not store.key_exists("to_delete.txt")

    def test_delete_objects_empty_list(self, store: Store) -> None:
        """Test delete_objects handles empty list gracefully."""
        # Should not raise
        store.delete_objects([])

    def test_copy_object(self, store: Store, s3_bucket: Any) -> None:
        """Test copying an object within S3."""
        src = "README.md"
        dst = "README_copy.md"

        # Verify source exists, destination doesn't
        assert store.key_exists(src)
        assert not store.key_exists(dst)

        # Copy
        store.copy_object(src, dst)

        # Both should exist now
        assert store.key_exists(src)
        assert store.key_exists(dst)

        # Cleanup
        store.delete_objects([dst])

    def test_rename_key(self, store: Store, s3_bucket: Any) -> None:
        """Test renaming (move) an object in S3."""
        # Create a file to rename
        s3_bucket.put_object(Key="original.txt", Body=b"content")
        assert store.key_exists("original.txt")

        # Rename it
        store.rename_key("original.txt", "renamed.txt")

        # Original should be gone, new should exist
        assert not store.key_exists("original.txt")
        assert store.key_exists("renamed.txt")

        # Cleanup
        store.delete_objects(["renamed.txt"])

    def test_last_modified(self, store: Store, s3_bucket: Any) -> None:
        """Test getting last modified time of an object."""
        modified_time = store.last_modified("README.md")

        # Should return a datetime
        assert isinstance(modified_time, datetime)
        assert hasattr(modified_time, "year")

    def test_modified_delta(self, store: Store, s3_bucket: Any) -> None:
        """Test getting time delta since last modification."""
        delta = store.modified_delta("README.md")

        # Should return a timedelta
        assert isinstance(delta, timedelta)
        assert hasattr(delta, "total_seconds")
        # File was just created, so delta should be small
        assert delta.total_seconds() < 10

    def test_key_exists_with_download(
        self, store: Store, s3_bucket: Any, tmp_path: Path
    ) -> None:
        """Test key_exists with download=True saves the key it finds."""
        result = store.key_exists("data/symbols.csv", download=True)
        assert result is True
        assert (tmp_path / "data" / "symbols.csv").exists()

    def test_key_exists_download_not_found(self, store: Store, s3_bucket: Any) -> None:
        """Test key_exists with download=True for non-existent file."""
        result = store.key_exists("non_existent.txt", download=True)
        assert result is False

    def test_download_dir(self, store: Store, s3_bucket: Any, tmp_path: Path) -> None:
        """Test every key under the prefix is saved, and no other key."""
        s3_bucket.put_object(Key="data/ohlc/AAPL.csv", Body=b"Time,Open\n")

        store.download_dir("data/")

        saved = [
            path.relative_to(tmp_path).as_posix()
            for path in tmp_path.rglob("*")
            if path.is_file()
        ]
        assert sorted(saved) == ["data/ohlc/AAPL.csv", "data/symbols.csv"]

    def test_download_dir_raises_for_a_file_it_cannot_fetch(
        self, store: Store, s3_bucket: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a partial directory, such as half a model, is not taken as whole."""
        listed = ["data/symbols.csv", "data/deleted_since.csv"]
        monkeypatch.setattr(store, "get_keys", lambda path: listed)

        with pytest.raises(ClientError):
            store.download_dir("data/")

    def test_download_dir_rejects_key_outside_working_dir(
        self,
        store: Store,
        s3_bucket: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test a listed key that leaves the working directory stops the download."""
        work = tmp_path / "work"
        work.mkdir()
        monkeypatch.chdir(work)
        # S3 lists keys in order, and this one sorts after data/symbols.csv, so
        # a loop that checked each key as it downloaded would fetch that first.
        s3_bucket.put_object(Key="data/zz/../../../outside.csv", Body=b"Time,Open\n")

        with pytest.raises(ValueError, match="outside the working directory"):
            store.download_dir("data/")

        assert not (tmp_path / "outside.csv").exists()
        assert not (work / "data" / "symbols.csv").exists()


def test_private_objects(store: Store) -> None:
    """Read fresh bytes, keep conditional records and replace complete targets."""
    assert store.read_object("private\\fixture", missing_ok=True) is None
    with pytest.raises(ClientError, match="NoSuchKey"):
        store.read_object("private/fixture")
    store.write_object("private\\fixture", b"old")
    store.write_object("private/fixture", "new")
    assert store.read_object("private/fixture") == b"new"


def test_storage_uses_portable_keys(store: Store, s3_bucket: Any) -> None:
    """Round-trip a Windows path using the same slash-delimited object key."""
    local = Path(r"data\prices.csv")
    store.finder.make_path(str(local))
    local.write_bytes(b"Time,Close\n2026-12-24,100\n")
    store.upload_file(r"data\prices.csv")
    body = s3_bucket.Object("data/prices.csv").get()["Body"].read()
    assert body == local.read_bytes()

    local.unlink()
    store.download_file(r"data\prices.csv")
    assert local.read_bytes() == body
