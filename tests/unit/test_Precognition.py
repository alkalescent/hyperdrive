"""Unit tests for Precognition module with mocked S3."""

from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import pytest

from hyperdrive import Constants as C

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up mock environment variables."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_DEV_BUCKET", "test-dev-bucket")
    monkeypatch.setenv("DEV", "true")


@pytest.fixture
def mock_file_ops(mock_env_vars: None) -> Generator[dict[str, MagicMock], None, None]:
    """Mock file operations (FileReader, FileWriter, Store)."""
    with (
        patch("hyperdrive.Precognition.FileWriter") as MockWriter,
        patch("hyperdrive.Precognition.FileReader") as MockReader,
    ):
        reader = MagicMock()
        writer = MagicMock()
        store = MagicMock()

        # Configure reader
        reader.load_csv.return_value = pd.DataFrame()
        reader.check_file_exists.return_value = True
        reader.load_json.return_value = {
            "features": ["f1", "f2", "f3", "f4", "f5"],
            "num_pca": 2,
        }
        reader.load_pickle.return_value = {}
        reader.store = store
        reader.store.download_dir = MagicMock()
        reader.store.download_file = MagicMock()

        # Configure store
        store.finder = MagicMock()
        store.finder.make_path = MagicMock()
        store.upload_file = MagicMock(return_value=True)
        store.download_dir = MagicMock()

        # Configure writer
        writer.save_pickle = MagicMock(return_value=True)
        writer.remove_files = MagicMock()
        writer.store = store

        MockReader.return_value = reader
        MockWriter.return_value = writer

        yield {"reader": reader, "writer": writer, "store": store}


@pytest.fixture
def oracle(mock_file_ops: dict[str, MagicMock]) -> Any:
    """Create Oracle instance with mocked dependencies."""
    from hyperdrive.Precognition import Oracle

    orc = Oracle()
    orc.reader = mock_file_ops["reader"]
    orc.writer = mock_file_ops["writer"]
    return orc


# ============================================================
# Tests
# ============================================================


class TestOracle:
    """Tests for the Oracle ML prediction class."""

    def test_init(self, oracle: Any) -> None:
        """Test Oracle initialization."""
        assert type(oracle).__name__ == "Oracle"
        assert hasattr(oracle, "writer")
        assert hasattr(oracle, "reader")
        assert hasattr(oracle, "calc")

    def test_filename(self, oracle: Any) -> None:
        """Test filename generation."""
        name = "dir/file"
        expected = f"models/latest/{name}.pkl"
        actual = oracle.get_filename(name)
        assert actual == expected

    def test_save_model_pickle(
        self, oracle: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test saving model pickle."""
        name = "test_model"
        mock_file_ops["writer"].save_pickle.return_value = True
        result = oracle.save_model_pickle(name, {"test": "data"})
        assert result is True
        mock_file_ops["writer"].save_pickle.assert_called_once_with(
            "models/latest/test_model.pkl", {"test": "data"}
        )

    def test_load_model_pickle(
        self, oracle: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test loading model pickle."""
        name = "test_model"
        mock_file_ops["reader"].load_pickle.return_value = {"test": "data"}
        result = oracle.load_model_pickle(name)
        assert result == {"test": "data"}
        mock_file_ops["reader"].load_pickle.assert_called_once_with(
            "models/latest/test_model.pkl"
        )

    def test_predict(self, oracle: Any) -> None:
        """Test the model folder is downloaded before the model is loaded from it."""
        data = pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6]})
        path = "models/latest/autogluon"
        with patch("hyperdrive.Precognition.TabularPredictor") as predictor:
            calls = MagicMock()
            calls.attach_mock(oracle.reader.store.download_dir, "download")
            calls.attach_mock(predictor.load, "load")

            result = oracle.predict(data)

        assert calls.mock_calls[:2] == [call.download(path), call.load(path)]
        predictor.load.return_value.predict.assert_called_once_with(data)
        assert result is predictor.load.return_value.predict.return_value

    def test_visualize(self, oracle: Any) -> None:
        """Test every point is a buy or a sell and every grid point is predicted."""
        X = np.random.rand(100, 5)
        y = np.array([True] * 30 + [False] * 70)

        with patch("hyperdrive.Precognition.TabularPredictor") as predictor:
            predictor.load.return_value.predict.side_effect = lambda data: pd.Series(
                [True] * len(data)
            )
            actual, centroid, radius, grid, preds = oracle.visualize(
                X=X, y=y, dimensions=2, refinement=4
            )

        assert [(len(axis[C.BUY]), len(axis[C.SELL])) for axis in actual] == [
            (30, 70),
            (30, 70),
        ]
        assert len(centroid) == 2
        assert radius > 0
        assert [len(axis) for axis in grid] == [16, 16]
        assert preds.tolist() == [1] * 16
