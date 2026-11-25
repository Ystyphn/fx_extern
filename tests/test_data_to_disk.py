import pandas as pd
import pytest
from pathlib import Path

from ..utils import DataToDisk


def test_save_data_creates_csv_file(tmp_path):
    """
    Tests whether save_data successfully creates a CSV file
    in the specified directory.
    """
    data = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "age": [25, 30]
    })

    DataToDisk().save_data(
        data,
        filepath=tmp_path,
        filename="test.csv"
    )

    assert (tmp_path / "test.csv").exists()


def test_save_data_preserves_dataframe_contents(tmp_path):
    """
    Tests whether save_data correctly preserves the original
    DataFrame contents when saving and subsequently reading the CSV.
    """
    data = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "age": [25, 30],
        "score": [95.5, 87.5]
    })

    DataToDisk().save_data(
        data,
        filepath=tmp_path,
        filename="test.csv"
    )

    loaded_data = pd.read_csv(tmp_path / "test.csv")

    pd.testing.assert_frame_equal(loaded_data, data)


def test_save_data_does_not_save_dataframe_index(tmp_path):
    """
    Tests whether save_data excludes the DataFrame index
    when saving the CSV file.
    """
    data = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "age": [25, 30]
    }, index=[10, 20])

    DataToDisk().save_data(
        data,
        filepath=tmp_path,
        filename="test.csv"
    )

    loaded_data = pd.read_csv(tmp_path / "test.csv")

    assert list(loaded_data.columns) == ["name", "age"]


def test_save_data_uses_default_filepath(tmp_path, monkeypatch):
    """
    Tests whether save_data uses the current working directory
    when no filepath argument is provided.
    """
    monkeypatch.chdir(tmp_path)

    data = pd.DataFrame({"value": [1, 2, 3]})

    DataToDisk().save_data(
        data,
        filename="test.csv"
    )

    assert (tmp_path / "test.csv").exists()


def test_save_data_uses_default_filename(tmp_path, monkeypatch):
    """
    Tests whether save_data generates a filename using the current
    date when no filename argument is provided.
    """
    import datetime as dt

    expected_filename = dt.datetime.now().strftime("%m-%d-%Y") + ".csv"

    DataToDisk().save_data(
        pd.DataFrame({"value": [1, 2, 3]}),
        filepath=tmp_path
    )

    assert (tmp_path / expected_filename).exists()


def test_save_data_uses_custom_filename(tmp_path):
    """
    Tests whether save_data respects a user-provided filename.
    """
    data = pd.DataFrame({"value": [1, 2, 3]})

    DataToDisk().save_data(
        data,
        filepath=tmp_path,
        filename="custom_name.csv"
    )

    assert (tmp_path / "custom_name.csv").exists()


def test_save_data_raises_file_not_found_error(tmp_path):
    """
    Tests whether save_data raises FileNotFoundError when the
    specified destination directory does not exist.
    """
    nonexistent_path = tmp_path / "nonexistent"

    with pytest.raises(FileNotFoundError):
        DataToDisk().save_data(
            pd.DataFrame({"value": [1, 2, 3]}),
            filepath=nonexistent_path,
            filename="test.csv"
        )


def test_save_data_does_not_modify_original_dataframe(tmp_path):
    """
    Tests whether save_data leaves the original DataFrame
    unchanged after saving it.
    """
    data = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "age": [25, 30]
    })

    original_data = data.copy(deep=True)

    DataToDisk().save_data(
        data,
        filepath=tmp_path,
        filename="test.csv"
    )

    pd.testing.assert_frame_equal(data, original_data)
