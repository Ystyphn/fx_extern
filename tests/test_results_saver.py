from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ..reporting import TradeResult, TradeResultSaver


class TestSave:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def results_pool(self):
        """Create mock trade results containing different parameter combinations."""

        first_result = MagicMock(spec=TradeResult)
        first_result.get_param_names.return_value = [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period"
        ]
        first_result.get_params_values.return_value = {
            "fast_sma_period": 3,
            "slow_sma_period": 9,
            "atr_period": 14
        }
        first_result.get_long_winrate.return_value = 65.0
        first_result.get_short_winrate.return_value = 70.0
        first_result.get_winrate.return_value = 67.5

        second_result = MagicMock(spec=TradeResult)
        second_result.get_param_names.return_value = [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period"
        ]
        second_result.get_params_values.return_value = {
            "fast_sma_period": 5,
            "slow_sma_period": 12,
            "atr_period": 21
        }
        second_result.get_long_winrate.return_value = 75.0
        second_result.get_short_winrate.return_value = 80.0
        second_result.get_winrate.return_value = 77.5

        return [first_result, second_result]

    @pytest.fixture
    def saver(self, results_pool):
        """Create a TradeResultSaver with mock trade results."""
        return TradeResultSaver(results_pool)

    @pytest.fixture
    def filepath(self):
        """Create the test output directory and remove the CSV before and after testing."""

        test_directory = Path("test_data")
        test_directory.mkdir(parents=True, exist_ok=True)

        csv_path = test_directory / "toy_trade_results.csv"

        if csv_path.exists():
            csv_path.unlink()

        yield csv_path

        if csv_path.exists():
            csv_path.unlink()

    # -------------------------------------------
    # Tests                                       |
    # -------------------------------------------

    def test_save_creates_csv_file(self, saver, filepath):
        """Verify that save creates a CSV file at the specified filepath."""

        saver.save(filepath)

        assert filepath.exists()
        assert filepath.is_file()

    def test_save_creates_csv_with_expected_columns(self, saver, filepath):
        """Verify that the generated CSV contains the expected columns in order."""

        saver.save(filepath)

        results_df = pd.read_csv(filepath)

        expected_columns = [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period",
            "long_winrate",
            "short_winrate",
            "winrate"
        ]

        assert results_df.columns.tolist() == expected_columns

    def test_save_creates_csv_with_expected_rows(self, saver, filepath):
        """Verify that the generated CSV contains the expected trade results."""

        saver.save(filepath)

        results_df = pd.read_csv(filepath)

        expected_df = pd.DataFrame([
            {
                "fast_sma_period": 3,
                "slow_sma_period": 9,
                "atr_period": 14,
                "long_winrate": 65.0,
                "short_winrate": 70.0,
                "winrate": 67.5
            },
            {
                "fast_sma_period": 5,
                "slow_sma_period": 12,
                "atr_period": 21,
                "long_winrate": 75.0,
                "short_winrate": 80.0,
                "winrate": 77.5
            }
        ])

        pd.testing.assert_frame_equal(results_df, expected_df)

    def test_save_uses_specified_filepath(self, saver, filepath):
        """Verify that save writes the CSV to the supplied filepath."""

        saver.save(filepath)

        assert filepath.parent == Path("test_data")
        assert filepath.name == "toy_trade_results.csv"
        assert filepath.exists()
