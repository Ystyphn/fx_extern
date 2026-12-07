from pathlib import Path
from unittest.mock import MagicMock

import io
import pandas as pd
import pytest

from ..reporting import TradeResult, TradeResultLogger


class TestLog:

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
    def logger(self, results_pool):
        """Create a TradeResultLogger with mock trade results."""
        return TradeResultLogger(results_pool)

    @pytest.fixture(autouse=True)
    def cleanup_test_file(self):
        """Delete toy_trade_results.csv before and after every test."""

        test_directory = Path("test_data")
        test_directory.mkdir(parents=True, exist_ok=True)

        filepath = test_directory / "toy_trade_results.csv"

        if filepath.exists():
            filepath.unlink()

        yield

        if filepath.exists():
            filepath.unlink()

    # -------------------------------------------
    # Tests                                       |
    # -------------------------------------------

    def test_log_prints_dataframe(self, logger, capsys):
        """Verify that log prints the generated DataFrame."""

        logger.log()

        captured = capsys.readouterr()

        assert captured.out.strip() != ""

    def test_log_prints_expected_columns(self, logger, capsys):
        """Verify that log prints all expected column names."""

        logger.log()

        captured = capsys.readouterr()

        expected_columns = [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period",
            "long_winrate",
            "short_winrate",
            "winrate"
        ]

        for column in expected_columns:
            assert column in captured.out

    def test_log_prints_expected_rows(self, logger, capsys):
        """Verify that log prints the values from every trade result."""

        logger.log()

        captured = capsys.readouterr()

        expected_values = [
            "3", "9", "14", "65.0", "70.0", "67.5",
            "5", "12", "21", "75.0", "80.0", "77.5"
        ]

        for value in expected_values:
            assert value in captured.out

    def test_log_prints_expected_dataframe(self, logger, capsys):
        """Verify that log prints the complete expected DataFrame."""

        logger.log()

        captured = capsys.readouterr()

        actual_df = pd.read_fwf(
            io.StringIO(captured.out),
            index_col=0
        )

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

        pd.testing.assert_frame_equal(actual_df, expected_df)
