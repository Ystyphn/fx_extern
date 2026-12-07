from abc import ABC
from typing import Dict, List
from unittest.mock import MagicMock

import pytest

from ..reporting import TradeResult, TradeResultManipulator


class ConcreteTradeResultManipulator(TradeResultManipulator):
    """Concrete implementation used exclusively for testing."""


class TestTradeResultManipulatorInitialization:

    # -------------------------------------------
    # Fixtures
    # -------------------------------------------

    @pytest.fixture
    def results_pool(self):
        """Create a collection of mocked TradeResult instances."""
        return [
            MagicMock(spec=TradeResult),
            MagicMock(spec=TradeResult)
        ]

    # -------------------------------------------
    # Tests
    # -------------------------------------------

    def test_initializes_with_results_pool(self, results_pool):
        """Verify that the manipulator stores the supplied results pool."""
        manipulator = ConcreteTradeResultManipulator(results_pool)

        assert manipulator.results_pool is results_pool

    def test_raises_exception_for_empty_results_pool(self):
        """Verify that initialization rejects an empty results pool."""
        with pytest.raises(Exception, match="results_pool is empty!"):
            ConcreteTradeResultManipulator([])


class TestGenerateColumns:

    # -------------------------------------------
    # Fixtures
    # -------------------------------------------

    @pytest.fixture
    def results_pool(self):
        """Create a results pool containing a mocked TradeResult."""
        result = MagicMock(spec=TradeResult)
        result.get_param_names.return_value = [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period"
        ]

        return [result]

    @pytest.fixture
    def manipulator(self, results_pool):
        """Create a concrete manipulator using the mocked results pool."""
        return ConcreteTradeResultManipulator(results_pool)

    # -------------------------------------------
    # Tests
    # -------------------------------------------

    def test_returns_list(self, manipulator):
        """Verify that generate_columns returns a list."""
        result = manipulator._generate_columns()

        assert isinstance(result, list)

    def test_includes_parameter_names(self, manipulator):
        """Verify that generate_columns includes all parameter names."""
        result = manipulator._generate_columns()

        assert result[:3] == [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period"
        ]

    def test_includes_winrate_columns(self, manipulator):
        """Verify that generate_columns includes all three winrate columns."""
        result = manipulator._generate_columns()

        assert result[-3:] == [
            "long_winrate",
            "short_winrate",
            "winrate"
        ]

    def test_returns_all_columns_in_correct_order(self, manipulator):
        """Verify that generate_columns returns parameter and winrate columns in the expected order."""
        result = manipulator._generate_columns()

        assert result == [
            "fast_sma_period",
            "slow_sma_period",
            "atr_period",
            "long_winrate",
            "short_winrate",
            "winrate"
        ]

    def test_retrieves_parameter_names_from_first_result(self, manipulator):
        """Verify that parameter names are retrieved from the first TradeResult."""
        first_result = manipulator.results_pool[0]

        manipulator._generate_columns()

        first_result.get_param_names.assert_called_once_with()


class TestGenerateRows:

    # -------------------------------------------
    # Fixtures
    # -------------------------------------------

    @pytest.fixture
    def result(self):
        """Create a mocked TradeResult with parameter values and winrates."""
        result = MagicMock(spec=TradeResult)

        result.get_params_values.return_value = {
            "fast_sma_period": 3,
            "slow_sma_period": 9,
            "atr_period": 3
        }

        result.get_long_winrate.return_value = 65.0
        result.get_short_winrate.return_value = 70.0
        result.get_winrate.return_value = 67.5

        return result

    @pytest.fixture
    def manipulator(self):
        """Create a concrete manipulator with a non-empty results pool."""
        return ConcreteTradeResultManipulator([
            MagicMock(spec=TradeResult)
        ])

    # -------------------------------------------
    # Tests
    # -------------------------------------------

    def test_returns_dict(self, manipulator, result):
        """Verify that generate_rows returns a dictionary."""
        row = manipulator._generate_rows(result)

        assert isinstance(row, dict)

    def test_includes_parameter_values(self, manipulator, result):
        """Verify that generate_rows includes all strategy parameter values."""
        row = manipulator._generate_rows(result)

        assert row["fast_sma_period"] == [3]
        assert row["slow_sma_period"] == [9]
        assert row["atr_period"] == [3]

    def test_includes_winrate_values(self, manipulator, result):
        """Verify that generate_rows includes all three winrate values."""
        row = manipulator._generate_rows(result)

        assert row["long_winrate"] == [65.0]
        assert row["short_winrate"] == [70.0]
        assert row["winrate"] == [67.5]

    def test_returns_all_values(self, manipulator, result):
        """Verify that generate_rows returns parameter values and winrates together."""
        row = manipulator._generate_rows(result)

        assert row == {
            "fast_sma_period": [3],
            "slow_sma_period": [9],
            "atr_period": [3],
            "long_winrate": [65.0],
            "short_winrate": [70.0],
            "winrate": [67.5]
        }

    def test_retrieves_parameter_values(self, manipulator, result):
        """Verify that generate_rows retrieves parameter values from the TradeResult."""
        manipulator._generate_rows(result)

        result.get_params_values.assert_called_once_with()

    def test_retrieves_winrates(self, manipulator, result):
        """Verify that generate_rows retrieves all winrate values from the TradeResult."""
        manipulator._generate_rows(result)

        result.get_long_winrate.assert_called_once_with()
        result.get_short_winrate.assert_called_once_with()
        result.get_winrate.assert_called_once_with()
