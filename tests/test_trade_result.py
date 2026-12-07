import numpy as np
import pandas as pd
import pytest

from ..reporting import TradeResult


# -------------------------------------------
# Testing TradeResult initialization         |
# -------------------------------------------

class TestTradeResultInitialization:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def signals_df(self):
        """Provide long and short signals for testing trade statistics."""

        return pd.DataFrame({
            "long_signal": [1, 1, 1, 0],
            "short_signal": [1, 1, 0, 1]
        })

    @pytest.fixture
    def outcomes_df(self):
        """Provide valid long and short outcomes."""

        return pd.DataFrame({
            "long_outcome": [1, 0, 1, 0],
            "short_outcome": [0, 1, 1, 0]
        })

    @pytest.fixture
    def params(self):
        """Provide sample strategy parameters."""

        return {
            "fast_sma": 3,
            "slow_sma": 9,
            "atr_period": 3
        }

    # -------------------------------------------
    # Testing __init__()                         |
    # -------------------------------------------

    def test_initializes_long_wins(
        self,
        signals_df,
        outcomes_df,
        params
    ):
        """Verify that the constructor correctly counts winning long trades."""

        result = TradeResult(signals_df, outcomes_df, params)

        assert result.long_wins == 2

    def test_initializes_long_trades(
        self,
        signals_df,
        outcomes_df,
        params
    ):
        """Verify that the constructor correctly counts long trade signals."""

        result = TradeResult(signals_df, outcomes_df, params)

        assert result.long_trades == 3

    def test_initializes_short_wins(
        self,
        signals_df,
        outcomes_df,
        params
    ):
        """Verify that the constructor correctly counts winning short trades."""

        result = TradeResult(signals_df, outcomes_df, params)

        assert result.short_wins == 2

    def test_initializes_short_trades(
        self,
        signals_df,
        outcomes_df,
        params
    ):
        """Verify that the constructor correctly counts short trade signals."""

        result = TradeResult(signals_df, outcomes_df, params)

        assert result.short_trades == 3

    def test_initializes_params(
        self,
        signals_df,
        outcomes_df,
        params
    ):
        """Verify that the constructor stores the supplied strategy parameters."""

        result = TradeResult(signals_df, outcomes_df, params)

        assert result.params == params


# -------------------------------------------
# Testing _handle_error()                    |
# -------------------------------------------

class TestHandleError:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def outcomes_df(self):
        """Provide valid long and short outcomes."""

        return pd.DataFrame({
            "long_outcome": [1, 0, 1, 0],
            "short_outcome": [0, 1, 1, 0]
        })

    # -------------------------------------------
    # Testing _handle_error()                    |
    # -------------------------------------------

    def test_does_not_raise_error_when_outcomes_are_valid(
        self,
        outcomes_df
    ):
        """Verify that valid binary outcomes pass validation."""

        result = TradeResult.__new__(TradeResult)

        result._handle_error(outcomes_df)

    def test_raises_error_when_long_outcome_has_invalid_value(
        self,
        outcomes_df
    ):
        """Verify that long outcomes containing values outside binary outcomes are rejected."""

        outcomes_df.loc[0, "long_outcome"] = 2

        result = TradeResult.__new__(TradeResult)

        with pytest.raises(Exception):
            result._handle_error(outcomes_df)

    def test_raises_error_when_short_outcome_has_invalid_value(
        self,
        outcomes_df
    ):
        """Verify that short outcomes containing values outside binary outcomes are rejected."""

        outcomes_df.loc[0, "short_outcome"] = 2

        result = TradeResult.__new__(TradeResult)

        with pytest.raises(Exception):
            result._handle_error(outcomes_df)

    def test_raises_error_when_long_outcome_contains_only_zeroes(
        self,
        outcomes_df
    ):
        """Verify that long outcomes without any wins fail binary validation."""

        outcomes_df["long_outcome"] = [0, 0, 0, 0]

        result = TradeResult.__new__(TradeResult)

        with pytest.raises(Exception):
            result._handle_error(outcomes_df)

    def test_raises_error_when_short_outcome_contains_only_zeroes(
        self,
        outcomes_df
    ):
        """Verify that short outcomes without any wins fail binary validation."""

        outcomes_df["short_outcome"] = [0, 0, 0, 0]

        result = TradeResult.__new__(TradeResult)

        with pytest.raises(Exception):
            result._handle_error(outcomes_df)


# -------------------------------------------
# Testing get_long_winrate()                 |
# -------------------------------------------

class TestGetLongWinrate:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def signals_df(self):
        """Provide three long trade signals."""

        return pd.DataFrame({
            "long_signal": [1, 1, 1, 0],
            "short_signal": [1, 1, 0, 1]
        })

    @pytest.fixture
    def outcomes_df(self):
        """Provide two winning long trades out of four candles."""

        return pd.DataFrame({
            "long_outcome": [1, 0, 1, 0],
            "short_outcome": [0, 1, 1, 0]
        })

    @pytest.fixture
    def params(self):
        """Provide sample strategy parameters."""

        return {"fast_sma": 3}

    @pytest.fixture
    def trade_result(self, signals_df, outcomes_df, params):
        """Create a TradeResult instance for testing long win rate."""

        return TradeResult(signals_df, outcomes_df, params)

    # -------------------------------------------
    # Testing get_long_winrate()                 |
    # -------------------------------------------

    def test_returns_float(self, trade_result):
        """Verify that get_long_winrate returns a floating-point value."""

        result = trade_result.get_long_winrate()

        assert isinstance(result, float)

    def test_returns_correct_winrate(self, trade_result):
        """Verify that long win rate is calculated using long wins divided by long trades."""

        result = trade_result.get_long_winrate()

        assert result == pytest.approx((2 / 3) * 100)


# -------------------------------------------
# Testing get_params_values()                |
# -------------------------------------------

class TestGetParamsValues:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def signals_df(self):
        """Provide sample long and short signals."""

        return pd.DataFrame({
            "long_signal": [1, 1, 1, 0],
            "short_signal": [1, 1, 0, 1]
        })

    @pytest.fixture
    def outcomes_df(self):
        """Provide valid long and short outcomes."""

        return pd.DataFrame({
            "long_outcome": [1, 0, 1, 0],
            "short_outcome": [0, 1, 1, 0]
        })

    @pytest.fixture
    def params(self):
        """Provide strategy parameters to retrieve."""

        return {
            "fast_sma": 3,
            "slow_sma": 9,
            "atr_period": 3
        }

    @pytest.fixture
    def trade_result(self, signals_df, outcomes_df, params):
        """Create a TradeResult instance containing strategy parameters."""

        return TradeResult(signals_df, outcomes_df, params)

    # -------------------------------------------
    # Testing get_params_values()                |
    # -------------------------------------------

    def test_returns_dictionary(self, trade_result):
        """Verify that get_params_values returns a dictionary."""

        result = trade_result.get_params_values()

        assert isinstance(result, dict)

    def test_returns_correct_params(self, trade_result, params):
        """Verify that get_params_values returns the originally supplied parameters."""

        result = trade_result.get_params_values()

        assert result == params


# -------------------------------------------
# Testing get_short_winrate()                |
# -------------------------------------------

class TestGetShortWinrate:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def signals_df(self):
        """Provide three short trade signals."""

        return pd.DataFrame({
            "long_signal": [1, 1, 1, 0],
            "short_signal": [1, 1, 0, 1]
        })

    @pytest.fixture
    def outcomes_df(self):
        """Provide two winning short trades out of four candles."""

        return pd.DataFrame({
            "long_outcome": [1, 0, 1, 0],
            "short_outcome": [0, 1, 1, 0]
        })

    @pytest.fixture
    def params(self):
        """Provide sample strategy parameters."""

        return {"fast_sma": 3}

    @pytest.fixture
    def trade_result(self, signals_df, outcomes_df, params):
        """Create a TradeResult instance for testing short win rate."""

        return TradeResult(signals_df, outcomes_df, params)

    # -------------------------------------------
    # Testing get_short_winrate()                |
    # -------------------------------------------

    def test_returns_float(self, trade_result):
        """Verify that get_short_winrate returns a floating-point value."""

        result = trade_result.get_short_winrate()

        assert isinstance(result, float)

    def test_returns_correct_winrate(self, trade_result):
        """Verify that short win rate is calculated using short wins divided by short trades."""

        result = trade_result.get_short_winrate()

        assert result == pytest.approx((2 / 3) * 100)


# -------------------------------------------
# Testing get_winrate()                      |
# -------------------------------------------

class TestGetWinrate:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def signals_df(self):
        """Provide three long and three short trade signals."""

        return pd.DataFrame({
            "long_signal": [1, 1, 1, 0],
            "short_signal": [1, 1, 0, 1]
        })

    @pytest.fixture
    def outcomes_df(self):
        """Provide two winning long trades and two winning short trades."""

        return pd.DataFrame({
            "long_outcome": [1, 0, 1, 0],
            "short_outcome": [0, 1, 1, 0]
        })

    @pytest.fixture
    def params(self):
        """Provide sample strategy parameters."""

        return {"fast_sma": 3}

    @pytest.fixture
    def trade_result(self, signals_df, outcomes_df, params):
        """Create a TradeResult instance for testing overall win rate."""

        return TradeResult(signals_df, outcomes_df, params)

    # -------------------------------------------
    # Testing get_winrate()                      |
    # -------------------------------------------

    def test_returns_float(self, trade_result):
        """Verify that get_winrate returns a floating-point value."""

        result = trade_result.get_winrate()

        assert isinstance(result, float)

    def test_returns_correct_overall_winrate(self, trade_result):
        """Verify that overall win rate combines long and short wins and trades."""

        result = trade_result.get_winrate()

        expected = ((2 + 2) / (3 + 3)) * 100

        assert result == pytest.approx(expected)

    def test_overall_winrate_is_not_sum_of_individual_winrates(
        self,
        trade_result
    ):
        """Verify that overall win rate is calculated from total wins and total trades."""

        result = trade_result.get_winrate()

        individual_winrates = (
            trade_result.get_long_winrate()
            + trade_result.get_short_winrate()
        )

        assert result != individual_winrates
