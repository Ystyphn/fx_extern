import pandas as pd
import pytest

from typing import Tuple

from ..parameter_optimizers import ParameterOptimizer
from .. import trade_simulator as ts


# -------------------------------------------
# Concrete ParameterOptimizer                |
# -------------------------------------------

class ConcreteParameterOptimizer(ParameterOptimizer):
    """Implement abstract methods to make ParameterOptimizer instantiable."""

    def _initialize_entry_maker(self):
        pass

    def _initialize_signal_creator(self):
        pass

    def add_indicators(self, **kwargs) -> pd.DataFrame:
        ...

    def create_signals(self, dataframe: pd.DataFrame):
        pass

    def make_entry(
        self,
        entry_price: float,
        **kwargs
    ) -> Tuple[float, float, float]:
        """Provide predictable SL and TP levels."""

        distance = 0.0010
        trade_type = kwargs.get(
            "trade_type",
            ts.TrendType.RANGING
        )

        if trade_type == ts.TrendType.BULLISH:
            stop_loss = entry_price - distance
            take_profit = entry_price + distance

        else:
            stop_loss = entry_price + distance
            take_profit = entry_price - distance

        return entry_price, stop_loss, take_profit

    def optimize(
        self,
        candles_df: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        ...


# -------------------------------------------
# Testing create_window()                    |
# -------------------------------------------

class TestParameterOptimizerCreateWindow:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def candles_df(self):
        """Provide six candles for testing window creation."""

        return pd.DataFrame({
            "time": pd.date_range(
                start="2026-01-01",
                periods=6,
                freq="15min"
            ),
            "open": [1.1000, 1.1010, 1.1020, 1.1030, 1.1040, 1.1050],
            "high": [1.1020, 1.1030, 1.1040, 1.1050, 1.1060, 1.1070],
            "low":  [1.0990, 1.1000, 1.1010, 1.1020, 1.1030, 1.1040],
            "close": [1.1010, 1.1020, 1.1030, 1.1040, 1.1050, 1.1060]
        })

    @pytest.fixture
    def optimizer(self, candles_df):
        """Provide a concrete ParameterOptimizer instance."""

        return ConcreteParameterOptimizer(candles_df)

    # -------------------------------------------
    # Testing create_window()                    |
    # -------------------------------------------

    def test_returns_dataframe(self, optimizer, candles_df):
        """Verify that create_window returns a DataFrame."""

        result = optimizer.create_window(
            candles_df,
            index=1,
            trade_duration=3
        )

        assert isinstance(result, pd.DataFrame)

    def test_returns_correct_number_of_candles(self, optimizer, candles_df):
        """Verify that the window contains exactly trade_duration candles."""

        result = optimizer.create_window(
            candles_df,
            index=1,
            trade_duration=3
        )

        assert len(result) == 3

    def test_includes_entry_candle(self, optimizer, candles_df):
        """Verify that the window starts with the entry candle."""

        result = optimizer.create_window(
            candles_df,
            index=1,
            trade_duration=3
        )

        assert result.iloc[0].equals(candles_df.iloc[1])

    def test_returns_consecutive_candles(self, optimizer, candles_df):
        """Verify that the window contains consecutive candles from the entry index."""

        result = optimizer.create_window(
            candles_df,
            index=1,
            trade_duration=3
        )

        expected = candles_df.iloc[1:4]

        pd.testing.assert_frame_equal(result, expected)

    def test_returns_empty_dataframe_when_window_exceeds_dataset(
        self,
        optimizer,
        candles_df
    ):
        """Verify that an incomplete window is rejected."""

        result = optimizer.create_window(
            candles_df,
            index=4,
            trade_duration=3
        )

        assert result.empty

    def test_returns_empty_dataframe_when_window_ends_after_last_candle(
        self,
        optimizer,
        candles_df
    ):
        """Verify that a window cannot extend beyond the final candle."""

        result = optimizer.create_window(
            candles_df,
            index=5,
            trade_duration=2
        )

        assert result.empty

    def test_window_ending_at_last_candle_is_valid(
        self,
        optimizer,
        candles_df
    ):
        """Verify that a window ending exactly at the final candle is valid."""

        result = optimizer.create_window(
            candles_df,
            index=3,
            trade_duration=3
        )

        expected = candles_df.iloc[3:6]

        pd.testing.assert_frame_equal(result, expected)


# -------------------------------------------
# Testing evaluate_bullish()                 |
# -------------------------------------------

class TestParameterOptimizerEvaluateBullish:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def candles_df(self):
        """Create 25 candles containing bullish win and loss scenarios."""

        data = []

        # Create 25 neutral candles.
        for index in range(25):
            data.append({
                "time": index,
                "open": 1.1000,
                "high": 1.1002,
                "low": 1.0998,
                "close": 1.1000
            })

        # ---------------------------------------
        # Trade 1: Take-profit hit                |
        # ---------------------------------------
        # Entry index: 1
        # Window: 1, 2, 3, 4
        data[2]["high"] = 1.1015

        # ---------------------------------------
        # Trade 2: Stop-loss hit                  |
        # ---------------------------------------
        # Entry index: 6
        # Window: 6, 7, 8, 9
        data[7]["low"] = 1.0985

        # ---------------------------------------
        # Trade 3: Threshold reached              |
        # ---------------------------------------
        # Entry index: 11
        # Window: 11, 12, 13, 14
        # No SL or TP hit. Final close reaches threshold.
        data[14]["close"] = 1.1012
        data[14]["high"] = 1.1012

        # ---------------------------------------
        # Trade 4: Threshold not reached          |
        # ---------------------------------------
        # Entry index: 16
        # Window: 16, 17, 18, 19
        # No SL or TP hit. Final close fails the threshold.
        data[19]["close"] = 1.1005

        return pd.DataFrame(data)

    @pytest.fixture
    def signals_df(self, candles_df):
        """Create matching long and short signals for future reuse."""

        signals = pd.DataFrame({
            "long_signal": [0] * len(candles_df),
            "short_signal": [0] * len(candles_df)
        })

        # Bullish entry signals.
        signals.loc[[1, 6, 11, 16, 22], "long_signal"] = 1

        # Bearish entry signals.
        signals.loc[[3, 8, 13, 18, 23], "short_signal"] = 1

        return signals

    @pytest.fixture
    def optimizer(self, candles_df):
        """Create an optimizer using the real SignalEvaluator."""

        return ConcreteParameterOptimizer(candles_df)

    # -------------------------------------------
    # Testing evaluate_bullish()                 |
    # -------------------------------------------

    def test_returns_integer(
        self,
        optimizer,
        candles_df
    ):
        """Verify that evaluate_bullish returns an integer."""

        index = 1
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bullish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert isinstance(result, int)

    def test_returns_one_when_take_profit_is_hit(
        self,
        optimizer,
        candles_df
    ):
        """Verify that a bullish trade wins when take-profit is reached."""

        index = 1
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bullish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 1

    def test_returns_zero_when_stop_loss_is_hit(
        self,
        optimizer,
        candles_df
    ):
        """Verify that a bullish trade loses when stop-loss is reached."""

        index = 6
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bullish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 0

    def test_returns_one_when_exit_threshold_is_reached(
        self,
        optimizer,
        candles_df
    ):
        """Verify that the final close can produce a winning outcome."""

        index = 11
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bullish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 1

    def test_returns_zero_when_exit_threshold_is_not_reached(
        self,
        optimizer,
        candles_df
    ):
        """Verify that the final close can produce a losing outcome."""

        index = 16
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bullish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 0

    def test_returns_zero_when_trade_window_is_empty(
        self,
        optimizer,
        candles_df
    ):
        """Verify that an entry without a complete window returns zero."""

        index = 22
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bullish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 0

    def test_raises_error_when_index_parameter_not_provided(
        self,
        optimizer,
        candles_df
    ):
        """Verify that evaluate_bullish raises KeyError when index is omitted."""

        candle = candles_df.loc[3]

        with pytest.raises(KeyError):
            optimizer.evaluate_bullish(
                candles_df,
                candle,
                trade_duration=4
            )


# -------------------------------------------
# Testing evaluate_bearish()                 |
# -------------------------------------------

class TestParameterOptimizerEvaluateBearish:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def candles_df(self):
        """Create 25 candles containing bearish win and loss scenarios."""

        data = []

        # Create 25 neutral candles.
        for index in range(25):
            data.append({
                "time": index,
                "open": 1.1000,
                "high": 1.1002,
                "low": 1.0998,
                "close": 1.1000
            })

        # ---------------------------------------
        # Trade 1: Take-profit hit                |
        # ---------------------------------------
        # Entry index: 1
        # Window: 1, 2, 3, 4
        data[2]["low"] = 1.0985

        # ---------------------------------------
        # Trade 2: Stop-loss hit                  |
        # ---------------------------------------
        # Entry index: 6
        # Window: 6, 7, 8, 9
        data[7]["high"] = 1.1015

        # ---------------------------------------
        # Trade 3: Final close reaches target     |
        # ---------------------------------------
        # Entry index: 11
        # Window: 11, 12, 13, 14
        data[14]["close"] = 1.0988
        data[14]["low"] = 1.0988

        # ---------------------------------------
        # Trade 4: Final close misses target      |
        # ---------------------------------------
        # Entry index: 16
        # Window: 16, 17, 18, 19
        data[19]["close"] = 1.0995
        data[19]["low"] = 1.0995

        return pd.DataFrame(data)

    @pytest.fixture
    def signals_df(self, candles_df):
        """Create matching long and short signals for future reuse."""

        signals = pd.DataFrame({
            "long_signal": [0] * len(candles_df),
            "short_signal": [0] * len(candles_df)
        })

        # Bullish entry signals.
        signals.loc[[1, 6, 11, 16, 22], "long_signal"] = 1

        # Bearish entry signals.
        signals.loc[[3, 8, 13, 18, 23], "short_signal"] = 1

        return signals

    @pytest.fixture
    def optimizer(self, candles_df):
        """Create an optimizer using the real SignalEvaluator."""

        return ConcreteParameterOptimizer(candles_df)

    # -------------------------------------------
    # Testing evaluate_bearish()                 |
    # -------------------------------------------

    def test_returns_integer(
        self,
        optimizer,
        candles_df
    ):
        """Verify that evaluate_bearish returns an integer."""

        index = 1
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bearish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert isinstance(result, int)

    def test_returns_one_when_take_profit_is_hit(
        self,
        optimizer,
        candles_df
    ):
        """Verify that a bearish trade wins when take-profit is reached."""

        index = 1
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bearish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 1

    def test_returns_zero_when_stop_loss_is_hit(
        self,
        optimizer,
        candles_df
    ):
        """Verify that a bearish trade loses when stop-loss is reached."""

        index = 6
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bearish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 0

    def test_returns_one_when_exit_threshold_is_reached(
        self,
        optimizer,
        candles_df
    ):
        """Verify that the final close can produce a winning outcome."""

        index = 11
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bearish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 1

    def test_returns_zero_when_exit_threshold_is_not_reached(
        self,
        optimizer,
        candles_df
    ):
        """Verify that the final close can produce a losing outcome."""

        index = 16
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bearish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 0

    def test_returns_zero_when_trade_window_is_empty(
        self,
        optimizer,
        candles_df
    ):
        """Verify that an entry without a complete window returns zero."""

        index = 22
        entry_candle = candles_df.loc[index]

        result = optimizer.evaluate_bearish(
            candles_df,
            entry_candle,
            trade_duration=4,
            index=index
        )

        assert result == 0

    def test_raises_error_when_index_parameter_not_provided(
        self,
        optimizer,
        candles_df
    ):
        """Verify that evaluate_bearish raises KeyError when index is omitted."""

        candle = candles_df.loc[3]

        with pytest.raises(KeyError):
            optimizer.evaluate_bearish(
                candles_df,
                candle,
                trade_duration=4
            )


# -------------------------------------------
# Testing evaluate_signals()                 |
# -------------------------------------------

class TestBaseParameterOptimizerEvaluateSignals:

    # -------------------------------------------
    # Fixtures                                   |
    # -------------------------------------------

    @pytest.fixture
    def candles_df(self):
        """Create 25 candles containing bullish and bearish scenarios."""

        data = []

        # Create 25 neutral candles.
        for index in range(25):
            data.append({
                "time": index,
                "open": 1.1000,
                "high": 1.1002,
                "low": 1.0998,
                "close": 1.1000
            })

        # ---------------------------------------
        # Bullish scenarios                       |
        # ---------------------------------------

        # Trade 1: Take-profit hit.
        data[1]["high"] = 1.1015

        # Trade 2: Stop-loss hit.
        data[6]["low"] = 1.0985

        # Trade 3: Take-profit hit.
        data[11]["high"] = 1.1015

        # Trade 4: Stop-loss hit.
        data[16]["low"] = 1.0985

        # ---------------------------------------
        # Bearish scenarios                       |
        # ---------------------------------------

        # Trade 1: Take-profit hit.
        data[3]["low"] = 1.0985

        # Trade 2: Stop-loss hit.
        data[8]["high"] = 1.1015

        # Trade 3: Take-profit hit.
        data[13]["low"] = 1.0985

        # Trade 4: Stop-loss hit.
        data[18]["high"] = 1.1015

        return pd.DataFrame(data)

    @pytest.fixture
    def signals_df(self, candles_df):
        """Create matching long and short signals."""

        signals = pd.DataFrame({
            "long_signal": [0] * len(candles_df),
            "short_signal": [0] * len(candles_df)
        })

        # Bullish entry signals.
        signals.loc[[1, 6, 11, 16], "long_signal"] = 1

        # Bearish entry signals.
        signals.loc[[3, 8, 13, 18], "short_signal"] = 1

        return signals

    @pytest.fixture
    def optimizer(self, candles_df):
        """Create an optimizer using the real SignalEvaluator."""

        return ConcreteParameterOptimizer(candles_df)

    # -------------------------------------------
    # Testing evaluate_signals()                 |
    # -------------------------------------------

    def test_returns_dataframe(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that evaluate_signals returns a DataFrame."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert isinstance(result, pd.DataFrame)

    def test_returns_correct_columns(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that the resulting DataFrame has the expected columns."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert list(result.columns) == [
            "time",
            "long_outcome",
            "short_outcome"
        ]

    def test_returns_same_number_of_rows(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that the result has the same number of rows as candles_df."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert len(result) == len(candles_df)

    def test_preserves_candle_timestamps(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that the result preserves the original candle timestamps."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert result["time"].equals(candles_df["time"])

    def test_evaluates_bullish_signals(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that bullish signals produce the expected outcomes."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert result.loc[1, "long_outcome"] == 1
        assert result.loc[6, "long_outcome"] == 0
        assert result.loc[11, "long_outcome"] == 1
        assert result.loc[16, "long_outcome"] == 0

    def test_evaluates_bearish_signals(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that bearish signals produce the expected outcomes."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert result.loc[3, "short_outcome"] == 1
        assert result.loc[8, "short_outcome"] == 0
        assert result.loc[13, "short_outcome"] == 1
        assert result.loc[18, "short_outcome"] == 0

    def test_returns_zero_when_no_signal_exists(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that candles without signals retain zero outcomes."""

        result = optimizer.evaluate_signals(
            candles_df,
            signals_df,
            trade_duration=1
        )

        assert result.loc[0, "long_outcome"] == 0
        assert result.loc[0, "short_outcome"] == 0

        assert result.loc[1, "short_outcome"] == 0
        assert result.loc[3, "long_outcome"] == 0

    def test_raises_error_when_dataframe_lengths_differ(
        self,
        optimizer,
        candles_df,
        signals_df
    ):
        """Verify that mismatched DataFrame lengths raise an exception."""

        signals_df = signals_df.iloc[:-1]

        with pytest.raises(Exception):
            optimizer.evaluate_signals(
                candles_df,
                signals_df,
                trade_duration=1
            )
