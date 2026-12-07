import pandas as pd
import pytest

from ..signal_creators import SMACrossOver_V0


class TestMakeSignals:
    """
    Test suite for SMACrossOver_V0.make_signals().
    """

    @pytest.fixture
    def signal_creator(self):
        """
        Provide an instance of SMACrossOver_V0.
        """
        return SMACrossOver_V0()

    @pytest.fixture
    def candles_df(self):
        """
        Provide a dataset containing valid bullish and bearish
        crossover sequences and invalid signal conditions.
        """
        return pd.DataFrame({
            "time": pd.date_range(
                start="2026-01-01",
                periods=10,
                freq="15min"
            ),
            "close": [
                1.1000,
                1.1000,
                1.1020,
                1.1000,
                1.1000,
                1.0980,
                1.1020,
                1.1020,
                1.1020,
                1.1020
            ],
            "fast_sma": [
                1.0990,
                1.1000,
                1.1010,
                1.1010,
                1.1000,
                1.0990,
                1.1010,
                1.1010,
                1.1010,
                1.1010
            ],
            "slow_sma": [
                1.1000,
                1.1000,
                1.1000,
                1.1000,
                1.1000,
                1.1000,
                1.1000,
                1.1000,
                1.1000,
                1.1000
            ],
            "atr": [
                0.0003,
                0.0003,
                0.0003,
                0.0003,
                0.0003,
                0.0003,
                0.0002,
                0.0003,
                0.0003,
                0.0003
            ],
            "atr_log_return": [
                0.10,
                0.10,
                0.10,
                0.10,
                0.10,
                0.10,
                0.10,
                0.20,
                0.10,
                0.10
            ]
        })

    def test_bullish_crossover(self, signal_creator, candles_df):
        """
        Verify that a valid bullish crossover generates a long signal.
        """
        result = signal_creator.make_signals(candles_df)

        assert result.loc[2, "long_signal"] == 1
        assert result.loc[2, "short_signal"] == 0

    def test_bearish_crossover(self, signal_creator, candles_df):
        """
        Verify that a valid bearish crossover generates a short signal.
        """
        result = signal_creator.make_signals(candles_df)

        assert result.loc[5, "long_signal"] == 0
        assert result.loc[5, "short_signal"] == 1

    def test_first_two_rows_generate_no_signal(
        self, signal_creator, candles_df
    ):
        """
        Verify that the first two rows cannot generate signals because
        two previous candles are required.
        """
        result = signal_creator.make_signals(candles_df)

        assert result.loc[0, ["long_signal", "short_signal"]].tolist() == [0, 0]
        assert result.loc[1, ["long_signal", "short_signal"]].tolist() == [0, 0]

    def test_continuing_trend_generates_no_signal(
        self, signal_creator, candles_df
    ):
        """
        Verify that an ongoing trend does not generate another signal
        without satisfying the required three-candle sequence.
        """
        result = signal_creator.make_signals(candles_df)

        assert result.loc[3, "long_signal"] == 0
        assert result.loc[3, "short_signal"] == 0

    def test_previous_candle_equal_sma_generates_bullish_signal(
        self, signal_creator, candles_df
    ):
        """
        Verify that equality between the previous fast and slow SMA
        values is accepted in a bullish crossover.
        """
        result = signal_creator.make_signals(candles_df)

        assert result.loc[2, "long_signal"] == 1

    def test_atr_below_threshold_rejects_crossover(
        self, signal_creator, candles_df
    ):
        """
        Verify that a valid crossover is rejected when ATR is below
        0.0003.
        """
        candles_df.loc[6, "fast_sma"] = 1.1010
        candles_df.loc[6, "slow_sma"] = 1.1000
        candles_df.loc[6, "close"] = 1.1020

        result = signal_creator.make_signals(candles_df)

        assert result.loc[6, "long_signal"] == 0
        assert result.loc[6, "short_signal"] == 0

    def test_atr_log_return_equal_to_threshold_rejects_crossover(
        self, signal_creator, candles_df
    ):
        """
        Verify that an ATR log return equal to 0.20 is rejected.
        """
        candles_df.loc[7, "fast_sma"] = 1.1010
        candles_df.loc[7, "slow_sma"] = 1.1000
        candles_df.loc[7, "close"] = 1.1020

        result = signal_creator.make_signals(candles_df)

        assert result.loc[7, "long_signal"] == 0
        assert result.loc[7, "short_signal"] == 0

    def test_atr_equal_to_threshold_is_accepted(
        self, signal_creator, candles_df
    ):
        """
        Verify that ATR equal to 0.0003 is accepted when all
        crossover conditions are satisfied.
        """
        copy_candles = candles_df.copy()

        # Two previous candles establish the bullish crossover.
        copy_candles.loc[4, "fast_sma"] = 1.0990
        copy_candles.loc[4, "slow_sma"] = 1.1000

        copy_candles.loc[5, "fast_sma"] = 1.1000
        copy_candles.loc[5, "slow_sma"] = 1.1000

        # Current candle.
        copy_candles.loc[6, "fast_sma"] = 1.1010
        copy_candles.loc[6, "slow_sma"] = 1.1000
        copy_candles.loc[6, "close"] = 1.1020
        copy_candles.loc[6, "atr"] = 0.0003
        copy_candles.loc[6, "atr_log_return"] = 0.10

        result = signal_creator.make_signals(copy_candles)

        assert result.loc[6, "long_signal"] == 1
        assert result.loc[6, "short_signal"] == 0

    def test_close_equal_to_fast_sma_rejects_bullish_signal(
        self, signal_creator, candles_df
    ):
        """
        Verify that a close equal to the fast SMA does not generate
        a bullish signal.
        """
        candles_df.loc[2, "close"] = candles_df.loc[2, "fast_sma"]

        result = signal_creator.make_signals(candles_df)

        assert result.loc[2, "long_signal"] == 0

    def test_close_equal_to_fast_sma_rejects_bearish_signal(
        self, signal_creator, candles_df
    ):
        """
        Verify that a close equal to the fast SMA does not generate
        a bearish signal.
        """
        candles_df.loc[5, "close"] = candles_df.loc[5, "fast_sma"]

        result = signal_creator.make_signals(candles_df)

        assert result.loc[5, "short_signal"] == 0

    def test_original_dataframe_remains_unchanged(
        self, signal_creator, candles_df
    ):
        """
        Verify that generating signals does not modify the original
        candles DataFrame.
        """
        original_df = candles_df.copy(deep=True)

        signal_creator.make_signals(candles_df)

        pd.testing.assert_frame_equal(candles_df, original_df)

    def test_returned_dataframe_contains_expected_columns(
        self, signal_creator, candles_df
    ):
        """
        Verify that the returned DataFrame contains the expected columns.
        """
        result = signal_creator.make_signals(candles_df)

        assert result.columns.tolist() == [
            "time",
            "long_signal",
            "short_signal"
        ]

    def test_returned_dataframe_preserves_original_index(
        self, signal_creator, candles_df
    ):
        """
        Verify that the returned DataFrame preserves the original index.
        """
        candles_df.index = range(10, 20)

        result = signal_creator.make_signals(candles_df)

        assert result.index.tolist() == list(range(10, 20))
