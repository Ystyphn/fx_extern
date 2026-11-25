import pandas as pd
import pytest

from ..signal_creators import SMACrossOver_V0


class TestSMACrossOver_V0:

    @pytest.fixture
    def dataset(self):
        """
        Provides a sample dataset containing candles and precomputed
        indicators for testing the SMA crossover signal generation.
        """
        return pd.DataFrame({
            "time": pd.date_range(
                start="2026-01-01",
                periods=8,
                freq="15min"
            ),
            "open": [1.1010] * 8,
            "high": [1.1020] * 8,
            "low": [1.1000] * 8,
            "close": [
                1.1050,  # Bullish
                1.0950,  # Bearish
                1.1050,  # Fast SMA below slow SMA
                1.0950,  # Fast SMA above slow SMA
                1.1050,  # ATR log return exceeds threshold
                1.1050,  # ATR below threshold
                1.1050,  # Valid bullish
                1.0950   # Valid bearish
            ],
            "fast_sma": [
                1.1030,
                1.0970,
                1.0970,
                1.1030,
                1.1030,
                1.1030,
                1.1030,
                1.0970
            ],
            "slow_sma": [
                1.1020,
                1.0980,
                1.0980,
                1.1020,
                1.1020,
                1.1020,
                1.1020,
                1.0980
            ],
            "atr": [
                0.0005,
                0.0005,
                0.0005,
                0.0005,
                0.0005,
                0.0002,
                0.0005,
                0.0005
            ],
            "atr_log_return": [
                0.10,
                0.10,
                0.10,
                0.10,
                0.25,
                0.10,
                0.10,
                0.10
            ]
        })

    def test_returns_pandas_dataframe(self, dataset):
        """
        Tests whether make_signals returns a pandas DataFrame.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        assert isinstance(result, pd.DataFrame)

    def test_returns_correct_columns(self, dataset):
        """
        Tests whether make_signals returns a DataFrame containing
        the expected time, long_signal, and short_signal columns.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        expected_columns = [
            "time",
            "long_signal",
            "short_signal"
        ]

        assert list(result.columns) == expected_columns

    def test_returns_correct_number_of_rows(self, dataset):
        """
        Tests whether make_signals preserves the number of rows
        from the original dataset.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        assert len(result) == len(dataset)

    def test_preserves_original_index(self, dataset):
        """
        Tests whether make_signals preserves the original DataFrame
        index when generating the signals.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        pd.testing.assert_index_equal(result.index, dataset.index)

    def test_preserves_time_column(self, dataset):
        """
        Tests whether make_signals correctly preserves the time
        column from the original dataset.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        pd.testing.assert_series_equal(
            result["time"],
            dataset["time"],
            check_names=False
        )

    def test_returns_only_binary_signals(self, dataset):
        """
        Tests whether long_signal and short_signal contain only
        binary values (0 or 1).
        """
        result = SMACrossOver_V0(dataset).make_signals()

        for column in ["long_signal", "short_signal"]:
            assert result[column].isin([0, 1]).all()

    def test_generates_correct_bullish_signals(self, dataset):
        """
        Tests whether a long signal is generated when all bullish
        trading conditions are satisfied.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[0, "long_signal"] == 1
        assert result.loc[0, "short_signal"] == 0

    def test_generates_correct_bearish_signals(self, dataset):
        """
        Tests whether a short signal is generated when all bearish
        trading conditions are satisfied.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[1, "long_signal"] == 0
        assert result.loc[1, "short_signal"] == 1

    def test_rejects_invalid_sma_relationship(self, dataset):
        """
        Tests whether signals are rejected when the fast SMA and
        slow SMA do not satisfy the required directional relationship.
        """
        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[2, "long_signal"] == 0
        assert result.loc[2, "short_signal"] == 0

        assert result.loc[3, "long_signal"] == 0
        assert result.loc[3, "short_signal"] == 0

    def test_rejects_invalid_candle_position(self, dataset):
        """
        Tests whether signals are rejected when the candle close
        is not above the fast SMA for bullish conditions or below
        the fast SMA for bearish conditions.
        """
        dataset.loc[6, "close"] = dataset.loc[6, "fast_sma"]
        dataset.loc[7, "close"] = dataset.loc[7, "fast_sma"]

        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[6, "long_signal"] == 0
        assert result.loc[7, "short_signal"] == 0

    def test_rejects_excessive_atr_log_return(self, dataset):
        """
        Tests whether signals are rejected when ATR log return
        is greater than or equal to the accepted threshold of 0.20.
        """
        dataset.loc[6, "atr_log_return"] = 0.20
        dataset.loc[7, "atr_log_return"] = 0.20

        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[6, "long_signal"] == 0
        assert result.loc[7, "short_signal"] == 0

    def test_rejects_insufficient_atr(self, dataset):
        """
        Tests whether signals are rejected when ATR is below
        the minimum accepted threshold of 0.0003.
        """
        dataset.loc[6, "atr"] = 0.00029
        dataset.loc[7, "atr"] = 0.00029

        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[6, "long_signal"] == 0
        assert result.loc[7, "short_signal"] == 0

    def test_accepts_atr_equal_to_threshold(self, dataset):
        """
        Tests whether signals are accepted when ATR is exactly
        equal to the minimum threshold of 0.0003.
        """
        dataset.loc[6, "atr"] = 0.0003
        dataset.loc[7, "atr"] = 0.0003

        result = SMACrossOver_V0(dataset).make_signals()

        assert result.loc[6, "long_signal"] == 1
        assert result.loc[7, "short_signal"] == 1

    def test_does_not_modify_original_dataset_when_deep_copy_enabled(
        self, dataset
    ):
        """
        Tests whether enabling deep_copy prevents modifications
        to the original dataset when working with the class.
        """
        original_dataset = dataset.copy(deep=True)

        instance = SMACrossOver_V0(dataset, deep_copy=True)

        instance.dataset["test_column"] = 1

        pd.testing.assert_frame_equal(dataset, original_dataset)

    def test_modifies_original_dataset_when_deep_copy_disabled(self, dataset):
        """
        Tests whether disabling deep_copy allows the instance
        to share the original dataset's underlying data.
        """
        instance = SMACrossOver_V0(dataset, deep_copy=False)

        assert instance.dataset is not dataset

        # Both DataFrames initially share underlying data.
        assert (
            instance.dataset["close"].to_numpy().base
            is dataset["close"].to_numpy().base
        )
