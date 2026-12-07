import numpy as np
import pandas as pd
import pytest
import talib

from ..utils import IndicatorApplier


@pytest.fixture
def candles_df():
    """
    Provides a sample forex candles DataFrame for testing
    indicator calculations.
    """
    return pd.DataFrame({
        "open":  [1.1000, 1.1010, 1.1020, 1.1015, 1.1030,
                  1.1040, 1.1025, 1.1050, 1.1060, 1.1045,
                  1.1070, 1.1080, 1.1065, 1.1090, 1.1100],
        "high":  [1.1020, 1.1030, 1.1040, 1.1030, 1.1050,
                  1.1060, 1.1040, 1.1070, 1.1080, 1.1060,
                  1.1090, 1.1100, 1.1080, 1.1110, 1.1120],
        "low":   [1.0990, 1.1000, 1.1010, 1.1000, 1.1020,
                  1.1030, 1.1010, 1.1040, 1.1050, 1.1030,
                  1.1060, 1.1070, 1.1050, 1.1080, 1.1090],
        "close": [1.1010, 1.1020, 1.1030, 1.1020, 1.1040,
                  1.1050, 1.1020, 1.1060, 1.1070, 1.1040,
                  1.1080, 1.1090, 1.1060, 1.1100, 1.1110],
        "volume": [100, 120, 110, 130, 150,
                   140, 160, 180, 170, 190,
                   200, 210, 220, 230, 240]
    })


def test_add_atr_returns_indicator_applier(candles_df):
    """
    Tests whether add_atr returns the IndicatorApplier instance
    to support method chaining.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_atr(period=3)

    assert result is applier


def test_add_atr_adds_correct_indicator(candles_df):
    """
    Tests whether add_atr correctly calculates and adds
    the ATR indicator to the candles DataFrame.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_atr(period=3).get_data()

    expected = talib.ATR(
        candles_df["high"].to_numpy(),
        candles_df["low"].to_numpy(),
        candles_df["close"].to_numpy(),
        timeperiod=3
    )

    np.testing.assert_allclose(
        result["atr"].to_numpy(),
        expected,
        equal_nan=True
    )


def test_add_atr_uses_custom_name(candles_df):
    """
    Tests whether add_atr correctly uses a custom column name
    when adding the ATR indicator.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_atr(period=3, name="custom_atr").get_data()

    assert "custom_atr" in result.columns
    assert "atr" not in result.columns


def test_add_atr_log_return_returns_indicator_applier(candles_df):
    """
    Tests whether add_atr_log_return returns the IndicatorApplier
    instance to support method chaining.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_atr_log_return(period=3, lag=1)

    assert result is applier


def test_add_atr_log_return_adds_correct_indicator(candles_df):
    """
    Tests whether add_atr_log_return correctly calculates and adds
    the logarithmic return of the ATR indicator.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_atr_log_return(period=3, lag=1).get_data()

    atr = pd.Series(
        talib.ATR(
            candles_df["high"].to_numpy(),
            candles_df["low"].to_numpy(),
            candles_df["close"].to_numpy(),
            timeperiod=3
        )
    )

    expected = np.log(atr / atr.shift(1))

    np.testing.assert_allclose(
        result["atr_log_return"].to_numpy(),
        expected.to_numpy(),
        equal_nan=True
    )


def test_add_atr_log_return_uses_custom_name(candles_df):
    """
    Tests whether add_atr_log_return correctly uses a custom
    column name when adding the ATR logarithmic return.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_atr_log_return(
        period=3,
        lag=1,
        name="custom_atr_log_return"
    ).get_data()

    assert "custom_atr_log_return" in result.columns
    assert "atr_log_return" not in result.columns


def test_add_sma_returns_indicator_applier(candles_df):
    """
    Tests whether add_sma returns the IndicatorApplier instance
    to support method chaining.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_sma(period=3)

    assert result is applier


def test_add_sma_adds_correct_indicator(candles_df):
    """
    Tests whether add_sma correctly calculates and adds
    the SMA indicator to the candles DataFrame.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_sma(period=3).get_data()

    expected = talib.SMA(
        candles_df["close"].to_numpy(),
        timeperiod=3
    )

    np.testing.assert_allclose(
        result["sma"].to_numpy(),
        expected,
        equal_nan=True
    )


def test_add_sma_uses_custom_name(candles_df):
    """
    Tests whether add_sma correctly uses a custom column name
    when adding the SMA indicator.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.add_sma(period=3, name="custom_sma").get_data()

    assert "custom_sma" in result.columns
    assert "sma" not in result.columns


def test_get_data_returns_pandas_dataframe(candles_df):
    """
    Tests whether get_data returns a pandas DataFrame.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.get_data()

    assert isinstance(result, pd.DataFrame)


def test_get_real_data_returns_original_dataframe(candles_df):
    """
    Tests whether get_data returns the same DataFrame instance
    passed to the IndicatorApplier constructor.
    """
    applier = IndicatorApplier(candles_df)

    result = applier.get_real_data(False)

    assert result is candles_df


def test_indicator_methods_support_method_chaining(candles_df):
    """
    Tests whether multiple indicator methods can be chained
    and correctly add their respective columns.
    """
    result = (
        IndicatorApplier(candles_df)
        .add_atr(period=3)
        .add_atr_log_return(period=3, lag=1)
        .add_sma(period=3)
        .get_data()
    )

    assert "atr" in result.columns
    assert "atr_log_return" in result.columns
    assert "sma" in result.columns
