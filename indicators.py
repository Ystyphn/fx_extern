import talib

import numpy as np
import pandas as pd


def add_indicators(
            candles_df: pd.DataFrame,
            atr_period,
            atr_log_return_lag=1,
            sma_1_period=3,
            sma_2_period=9) -> None:
    # Extract price arrays
    high = candles_df["high"].to_numpy(dtype=float)
    low = candles_df["low"].to_numpy(dtype=float)
    close = candles_df["close"].to_numpy(dtype=float)

    # Average True Range
    atr = talib.ATR(
        high,
        low,
        close,
        timeperiod=atr_period
    )

    candles_df["atr"] = atr

    # ATR log return
    candles_df["atr_log_return"] = np.log(
        candles_df["atr"] / candles_df["atr"].shift(atr_log_return_lag)
    )

    # Simple Moving Averages
    candles_df["sma_1"] = talib.SMA(
        close,
        timeperiod=sma_1_period
    )

    candles_df["sma_2"] = talib.SMA(
        close,
        timeperiod=sma_2_period
    )


def create_signals(candles_df) -> pd.DataFrame:
    signals = pd.DataFrame({
        "time": candles_df["time"].copy(),
        "long_signal": 0,
        "short_signal": 0
    }, index=candles_df.index)

    bullish = (
        (candles_df["sma_1"] > candles_df["sma_2"]) &
        (candles_df["close"] > candles_df["sma_1"]) &
        (candles_df["atr_log_return"] < 0.2) &
        (candles_df["atr"] >= 0.0003)
    )

    bearish = (
        (candles_df["sma_1"] < candles_df["sma_2"]) &
        (candles_df["close"] < candles_df["sma_1"]) &
        (candles_df["atr_log_return"] < 0.2) &
        (candles_df["atr"] >= 0.0003)
    )

    signals.loc[bullish, "long_signal"] = 1
    signals.loc[bearish, "short_signal"] = 1

    return signals
