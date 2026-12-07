import pandas as pd

from abc import ABC, abstractmethod
from .utils import IndicatorApplier


class SignalCreator(ABC):
    @abstractmethod
    def make_signals(self, candles_df: pd.DataFrame) -> pd.DataFrame:
        ...



class SMACrossOver_V0(SignalCreator):
    """
    Class that can RETURN a pandas DataFrame that contains both [candles] as well as the [signals].

    The signal condition would be the following:
        1. Only trade when there is a cross over in 2 sma (3 and 9)
        2. The the candle should be above or below the 2 sma's
        3. Only trade when the log return of atr(3) is below 0.20 (That's becase if it's above that point, 
            that means there's a sudden increase change in volatility)
        4. Only trade if the atr(3) is above or equal 0.0003.
    If all these conditions were met, the certain signal cell would be set to 1, otherwise 0.

    When [deep_copy] is set to true, the dataset which will be stored will be a deep_copy. Meaning, 
    it will not affect the original dataset. Otherwise, it would be shallow copy.
    """
    def make_signals(self, candles_df: pd.DataFrame) -> pd.DataFrame:
        """
        The following are the expected signals. Everything marked with '*' means it's necessary 
        fast_sma_period = The fast Simple Moving Average period
        slow_sma_period = The slow Simple Moving Average period
        atr_period = ATR period
        atr_log_return_threshold = ATR log return level that would be accepted to take a trade
        log_return_lag = The lag log return would be calculated
        atr_threshold = ATR value that would be accepted to take a trade
        """
        # Indicator names for dataset
        fast_sma_name =         "fast_sma"
        slow_sma_name =         "slow_sma"
        atr_name =              "atr"
        atr_log_return_name =   "atr_log_return"

        signals = pd.DataFrame({
            "time": candles_df["time"].copy(),
            "long_signal": 0,
            "short_signal": 0
        }, index=candles_df.index)

        bullish = (
            (candles_df[fast_sma_name] > candles_df[slow_sma_name]) &
            (candles_df[fast_sma_name].shift(1) >= candles_df[slow_sma_name].shift(1)) &
            (candles_df[fast_sma_name].shift(2) < candles_df[slow_sma_name].shift(2)) &
            (candles_df["close"] > candles_df[fast_sma_name]) &
            (candles_df[atr_log_return_name] < 0.2) &
            (candles_df[atr_name] >= 0.0003)
        )

        bearish = (
            (candles_df[fast_sma_name] < candles_df[slow_sma_name]) &
            (candles_df[fast_sma_name].shift(1) <= candles_df[slow_sma_name].shift(1)) &
            (candles_df[fast_sma_name].shift(2) > candles_df[slow_sma_name].shift(2)) &
            (candles_df["close"] < candles_df[fast_sma_name]) &
            (candles_df[atr_log_return_name] < 0.2) &
            (candles_df[atr_name] >= 0.0003)
        )

        signals.loc[bullish, "long_signal"] = 1
        signals.loc[bearish, "short_signal"] = 1

        return signals
