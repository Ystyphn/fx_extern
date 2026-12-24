import talib

import numpy as np
import pandas as pd


from . import candles


class IndicatorApplier():
    """
    Helper class that would apply necessary indicators in a forex candles DataFrame
    """
    def __init__(self, candles_df: pd.DataFrame):
        self.__candles_df: pd.DataFrame = candles_df

    def __add_indicator(self, name: str, indicator):
        self.__candles_df[name] = indicator

    def add_atr(self, period: int, name: str = "atr"):
        """
        Adds the ATR indicator in the dataset 
        """
        self.__add_indicator(name, 
                             talib.ATR(self.__candles_df['high'].to_numpy(),
                                       self.__candles_df['low'].to_numpy(),
                                       self.__candles_df['close'].to_numpy(),
                                       period))
        return self

    def add_atr_log_return(self, period: int, lag: int, name: str = "atr_log_return"):
        atr: pd.Series = pd.Series(talib.ATR(self.__candles_df['high'].to_numpy(), 
                                             self.__candles_df['low'].to_numpy(), 
                                             self.__candles_df['close'].to_numpy(), 
                                             period))
        atr_log_return = np.log(atr / atr.shift(lag))
        self.__add_indicator(name, atr_log_return)
        return self

    def add_sma(self, period: int, name: str = "sma"):
        sma: pd.Series = pd.Series(talib.SMA(self.__candles_df['close'].to_numpy(),
                                             period))
        self.__add_indicator(name, sma)
        return self

    def get_data(self) -> pd.DataFrame:
        return self.__candles_df
    
    def get_real_data(self, copy_only=True) -> pd.DataFrame:
        """
        Returns the real dataset when it went in. 

        If copy_only is set to true (default behavior) then return only a copy. Otherwise, return by reference.
        """
        if copy_only:
            return self.__candles_df.copy(deep=True)
        else:
            return self.__candles_df

    def reset(self):
        self.__candles_df = self.__candles_df.copy(deep=True)

    def set_data(self, candles_df: pd.DataFrame):
        self.__candles_df = candles_df



class IndicatorApplierV2:
    def __init__(self, candles_repo: candles.CandlesRepo | None = None):
        self.candles_repo: candles.CandlesRepo | None = candles_repo

    def __add_indicator(self, name: str, indicator):
        if self.candles_repo == None:
            raise UnboundLocalError
        self.candles_repo()[name] = indicator

    def add_atr(self, period: int, name: str = "atr"):
        """
        Adds the ATR indicator in the dataset 
        """
        if self.candles_repo == None:
            raise UnboundLocalError

        self.__add_indicator(name, 
                             talib.ATR(self.candles_repo()['high'].to_numpy(),
                                       self.candles_repo()['low'].to_numpy(),
                                       self.candles_repo()['close'].to_numpy(),
                                       period))
        return self

    def add_atr_log_return(self, period: int, lag: int, name: str = "atr_log_return"):
        if self.candles_repo == None:
            raise UnboundLocalError

        atr: pd.Series = pd.Series(talib.ATR(self.candles_repo()['high'].to_numpy(), 
                                             self.candles_repo()['low'].to_numpy(), 
                                             self.candles_repo()['close'].to_numpy(), 
                                             period))
        atr_log_return = np.log(atr / atr.shift(lag))
        self.__add_indicator(name, atr_log_return)
        return self

    def add_sma(self, period: int, name: str = "sma"):
        if self.candles_repo == None:
            raise UnboundLocalError

        sma: pd.Series = pd.Series(talib.SMA(self.candles_repo()['close'].to_numpy(),
                                             period))
        self.__add_indicator(name, sma)
        return self

    def get_repo(self) -> pd.DataFrame:
        if self.candles_repo == None:
            raise UnboundLocalError
        return self.candles_repo()
    
    def get_real_data(self, copy_only=True) -> pd.DataFrame:
        """
        Returns the real dataset when it went in. 

        If copy_only is set to true (default behavior) then return only a copy. 
        Otherwise, return by reference.
        """
        if self.candles_repo == None:
            raise UnboundLocalError

        if copy_only:
            return self.candles_repo().copy(deep=True)
        else:
            return self.candles_repo()

    def replace(self, candles_repo: candles.CandlesRepo | None) -> None:
        if candles_repo == None:
            raise ValueError
        self.candles_repo = candles_repo
