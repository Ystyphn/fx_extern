import intranges
import talib

import datetime     as dt
import numpy        as np
import pandas       as pd

from abc import ABC, abstractmethod
from pathlib import Path
from typing import (Dict, 
                    List,
                    Tuple)

from .trade_simulator import TrendType

from sklearn.model_selection import ParameterGrid



# --- CLASS INTERFACES ---
class EntryMaker(ABC):
    @abstractmethod
    def make_entry(self, **kwargs) -> Tuple[float, float, float]:
        ...


# --- CLASSES ---
class CombinationGenerator:
    _current_index: int = 0
    _param_combination: List

    def __getitem__(self, index: int):
        return self._param_combination[index]

    def __iter__(self):
        return self

    def __len__(self) -> int:
        return len(self._param_combination)
    
    def __next__(self):
        """
        Returns the next item specified by the self._current_index
        """
        # Raise error if the self._param_combination is empty
        if self.is_empty():
            raise Exception("Parameter list is not initialized!")

        if self._current_index >= len(self._param_combination):
            raise StopIteration

        next_item = self._param_combination[self._current_index]
        self._current_index += 1

        return next_item

    def is_empty(self) -> bool:
        return len(self._param_combination) == 0
    
    def generate_combination(self, params: Dict):
        """
        This converts the data params passed into arrays of params that have different combinations.
        """
        self._param_combination = list(ParameterGrid(params))

    def reset(self):
        """
        Resets self._current_index.

        AVOID USING IN LOOPS
        """
        self._current_index = 0



class DataToDisk():
    def save_data(self, data: pd.DataFrame, **kwargs): 
        # I'm using **kwargs because I don't know if I would inherit this class in the future and override save_data
        """
        This expects the following arguments:
            - filepath: str
            - filename: str
        """
        # Sets up destination file path
        filepath: Path = Path(kwargs.get("filepath", "."))
        if not filepath.exists():
            raise FileNotFoundError(f"No filepath named {str(filepath)} found")

        # Generates filepath accordingly
        filename: str = kwargs.get("filename", dt.datetime.now().strftime("%m-%d-%Y") + ".csv")
        filepath = filepath / filename

        # Saves data
        data.to_csv(filepath, index=False)

    def load_data(self, filepath: Path):
        pass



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



class EntryMakerEx003(EntryMaker):
    def make_entry(self, **kwargs) -> Tuple[float, float, float]:
        """
        Return entry data tuple [entry, sl, tp].

        Expected keyword arguments are:
            - atr_offset
            - atr_value
            - entry_price
            - reward_mul
            - trade_type
        """
        actual_keys = list(kwargs.keys())
        expected_keys = ['entry_price',
                         'atr_value',
                         'reward_mul',
                         'atr_offset',
                         'trade_type',]

        # Sorts the keys
        actual_keys.sort()
        expected_keys.sort()
        difference = list(set(expected_keys) - set(actual_keys))

        # Safeguard on parameter mismatch
        if len(difference) > 0:
            raise KeyError(f"Expected keys are {expected_keys}. \nMismatch: {difference}",
                           f"Received keys: {actual_keys}")

        # Initialize values
        atr_offset: float =         kwargs["atr_offset"]
        atr_value: float =          kwargs["atr_value"]
        entry_price: float =        kwargs["entry_price"]
        reward_mul: float =         kwargs["reward_mul"]
        trade_type: TrendType =     kwargs.get("trade_type", TrendType.RANGING)

        if not isinstance(trade_type, TrendType):
            raise TypeError(
                f"trade_type must be TrendType, got {type(trade_type).__name__}")

        # Initialize returned values
        stop_loss: float =      0.0
        take_profit: float =    0.0 

        # Calculate entry
        match trade_type:
            case TrendType.BULLISH:
                stop_loss = entry_price - (atr_value + atr_offset)
                take_profit = entry_price + (atr_value + atr_offset) * reward_mul
            case TrendType.BEARISH:
                stop_loss = entry_price + (atr_value + atr_offset)
                take_profit = entry_price - (atr_value + atr_offset) * reward_mul
            case TrendType.RANGING:
                raise Exception("Cannot enter trade if TrendType is RANGING")
            case _:
                raise Exception(f"Invalid TrendType {trade_type}")

        return (entry_price, stop_loss, take_profit)



class ParameterParser:
    """
    Parse string based parameters into python readable values.
    """
    def parse_params(self, params: Dict) -> Dict:
        new_params = params.copy()
        keys: List = list(new_params.keys())
        for key in keys:
            if isinstance(params[key], str):
                value = params[key]
                new_params[key] = intranges.parse(value)
        return new_params


    def parse_string(self, value: str):
        return intranges.parse(value)
