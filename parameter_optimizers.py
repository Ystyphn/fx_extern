"""
This library is all about codes that optimization the parameters of indicators for better winrate in trading.
"""
import pandas as pd
import signal_creators as sc

from abc import ABC, abstractmethod
from typing import Dict

from .trade_simulator import SignalEvaluator
from .utils import (IndicatorApplier)


class ParameterOptimizer(ABC):
    """
    Main object to execute parameter optimizations. The ultimate goal of this class (or rather its descendants)
    is to suggest the best sets of parameters of the strategy depending on the supplied range/sets of parameters.
    """
    _indicator_applier: IndicatorApplier
    _signal_creator: sc.SignalCreator
    _signal_evaluator: SignalEvaluator

    @abstractmethod
    def add_indicators(self, **kwargs):
        ...

    @abstractmethod
    def create_signals(self, dataframe: pd.DataFrame):
        ...

    @abstractmethod
    def optimize(self, candles_df: pd.DataFrame, params) -> pd.DataFrame:
        ...

    def evaluate_signals(self, 
                         candles_df: pd.DataFrame, 
                         signals_df: pd.DataFrame,
                         **kwargs) -> pd.DataFrame:
        for candle in candles_df:
            
            pass
        return pd.DataFrame()

