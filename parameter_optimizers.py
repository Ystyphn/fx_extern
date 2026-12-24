from __future__ import annotations

"""This library is all about codes that optimization the parameters of indicators for better winrate in trading. """
import abc
import logging
import pathlib

import numpy as np
import pandas as pd

from abc import ABC, abstractmethod
from multiprocessing import Pool
from tqdm import tqdm
from typing import Dict, Tuple, List

from . import combinations
from . import entries
from . import indicators
from . import reporting
from . import signal_creators as sc
from . import trade_simulator as ts
from . import types
from . import utils


def choose_parameter_optimizer(candles_df: pd.DataFrame, 
                               **kwargs) -> ParameterOptimizer:
    strategy_name = kwargs['strategy_name']
    version = kwargs['version']
    match strategy_name:
        case "SMACrossover":
            match version:
                case 0:
                    return Ex003Optimizer(candles_df, **kwargs)
                case _:
                    raise Exception(f"SMACrossover has no version {version} yet")
        case _:
            raise Exception(f"No strategy {strategy_name} yet")


# ABSTRACT METHODS
class StrategyOptimizer(abc.ABC):
    def __init__(self, 
                 signal_creator: sc.SignalCreator, 
                 combination_generator: combinations.CombinationGenerator):
        self.signal_creator: sc.SignalCreator = signal_creator
        self.combination_generator: combinations.CombinationGenerator = (
                combination_generator)

    @abc.abstractmethod
    def make_entry(self, **kwargs) -> tuple[float, float, float]:
        # This shall return entry, sl, tp
        raise NotImplementedError

    @abc.abstractmethod
    def optimize_strategy() -> None:
        raise NotImplementedError



class ParameterOptimizer(ABC):
    """
    Main object to execute parameter optimizations. The ultimate goal of this class (or rather its descendants)
    is to suggest the best sets of parameters of the strategy depending on the supplied range/sets of parameters.
    """
    _combination_generator: utils.CombinationGenerator
    _entry_maker: entries.EntryMaker
    _indicator_applier: indicators.IndicatorApplier
    _result_pool: List[reporting.TradeResult] = []
    _signal_creator: sc.SignalCreator
    _signal_evaluator: ts.SignalEvaluator

    candles_df: pd.DataFrame
    params: Dict

    @abstractmethod
    def _initialize_entry_maker(self):
        ...

    @abstractmethod
    def _initialize_signal_creator(self):
        ...

    @abstractmethod
    def add_indicators(self, **kwargs) -> pd.DataFrame:
        ...

    @abstractmethod
    def evaluate_combination(self, combination) -> reporting.TradeResult:
        ...

    @abstractmethod
    def make_entry(self, entry_price: float, **kwargs) -> Tuple[float, 
                                                                float, 
                                                                float]:
        ...

    @abstractmethod
    def optimize(self):
        ...

    def __init__(self, 
                 candles_df, 
                 **kwargs):
        self.candles_df = candles_df
        self.params = kwargs

        # Initialize components
        self._initialize_entry_maker()
        self._initialize_indicator_applier()
        self._initialize_signal_creator()
        self._initialize_signal_evaluator()
        self._initialize_combination_generator()

    def _initialize_combination_generator(self):
        self._combination_generator = utils.CombinationGenerator()

    def _initialize_indicator_applier(self):
        self._indicator_applier = indicators.IndicatorApplier(self.candles_df)

    def _initialize_signal_evaluator(self):
        self._signal_evaluator = ts.SignalEvaluator()

    def create_window(self, 
                      candles_df: pd.DataFrame, 
                      index: int,
                      trade_duration: int = 24) -> pd.DataFrame:
        end_index = index + trade_duration
        if end_index <=len(candles_df):
            return candles_df.loc[index:end_index]
        else:
            return pd.DataFrame() # Returns empty dataframe if it can no longer make window

    def evaluate_bearish(self,
                         candles_df,
                         entry_candle,
                         trade_duration,
                         **kwargs) -> int:
        entry_price, stop_loss, take_profit = self.make_entry(
                entry_price=entry_candle['open'], 
                **kwargs,
                trade_type=types.TrendType.BEARISH)

        index = kwargs['index']
        # Create window
        window_df = self.create_window(candles_df, 
                                       index,
                                       trade_duration)
        if window_df.empty:
            return 0

        # Evaluate 
        return self._signal_evaluator.simulate(
                entry_price,
                stop_loss,
                take_profit,
                window_df,
                types.TrendType.BEARISH)

    def evaluate_bullish(self, 
                         candles_df, 
                         entry_candle, 
                         trade_duration,
                         **kwargs) -> int:
        entry_price, stop_loss, take_profit = self.make_entry(
                entry_price=entry_candle['open'], 
                **kwargs,
                trade_type=types.TrendType.BULLISH)

        index = kwargs['index']
        # Create window
        window_df = self.create_window(candles_df, 
                                       index,
                                       trade_duration)
        if window_df.empty:
            return 0 # No need to do anything if it's empty anyway

        # Evaluate
        return self._signal_evaluator.simulate(
                entry_price,
                stop_loss,
                take_profit,
                window_df,
                types.TrendType.BULLISH)
            
    def evaluate_signals(self, 
                         candles_df: pd.DataFrame, 
                         signals_df: pd.DataFrame,
                         **kwargs) -> pd.DataFrame:
        # Checks if candles_df and signals_df were equal
        if len(candles_df) != len(signals_df):
            raise Exception("Candles DF didn't match Signals DF!",
                            f"\ncandles_df: {len(candles_df)} items",
                            f"\nsignals_df: {len(signals_df)} items")

        # Initialize
        outcomes_df: pd.DataFrame = pd.DataFrame({
                "time": candles_df['time'],
                "long_outcome": np.zeros(len(candles_df)),
                "short_outcome": np.zeros(len(candles_df))})
        trade_duration = kwargs["trade_duration"]
        long_entry_indices = signals_df.index[signals_df["long_signal"] == 1].tolist()
        short_entry_indices = signals_df.index[signals_df["short_signal"] == 1].tolist()

        # Evaluate bullish
        for index in long_entry_indices:
            candle = candles_df.loc[index]
            outcomes_df.loc[index, 'long_outcome'] = self.evaluate_bullish(
                    candles_df,
                    candle,
                    index=index,
                    **kwargs)

        # Evaluate bearish
        for index in short_entry_indices:
            candle = candles_df.loc[index]
            outcomes_df.loc[index, 'short_outcome'] = self.evaluate_bearish(
                    candles_df,
                    candle,
                    index=index,
                    **kwargs)
                        
        return outcomes_df.dropna().reset_index(drop=True)

    def get_results_pool(self) -> List[reporting.TradeResult]:
        return self._result_pool


    def set_candles_df(self, candles_df: pd.DataFrame):
        self.candles_df = candles_df



class Ex003Optimizer(ParameterOptimizer):

    def _initialize_entry_maker(self):
        self._entry_maker = entries.EntryMakerEx003()

    def _initialize_signal_creator(self):
        self._signal_creator = sc.SMACrossOverV0()

    def add_indicators(self, **kwargs) -> pd.DataFrame:
        fast_sma_period =   kwargs["fast_sma_period"]
        slow_sma_period =   kwargs["slow_sma_period"]
        atr_period =        kwargs["atr_period"]
        atr_log_lag =       kwargs["atr_log_lag"] 

        return (self._indicator_applier.
                add_sma(fast_sma_period, "fast_sma").
                add_sma(slow_sma_period, "slow_sma").
                add_atr(atr_period, "atr").
                add_atr_log_return(atr_period, atr_log_lag, "atr_log_return").
                get_data())

    def evaluate_combination(self, combination):
        # Apply indicators
        self._indicator_applier.reset()
        modded_data: pd.DataFrame = self.add_indicators(**combination)
        # Signal Creation
        signals_df = self._signal_creator.make_signals(modded_data)
        # Signal Evaluation
        outcomes_df: pd.DataFrame = self.evaluate_signals(
                self.candles_df, 
                signals_df,
                **self.params)
        # Record trade result
        try:
            trade_result = reporting.TradeResult(
                    signals_df,
                    outcomes_df,
                    combination)
            return trade_result
        except Exception as e:
            # If there's error, just let it pass.
            logging.exception("An error has occured when creating a trade result")
            exit()

    def make_entry(self, entry_price: float, **kwargs) -> Tuple[float,
                                                                float,
                                                                float]:
        atr_value = self._indicator_applier.get_data().loc[kwargs["index"], "atr"]
        return self._entry_maker.make_entry(
                entry_price=entry_price, 
                atr_value=atr_value, 
                **kwargs)

    def optimize(self):
        # Organize strategy parameters
        fast_sma_values =       self.params['fast_sma_list']
        slow_sma_values =       self.params['slow_sma_list']
        atr_values =            self.params['atr_list']
        atr_log_lag_values =    self.params['atr_log_lag_list']
        strat_params: Dict = {
                "fast_sma_period":      fast_sma_values,
                "slow_sma_period":      slow_sma_values,
                "atr_period":           atr_values,
                "atr_log_lag":          atr_log_lag_values
            }
        
        # Generate parameter permutations
        self._combination_generator.generate_combination(strat_params)

        # Main loop
        with Pool(4) as p:
            self._result_pool = list(
                    tqdm(
                        p.imap_unordered(self.evaluate_combination, 
                                         self._combination_generator),
                        total=len(self._combination_generator),
                        desc="Optimizing"))
                          


class OptimizerRunner:
    def __init__(self, 
                 optimizer: ParameterOptimizer, 
                 save: bool = True,
                 **kwargs):
        self.optimizer = optimizer
        self.save_results = save
        self.params = kwargs
        self.filepath = self.params['filename']

    def run(self):
        self.optimizer.optimize()
        best_result_factory = reporting.BestResultFactory(
                self.optimizer.get_results_pool(),
                winrate_threshold=self.params['winrate_threshold'],
                top_n=self.params['top_n'])
        best_results = best_result_factory.get_best()
        result_logger = reporting.TradeResultLogger(best_results)
        if self.save_results:
            result_saver = reporting.TradeResultSaver(best_results)
            result_saver.save(self.filepath)



