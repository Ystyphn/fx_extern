import abc

import pandas as pd

from . import (candles,
               combinations,
               reporting,
               types)


class OptimRunner(abc.ABC):
    combination_gen: combinations.CombinationGenerator
    eval_chunk_size: int = 24 # Chunk size for evaluation window

    def __init__(self, 
                 candles_repo: candles.CandlesRepo,
                 dl_parameters: types.DLParameters,
                 strategy_parameters, 
                 top_n: int = 5):
        self.top_n: int = top_n
        self.combination_gen: combinations.CombinationGenerator = (
            combinations.CombinationGenerator())

        self.candles_repo: candles.CandlesRepo = candles_repo
        self.dl_parameters: types.DLParameters = dl_parameters
        self.results_pool: list[reporting.TradeResult] = []

    @abc.abstractmethod
    def _initialize_combination_gen(self):
        raise NotImplementedError

    @abc.abstractmethod
    def _create_buy_entry(self, **kwargs) -> tuple[float, float]:
        raise NotImplementedError

    @abc.abstractmethod
    def _create_long_outcomes(self, 
                              candles_repo: candles.CandlesRepo,
                              signals_df: pd.DataFrame) -> list[int]:
        raise NotImplementedError

    @abc.abstractmethod
    def _create_sell_entry(self, **kwargs) -> tuple[float, float]:
        raise NotImplementedError

    @abc.abstractmethod
    def _create_short_outcomes(self,
                               candles_repo: candles.CandlesRepo,
                               signals_df: pd.DataFrame) -> list[int]:
        raise NotImplementedError

    @abc.abstractmethod
    def _create_signals(self,
                        candles_repo: candles.CandlesRepo
                        ) -> pd.DataFrame:
        raise NotImplementedError

    @abc.abstractmethod
    def _map_indicator_set(self, **kwargs) -> dict:
        raise NotImplementedError

    @abc.abstractmethod
    def _rename_parameters(self, param_set: list[dict]):
        raise NotImplementedError

    @abc.abstractmethod
    def _simulate_combinations(self, combination):
        raise NotImplementedError

    @abc.abstractmethod
    def optimize(self):
        raise NotImplementedError

    def create_window(self, 
                      candles_repo: candles.CandlesRepo,
                      idx: int) -> pd.DataFrame:
        start_idx: int =    idx
        end_idx: int =      idx + self.eval_chunk_size + 1
        return candles_repo().iloc[start_idx:end_idx]

    def evaluate_best_results(self) -> list[reporting.TradeResult]:
        best_result_factory: reporting.BestResultFactory = (
            reporting.BestResultFactory(self.results_pool,
                                        self.top_n))
        return best_result_factory.get_best()

    
