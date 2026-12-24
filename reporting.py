import pathlib

import datetime as dt
import numpy as np
import pandas as pd

from abc import ABC
from typing import Dict, List


class TradeResult:
    def __init__(self, 
                 signals_df: pd.DataFrame, 
                 outcomes_df: pd.DataFrame, 
                 params: Dict, 
                 optim_date: dt.datetime):
        self._handle_error(outcomes_df) # Check outcomes_df if valid
        self.params = params
        self.optim_date: dt.datetime = optim_date
        try:
            self.long_wins = np.bincount(outcomes_df['long_outcome'].to_numpy(dtype=np.int64))[1]
            self.long_trades = np.bincount(signals_df['long_signal'].to_numpy(dtype=np.int64))[1]
            self.short_wins = np.bincount(outcomes_df['short_outcome'].to_numpy(dtype=np.int64))[1]
            self.short_trades = np.bincount(signals_df['short_signal'].to_numpy(dtype=np.int64))[1]
        except:
            # print("Cannot create TradeResult. Has no proper results")
            self.long_wins =    0
            self.long_trades =  0
            self.short_wins =   0
            self.short_trades = 0

    def _handle_error(self, outcomes_df: pd.DataFrame):
        """
        Check if there's more unexpected values.
        """
        if outcomes_df.isnull().values.any():
            raise Exception("Cannot work on outcomes_df. It contains null value/s")
        long_bincount: np.ndarray = np.bincount(outcomes_df['long_outcome'].to_numpy(dtype=np.int64))
        short_bincount: np.ndarray = np.bincount(outcomes_df['short_outcome'].to_numpy(dtype=np.int64))
        long_bincount_size = long_bincount.size
        short_bincount_size = short_bincount.size
        if long_bincount_size != 2:
            # print("Long outcome has: ", long_bincount_size, "elements", 
            #       "long_outcomes data frame contains: ", outcomes_df['long_outcome'])
            pass
        if short_bincount_size != 2:
            # print("Short outcome has: ", short_bincount_size, "elements",
            #       "short_outcomes data frame contains: ", outcomes_df['short_outcome'])
            pass

    def get_long_trades(self) -> float:
        return self.long_trades

    def get_long_winrate(self) -> float:
        try:
            return self.long_wins / self.long_trades * 100
        except ZeroDivisionError:
            return 0

    def get_optim_date(self) -> dt.datetime:
        return self.optim_date

    def get_param_names(self) -> List[str]:
        return list(self.params.keys())

    def get_param_values(self, pandas_ready=False) -> Dict:
        if pandas_ready:
            params_copy = self.params.copy()
            for key in params_copy.keys():
                params_copy[key] = [params_copy[key]]
            return params_copy
        return self.params

    def get_short_trades(self) -> float:
        return self.short_trades

    def get_short_winrate(self) -> float:
        try:
            return self.short_wins / self.short_trades * 100
        except ZeroDivisionError:
            return 0

    def get_total_trades(self) -> float:
        return self.short_trades + self.long_trades

    def get_winrate(self) -> float:
        """
        Return the overall winrate
        """
        try:
            return ((self.long_wins + self.short_wins) / 
                    (self.long_trades + self.short_trades)) * 100
        except ZeroDivisionError:
            return 0



class BestResultFactory:
    def __init__(self, 
                 results_pool: List[TradeResult],
                 top_n: int =               5,
                 winrate_threshold: float = 40.0):
        self.results_pool =             results_pool
        self.top_n: int =               top_n
        self.winrate_threshold: float = winrate_threshold

    def get_best(self) -> List[TradeResult]:
        """
        Returns an array of TradeResult with the length of top_n (e.g., get the top 5 best results)
        """
        if len(self.results_pool) == 0: # Returns empty array if results pool wasn't initialized.
            print("BestResultFactory receives empty results pool")
            return []

        best_results: List[TradeResult] = []
        poor_results: List[TradeResult] = []
        results_copy = self.results_pool.copy()

        iterations = 0 # Safe guard, makesure that this code will stop executing if it doesn't find anything
        while (len(best_results) < self.top_n and len(poor_results) < self.top_n):
            result = self.get_best_result(results_copy)
            results_copy.remove(result)
            if result.get_winrate() >= self.winrate_threshold:
                best_results.append(result)
            else:
                if len(best_results) == 0: # Only do this if there's no best results
                    poor_results.append(result)
                else:
                    break

        if len(best_results) > 0:
            return best_results
        else:
            print("\nUnfortunately, no parameter sets reached the winrate threshold\n", 
                  "Returning poor results\n")
            return poor_results

    def get_best_result(self, results: List[TradeResult]) -> TradeResult:
        current_best: TradeResult | None = None
        for r in results:
            # Initialize current best
            if current_best == None:
                current_best = r
                continue
            if r.get_winrate() > current_best.get_winrate():
                current_best = r
        if current_best == None:
            raise Exception("get_best_result is trying to return None")

        return current_best



class TradeResultManipulator(ABC):
    def __init__(self, results_pool: List[TradeResult]):
        if len(results_pool) == 0:
            raise Exception("results_pool is empty!")
        self.results_pool = results_pool

    def _generate_columns(self) -> List[str]:
        column_names: List[str] = self.results_pool[0].get_param_names()
        column_names.extend(["long_winrate", "short_winrate", "winrate"])
        return column_names

    def _generate_rows(self, result: TradeResult) -> Dict:
        params: Dict = result.get_param_values() # Params are just scalar values
        row_values: Dict = {}
        for p in params.keys():
            row_values[p] = [params[p]]
        row_values.update({
            "long_trades":      [result.get_long_trades()],
            "short_trades":     [result.get_short_trades()],
            "total_trades":     [result.get_total_trades()],
            "long_winrate":     [result.get_long_winrate()],
            "short_winrate":    [result.get_short_winrate()],
            "winrate":          [result.get_winrate()],
            "optimize_date":    [result.get_optim_date()]})
        return row_values


class TradeResultLogger(TradeResultManipulator):
    def log(self):
        results_df: pd.DataFrame = pd.DataFrame(columns=self._generate_columns())
        for result in self.results_pool:
            row_values = self._generate_rows(result)
            new_row: pd.DataFrame = pd.DataFrame(row_values)
            results_df = results_df = pd.concat([results_df,
                                                 new_row], 
                                                ignore_index=True)
        print(results_df)



class TradeResultSaver(TradeResultManipulator):
    def save(self, filepath: str | pathlib.Path):
        results_df: pd.DataFrame = pd.DataFrame(columns=self._generate_columns())
        for result in self.results_pool:
            row_values = self._generate_rows(result)
            new_row: pd.DataFrame = pd.DataFrame(data=row_values)
            results_df = pd.concat([results_df,
                                    new_row], 
                                   ignore_index=True)
        results_df.to_csv(filepath, index=False)
