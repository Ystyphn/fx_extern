import sys

import numpy as np
import pandas as pd

from abc import ABC, abstractmethod
from pathlib import Path
from tqdm import tqdm

# current_dir = Path.cwd()
# if not current_dir in sys.path:
#     print(str(current_dir))
#     sys.path.append(str(current_dir))

from . import entries
from . import signal_creators as sc
from . import trade_simulator as ts


class CreateFeatureLabel(ABC):
    __entry_maker:          entries.EntryMaker
    __signal_creator:       sc.SignalCreator
    __signal_evaluator:     ts.SignalEvaluator
    data_path: str | Path

    def __init__(self, data_path: str | Path):
        self.data_path = data_path
        self.candles_df: pd.DataFrame = pd.read_csv(self.data_path)
        
        self._initialize_entry_maker()
        self._initialize_signal_evaluator()

    def _clean_data(self, what: pd.DataFrame) -> pd.DataFrame:
        """
        Removes nan values in the dataset. 

        But it should be the best to call this when you already merged the labels with the features.
        """
        return what.dropna().reset_index(drop=True)

    @abstractmethod
    def _initialize_entry_maker(self) -> None:
        ...

    @abstractmethod
    def _initialize_signal_evaluator(self) -> None:
        ...

    @abstractmethod
    def _merge_feature_labels(self, labels: pd.DataFrame) -> None:
        ...

    @abstractmethod
    def generate_feature_labels(self) -> pd.DataFrame:
        ...

    @abstractmethod
    def generate_labels(self, **kwargs) -> pd.DataFrame:
        ...

    def create_empty_labels_df(self) -> pd.DataFrame:
        df_size: int = len(self.candles_df)
        return pd.DataFrame({
            "time":             self.candles_df['time'],
            "long_outcome":     np.zeros(df_size),
            "short_outcome":    np.zeros(df_size),
            })



class FeatureLabelEx003(CreateFeatureLabel):
    def _initialize_entry_maker(self) -> None:
        self.__entry_maker = ts.EntryMakerEx003()

    def _initialize_signal_evaluator(self) -> None:
        self.__signal_evaluator = ts.SignalEvaluator()

    def generate_feature_labels(self) -> pd.DataFrame:
        # Initialize feature and labels
        feature_labels: pd.DataFrame =      self.candles_df.copy(deep=True)
        labels: pd.DataFrame =              self.generate_labels()
        
        # Sort feature columns alphabetically
        feature_labels = feature_labels.sort_index(axis=1, ascending=False)

        # Merge features and labels
        feature_labels = pd.merge(feature_labels, 
                                  labels, 
                                  how="left",
                                  on="time")

        # Remove Nan values and return
        return self._clean_data(feature_labels)

    def generate_labels(self, **kwargs) -> pd.DataFrame:
        # Initialize default variables
        labels: pd.DataFrame =      self.create_empty_labels_df()
        atr_offset =                kwargs.get("atr_offset", 0.0003)
        reward_mul =                kwargs.get("reward_mul", 2.0)
        window_size =               kwargs.get("window_size", 24)

        # Making the signals
        signals: pd.DataFrame = self.__signal_creator.make_signals()

        # Creating bullish labels
        print("Creating bullish labels")
        for index in tqdm(range(len(self.candles_df))):
            max_valid_index = len(self.candles_df) - (window_size)
            end_point = index + (window_size - 1)# The last index of window creation
            # Cancel further evaluation when forward candles are lacking:
            if index > max_valid_index: # window_size + 1 by default must be 24
                labels.loc[index, 'long_outcome'] = np.nan
                continue
            # Creating the window
            trade_window: pd.DataFrame = self.candles_df.loc[index:end_point] 
            # Creating entry data
            entry_price, stop_loss, take_profit = self.__entry_maker.make_entry(
                    atr_offset=atr_offset,
                    atr_value=self.candles_df.loc[index, "atr_3"],
                    entry_price=self.candles_df.loc[index, "open"],
                    reward_mul=reward_mul,
                    trade_type=ts.TrendType.BULLISH)
            labels.loc[index, 'long_outcome'] = self.__signal_evaluator.simulate(
                    entry_price,
                    stop_loss,
                    take_profit,
                    trade_window,
                    ts.TrendType.BULLISH)

        # Creating bearish labels
        print("Creating bearish labels")
        for index in tqdm(range(len(self.candles_df))):
            max_valid_index = len(self.candles_df) - (window_size)
            end_point = index + (window_size - 1)# The last index of window creation
            # Cancel further evaluation when forward candles are lacking
            if index > max_valid_index: # window_size + 1 by default must be 24
                labels.loc[index, 'short_outcome'] = np.nan
                continue
            # Creating the window
            trade_window: pd.DataFrame = self.candles_df.loc[index:end_point]
            # Creating entry data
            entry_price, stop_loss, take_profit = self.__entry_maker.make_entry(
                    atr_offset=atr_offset,
                    atr_value=self.candles_df.loc[index, "atr_3"],
                    entry_price=self.candles_df.loc[index, "open"],
                    reward_mul=reward_mul,
                    trade_type=ts.TrendType.BEARISH)
            labels.loc[index, 'short_outcome'] = self.__signal_evaluator.simulate(
                    entry_price,
                    stop_loss,
                    take_profit,
                    trade_window,
                    ts.TrendType.BEARISH)

        return labels
