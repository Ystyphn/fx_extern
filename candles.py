from __future__ import annotations

import datetime as dt
import pandas as pd

import MetaTrader5 as mt5

from . import parsers
from . import types


def download_candles(dl_parameters: types.DLParameters,
                     dl_type: types.DLType) -> pd.DataFrame:
    match dl_type:
        case types.DLType.COUNT:
            # Error if n_candles and start_idx is absent
            if not set(['n_candles', 'start_idx']).issubset(dl_parameters.keys()):
                raise KeyError(
                        "Download type count requires n_candles and start_idx to be both present")
            rates = mt5.copy_rates_from_pos( # pyright: ignore
                                    dl_parameters['symbol'],
                                    dl_parameters['timeframe'],
                                    dl_parameters.get('start_idx', 1),
                                    dl_parameters.get('n_candles', 100))
            if rates is None or len(rates) == 0:
                raise RuntimeError(
                        f"Failed to download candles: {mt5.last_error()}") # pyright: ignore
               
            return pd.DataFrame(rates)

        case types.DLType.RANGE:
            # Error if start_date and end_date is absent
            if not set(['start_date', 'end_date']).issubset(dl_parameters.keys()):
                raise KeyError(
                        "Download type end-to-end requires end_date and start_date to be both present")

            start_date, end_date = parsers.parse_date_range(
                start_date_str=dl_parameters.get('start_date', 'now'),
                end_date_str=dl_parameters.get('end_date', '1 Week'))

            rates = mt5.copy_rates_range( # pyright: ignore
                    dl_parameters['symbol'],
                    dl_parameters['timeframe'],
                    end_date,
                    start_date,)

            if rates is None or len(rates) == 0:
                raise RuntimeError(
                        f"Failed to download candles: {mt5.last_error()}") # pyright: ignore
               
            return pd.DataFrame(rates)

        case _:
            raise ValueError(f"Invalid type: {dl_type}")



class CandlesRepo:
    def __init__(self, candles_df: pd.DataFrame):
        self.candles_df = candles_df

    def __call__(self):
        return self.candles_df

    def __getitem__(self, idx: int | slice) -> CandlesRepo:
        if isinstance(idx, slice):
            return CandlesRepo(
                self.candles_df.iloc[idx.start:idx.stop:idx.step])
        return CandlesRepo(self.candles_df.iloc[idx])

    def replace(self, new: pd.DataFrame):
        self.candles_df = new
