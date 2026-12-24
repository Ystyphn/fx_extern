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

from sklearn.model_selection import ParameterGrid





# --- CLASS INTERFACES ---



# --- CLASSES ---
class CombinationGenerator:
    """This version is unmaintained. Use the combinations.CombinationGenerator for updated functionalities"""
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



class FilenameGenerator:
    def __init__(self, data: Dict):
        self.data = data

    def _generate_filename_by_duration(self) -> str:
        start_date: dt.datetime = parse_date(self.data['start_date'])
        filename = "{}_{}-{}{}{}-{}.csv".format(
                self.data['pair'].lower(),
                self.data['timeframe'],
                f"{start_date.month:02d}",
                f"{start_date.day:02d}",
                f"{start_date.year:02d}",
                f"{self.data['duration']}")
        filename = "".join(filename.split()) # Removing whitespace characters
        return filename

    def _generate_filename_by_end_time(self) -> str:
        start_date: dt.datetime =   parse_date(self.data['start_date'])
        end_date: dt.datetime =     parse_date(self.data['end_date'])
        filename = "{}_{}-{}{}{}_{}{}{}.csv".format(
                self.data['pair'].lower(),
                self.data['timeframe'],
                f"{end_date.month:02d}",
                f"{end_date.day:02d}",
                f"{end_date.year}",
                f"{start_date.month:02d}",
                f"{start_date.day:02d}",
                f"{start_date.year}")
        return filename

    def generate_filename(self) -> str:
        if 'end_date' in self.data.keys():
            return self._generate_filename_by_end_time()
        if 'duration' in self.data.keys():
            return self._generate_filename_by_duration()
        raise Exception("Can't generate filename. Must either have end_date or duration")




