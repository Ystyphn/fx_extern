import abc

import pandas as pd

from . import candles


class SignalBuilder(abc.ABC):
    """
    When creating signals, I should've treat this using the Builder Design method.
    """
    def __init__(self, 
                 candles_repo: candles.CandlesRepo, 
                 **kwargs) -> None:
        self.candles_repo: candles.CandlesRepo = (
                candles_repo)
    
    @abc.abstractmethod
    def generate_bearish_signal(self) -> int:
        raise NotImplementedError
    
    @abc.abstractmethod
    def generate_bullish_signal(self) -> int:
        raise NotImplementedError
