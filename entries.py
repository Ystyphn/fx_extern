import abc

from . import types



def calculate_lot_size(sl_dist: float,
                       symbol: str,
                       balance: int = 100,
                       risk: float = 0.01) -> float:
    sl_pips = sl_dist / get_pip_size(symbol)
    numerator = balance * risk
    denominator = sl_dist * get_pip_value_per_lot(symbol)
    return numerator / denominator


def get_pip_size(symbol: str) -> float:
    if 'JPY' in symbol.capitalize():
        return 0.01
    return 0.0001


def get_pip_value_per_lot(symbol: str) -> float:
    symbol_info = mt5.symbol_info(symbol) # pyright: ignore
    return symbol_info.trade_tick_value * (get_pip_size(symbol) /
                                           symbol_info.trade_tick_size)


class EntryMaker(abc.ABC):
    @abc.abstractmethod
    def make_entry(self, **kwargs) -> tuple[float, float, float]:
        ...



class EntryMakerEx003(EntryMaker):
    def make_entry(self, **kwargs) -> tuple[float, float, float]:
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
        atr_offset: float =             kwargs["atr_offset"]
        atr_value: float =              kwargs["atr_value"]
        entry_price: float =            kwargs["entry_price"]
        reward_mul: float =             kwargs["reward_mul"]
        trade_type: types.TrendType = (
                kwargs.get("trade_type", types.TrendType.RANGING))

        if not isinstance(trade_type, types.TrendType):
            raise TypeError(
                f"trade_type must be types.TrendType, got {type(trade_type).__name__}")

        # Initialize returned values
        stop_loss: float =      0.0
        take_profit: float =    0.0 

        # Calculate entry
        match trade_type:
            case types.TrendType.BULLISH:
                stop_loss = entry_price - (atr_value + atr_offset)
                take_profit = entry_price + (atr_value + atr_offset) * reward_mul
            case types.TrendType.BEARISH:
                stop_loss = entry_price + (atr_value + atr_offset)
                take_profit = entry_price - (atr_value + atr_offset) * reward_mul
            case types.TrendType.RANGING:
                raise Exception("Cannot enter trade if types.TrendType is RANGING")
            case _:
                raise Exception(f"Invalid types.TrendType {trade_type}")

        return (entry_price, stop_loss, take_profit)
