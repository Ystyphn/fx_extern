import enum
import typing

import datetime as dt



# ENUMERATIONS
class TrendType(enum.Enum):
    BULLISH = 2
    BEARISH = 1
    RANGING = 0

class DLType(enum.Enum):
    # Used by candles downloading
    COUNT = 0
    RANGE = 1


# TYPE_DICTS
class DLParameters(typing.TypedDict):
    end_date: typing.NotRequired[str]
    n_candles: typing.NotRequired[int]
    timeframe: typing.Required[int] # MT5 timeframe
    start_date: typing.NotRequired[str]
    start_idx: typing.NotRequired[int]
    symbol: typing.Required[str]


# PROTOCOLS
class OrderProtocol(typing.Protocol):
    ticket: int
    time_setup: dt.datetime
    time_setup_msc: int
    time_expiration: int
    type: int
    type_time: int
    type_filling: int
    state: int
    magic: int
    volume_current: float
    price_open: float
    sl: float
    tp: float
    price_current: float
    symbol: str
