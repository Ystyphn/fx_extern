import typing

import MetaTrader5 as mt5

from . import (logging,
               types)



def send_buy_order(symbol: str,
                   lot_size: float,
                   entry: float,
                   sl: float,
                   tp: float,
                   order_type: int,
                   magic: int | None = None):

    symbol_info = mt5.symbol_info(symbol) # pyright: ignore
    if symbol_info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
        raise RuntimeError(f"{symbol} disables trading") 

    match order_type:
        case mt5.ORDER_TYPE_BUY:
            action = mt5.TRADE_ACTION_DEAL
            tick: types.TickData = mt5.symbol_info_tick(symbol) #pyright: ignore
            price = tick.ask

        case mt5.ORDER_TYPE_BUY_LIMIT:
            action = mt5.TRADE_ACTION_PENDING
            price = entry

        case _:
            raise ValueError(
                f"{order_type} is currently unsupported..."
            )

    order = Order(
        symbol=symbol,
        volume=lot_size,
        order_type=order_type,
        price=price,
        sl=sl,
        tp=tp,
        magic=magic,
        action=action,
    )
    
    result = mt5.order_send(order.get_as_request()) # pyright: ignore
    logging.log_order_result(result)


def send_sell_order(symbol: str,
                    lot_size: float,
                    entry: float,
                    sl: float,
                    tp: float,
                    order_type: int,
                    magic: int | None = None):

    symbol_info = mt5.symbol_info(symbol) # pyright: ignore
    if symbol_info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
        raise RuntimeError(f"{symbol} disables trading")

    match order_type:
        case mt5.ORDER_TYPE_SELL:
            action = mt5.TRADE_ACTION_DEAL
            tick: types.TickData = mt5.symbol_info_tick(symbol) # pyright: ignore
            price = tick.bid

        case mt5.ORDER_TYPE_SELL_LIMIT:
            action = mt5.TRADE_ACTION_PENDING
            price = entry

        case _:
            raise ValueError(
                f"{order_type} is currently unsupported..."
            )

    order = Order(
        symbol=symbol,
        volume=lot_size,
        order_type=order_type,
        price=price,
        sl=sl,
        tp=tp,
        magic=magic,
        action=action,
    )

    result = mt5.order_send(order.get_as_request()) # pyright: ignore
    logging.log_order_result(result)


class TickData(typing.Protocol):
    time: int
    bid: float
    ask: float
    last: float
    volume: float
    time_msc: int
    flags: int
    volume_real: float


class Order:
    def __init__(self,
                 symbol: str,
                 volume: float,
                 order_type: int,
                 price: float,
                 sl: float,
                 tp: float,
                 magic: int | None =    None,
                 deviation: int =       5,
                 action: int =          mt5.TRADE_ACTION_DEAL,
                 comment: str =         "Python script open",
                 type_time: int =       mt5.ORDER_TIME_GTC,
                 type_filling: int =    mt5.ORDER_FILLING_RETURN):
        self.symbol: str =          symbol
        self.volume: float =        volume
        self.order_type: int =      order_type
        self.price: float =         price
        self.sl: float =            sl
        self.tp: float =            tp
        self.magic: int | None =    magic
        self.deviation: int =       deviation
        self.action: int =          action
        self.comment: str =         comment
        self.type_time: int =       mt5.ORDER_TIME_GTC
        self.type_filling: int =    mt5.ORDER_FILLING_RETURN

    def get_as_request(self) -> dict:
        request = {
            'symbol': self.symbol,
            'volume': self.volume,
            'type': self.order_type,
            'price': self.price,
            'sl': self.sl,
            'tp': self.tp,
            'deviation': self.deviation,
            'action': self.action,
            'comment': self.comment,
            'type_time': self.type_time,
            'type_filling': self.type_filling,
        }

        if self.magic is not None:
            request['magic'] = self.magic

        return request
