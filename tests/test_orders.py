import pytest

import pandas as pd
import MetaTrader5 as mt5

from .. import (orders,
                metatrader_shortcuts as mt5_shortcuts,
                types)


@pytest.fixture
def initialize():
    mt5_shortcuts.initialize_mt5()



def test_terminal_allows_python_trading(initialize):
    terminal_info = mt5.terminal_info()  #pyright: ignore
    account_info = mt5.account_info() #pyright: ignore

    assert terminal_info.connected == True
    assert terminal_info.trade_allowed == True
    assert terminal_info.tradeapi_disabled ==  False

    assert account_info.trade_allowed == True
    assert account_info.trade_expert == True


class TestSendBuyOrder:
    def test_cannot_send_buy_stops(self, initialize):
        symbol: str = "EURUSD#"
        magic: int = 11110
        entry_ref = pd.DataFrame(
            mt5.copy_rates_from_pos( # pyright: ignore
                symbol,
                mt5.TIMEFRAME_M15,
                1,
                2))
        entry: float = entry_ref['close'].iloc[-1] + 0.0020 # Above the current price
        sl: float = entry - 0.0020
        tp: float = entry + 0.0040

        order_type = mt5.ORDER_TYPE_BUY_STOP

        with pytest.raises(ValueError, 
                           match=f"{order_type} is currently unsupported...") as pterr:
            orders.send_buy_order(
                        symbol=symbol,
                        lot_size=0.1,
                        entry=entry, 
                        sl=sl, 
                        tp=tp, 
                        order_type=order_type,
                        magic=magic)

    def test_can_send_buy_limit_order(self, initialize):
        symbol: str = "EURUSD#"
        magic: int = 11110
        entry_ref = pd.DataFrame(
            mt5.copy_rates_from_pos( # pyright: ignore
                symbol,
                mt5.TIMEFRAME_M15,
                0,
                2))
        entry: float = entry_ref['close'].iloc[-1] - 0.0020
        sl: float = entry - 0.0020
        tp: float = entry + 0.0040

        orders.send_buy_order(
            symbol=symbol,
            lot_size=0.10,
            entry=entry, 
            sl=sl, 
            tp=tp, 
            order_type=mt5.ORDER_TYPE_BUY_LIMIT,
            magic=magic)
        
        submitted_orders: list[types.OrderProtocol] | None = (
            mt5.orders_get(symbol=symbol)) # pyright: ignore

        if submitted_orders == None:
            raise RuntimeError("No submitted orders from test_buy_can_send_limit_order!")

        # Make sure there are orders already
        assert not submitted_orders is None

        target_order: types.OrderProtocol | None = None
        for order in submitted_orders:
            if order.magic == magic:
                target_order = order
                break

        assert not target_order is None
        assert target_order.price_open == entry
        assert target_order.sl == sl
        assert target_order.tp == tp

        mt5.order_send({ # pyright: ignore
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": target_order.ticket}) # pyright: ignore

    def test_raise_error_when_symbol_trading_unallowed(self, initialize):
        symbol: str = "EURUSD"
        magic: int = 11110
        entry_ref = pd.DataFrame(
            mt5.copy_rates_from_pos( # pyright: ignore
                symbol,
                mt5.TIMEFRAME_M15,
                0,
                2))
        entry: float = entry_ref['close'].iloc[-1] - 0.0020
        sl: float = entry - 0.0020
        tp: float = entry + 0.0040

        with pytest.raises(RuntimeError, 
                           match=f"{symbol} disables trading") as pyterr:
            orders.send_buy_order(
                symbol=symbol,
                lot_size=0.10,
                entry=entry, 
                sl=sl, 
                tp=tp, 
                order_type=mt5.ORDER_TYPE_BUY_LIMIT,
                magic=magic)
        
        

        submitted_orders: list[types.OrderProtocol] | None = (
            mt5.orders_get(symbol=symbol)) # pyright: ignore

        if submitted_orders == None or len(submitted_orders) == 0:
            return

        target_order: types.OrderProtocol | None = None
        for order in submitted_orders:
            if order.magic == magic:
                target_order = order
                break

        if target_order == None:
            return

        # Removes order from the broker
        mt5.order_send({ # pyright: ignore
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": target_order.ticket}) # pyright: ignore


class TestSendSellOrder:
    def test_cannot_send_sell_stops(self, initialize):
        symbol: str = "EURUSD#"
        magic: int = 11110
        entry_ref = pd.DataFrame(
            mt5.copy_rates_from_pos( # pyright: ignore
                symbol,
                mt5.TIMEFRAME_M15,
                1,
                2))
        entry: float = entry_ref['close'].iloc[-1] - 0.0020
        sl: float = entry + 0.0020
        tp: float = entry - 0.0040

        order_type = mt5.ORDER_TYPE_SELL_STOP

        with pytest.raises(
            ValueError,
            match=f"{order_type} is currently unsupported..."
        ):
            orders.send_sell_order(
                symbol=symbol,
                lot_size=0.1,
                entry=entry,
                sl=sl,
                tp=tp,
                order_type=order_type,
                magic=magic)

    def test_can_send_sell_limit_order(self, initialize):
        symbol: str = "EURUSD#"
        magic: int = 11110
        entry_ref = pd.DataFrame(
            mt5.copy_rates_from_pos( # pyright: ignore
                symbol,
                mt5.TIMEFRAME_M15,
                0,
                2))
        entry: float = entry_ref['close'].iloc[-1] + 0.0020
        sl: float = entry + 0.0020
        tp: float = entry - 0.0040

        orders.send_sell_order(
            symbol=symbol,
            lot_size=0.10,
            entry=entry,
            sl=sl,
            tp=tp,
            order_type=mt5.ORDER_TYPE_SELL_LIMIT,
            magic=magic)

        submitted_orders: list[types.OrderProtocol] | None = (
            mt5.orders_get(symbol=symbol)) # pyright: ignore

        if submitted_orders == None:
            raise RuntimeError(
                "No submitted orders from test_can_send_sell_limit_order!")

        assert not submitted_orders is None

        target_order: types.OrderProtocol | None = None
        for order in submitted_orders:
            if order.magic == magic:
                target_order = order
                break

        assert not target_order is None
        assert target_order.price_open == entry
        assert target_order.sl == sl
        assert target_order.tp == tp

        mt5.order_send({ # pyright: ignore
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": target_order.ticket}) # pyright: ignore

    def test_raise_error_when_symbol_trading_unallowed(self, initialize):
        symbol: str = "EURUSD"
        magic: int = 11110
        entry_ref = pd.DataFrame(
            mt5.copy_rates_from_pos( # pyright: ignore
                symbol,
                mt5.TIMEFRAME_M15,
                0,
                2))
        entry: float = entry_ref['close'].iloc[-1] + 0.0020
        sl: float = entry + 0.0020
        tp: float = entry - 0.0040

        with pytest.raises(
            RuntimeError,
            match=f"{symbol} disables trading"
        ):
            orders.send_sell_order(
                symbol=symbol,
                lot_size=0.10,
                entry=entry,
                sl=sl,
                tp=tp,
                order_type=mt5.ORDER_TYPE_SELL_LIMIT,
                magic=magic)

        submitted_orders: list[types.OrderProtocol] | None = (
            mt5.orders_get(symbol=symbol)) # pyright: ignore

        if submitted_orders == None or len(submitted_orders) == 0:
            return

        target_order: types.OrderProtocol | None = None
        for order in submitted_orders:
            if order.magic == magic:
                target_order = order
                break

        if target_order == None:
            return

        # Removes order from the broker
        mt5.order_send({ # pyright: ignore
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": target_order.ticket}) # pyright: ignore
