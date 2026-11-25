import pandas as pd
import pytest

from ..trade_simulator import SignalEvaluator, TrendType


@pytest.fixture
def evaluator():
    """Provides a fresh SignalEvaluator instance."""
    return SignalEvaluator()


# --------------------------------------------------
# BULLISH TRADE TESTS
# --------------------------------------------------

def test_bullish_stop_loss(evaluator):
    """A bullish trade must lose when its low reaches the stop-loss."""
    candles = pd.DataFrame({
        "high": [1.1020],
        "low": [1.0940],
        "close": [1.0960]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.BULLISH
    )

    assert result == 0


def test_bullish_take_profit(evaluator):
    """A bullish trade must win when its high reaches the take-profit."""
    candles = pd.DataFrame({
        "high": [1.1100],
        "low": [1.0980],
        "close": [1.1080]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.BULLISH
    )

    assert result == 1


def test_bullish_expiration_winning(evaluator):
    """A bullish trade must win if its final close exceeds the exit threshold."""
    candles = pd.DataFrame({
        "high": [1.1020, 1.1030],
        "low": [1.0990, 1.1010],
        "close": [1.1010, 1.1060]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.BULLISH,
        exit_threshold=1.0
    )

    assert result == 1


def test_bullish_expiration_losing(evaluator):
    """A bullish trade must lose if its final close fails the exit threshold."""
    candles = pd.DataFrame({
        "high": [1.1020, 1.1040],
        "low": [1.0990, 1.1000],
        "close": [1.1010, 1.1040]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.BULLISH,
        exit_threshold=1.0
    )

    assert result == 0


# --------------------------------------------------
# BEARISH TRADE TESTS
# --------------------------------------------------

def test_bearish_stop_loss(evaluator):
    """A bearish trade must lose when its high reaches the stop-loss."""
    candles = pd.DataFrame({
        "high": [1.1060],
        "low": [1.0980],
        "close": [1.1040]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.1050,
        take_profit=1.0900,
        trade_window=candles,
        trade_type=TrendType.BEARISH
    )

    assert result == 0


def test_bearish_take_profit(evaluator):
    """A bearish trade must win when its low reaches the take-profit."""
    candles = pd.DataFrame({
        "high": [1.1020],
        "low": [1.0900],
        "close": [1.0920]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.1050,
        take_profit=1.0900,
        trade_window=candles,
        trade_type=TrendType.BEARISH
    )

    assert result == 1


def test_bearish_expiration_winning(evaluator):
    """A bearish trade must win if its final close passes the exit threshold."""
    candles = pd.DataFrame({
        "high": [1.1010, 1.0990],
        "low": [1.0980, 1.0940],
        "close": [1.0990, 1.0940]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.1050,
        take_profit=1.0900,
        trade_window=candles,
        trade_type=TrendType.BEARISH,
        exit_threshold=1.0
    )

    assert result == 1


def test_bearish_expiration_losing(evaluator):
    """A bearish trade must lose if its final close fails the exit threshold."""
    candles = pd.DataFrame({
        "high": [1.1010, 1.1000],
        "low": [1.0980, 1.0960],
        "close": [1.0990, 1.0960]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.1050,
        take_profit=1.0900,
        trade_window=candles,
        trade_type=TrendType.BEARISH,
        exit_threshold=1.0
    )

    assert result == 0


# --------------------------------------------------
# CRITICAL EDGE CASES
# --------------------------------------------------

def test_stop_loss_has_priority_when_both_are_hit(evaluator):
    """
    If SL and TP are reached within the same candle,
    the evaluator must apply its conservative SL-first rule.
    """
    candles = pd.DataFrame({
        "high": [1.1110],
        "low": [1.0940],
        "close": [1.1000]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.BULLISH
    )

    assert result == 0


def test_first_hit_determines_trade_outcome(evaluator):
    """A previously hit SL must not be ignored because of a later TP."""
    candles = pd.DataFrame({
        "high": [1.1020, 1.1110],
        "low": [1.0940, 1.1000],
        "close": [1.0960, 1.1100]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.BULLISH
    )

    assert result == 0


def test_empty_trade_window_raises_error(evaluator):
    """An empty window must not silently produce a losing trade."""
    candles = pd.DataFrame(columns=["high", "low", "close"])

    with pytest.raises(ValueError):
        evaluator.simulate(
            entry_price=1.1000,
            stop_loss=1.0950,
            take_profit=1.1100,
            trade_window=candles,
            trade_type=TrendType.BULLISH
        )


def test_missing_required_column_raises_error(evaluator):
    """Missing OHLC data must not silently produce an incorrect label."""
    candles = pd.DataFrame({
        "high": [1.1020],
        "close": [1.1010]
    })

    with pytest.raises(KeyError):
        evaluator.simulate(
            entry_price=1.1000,
            stop_loss=1.0950,
            take_profit=1.1100,
            trade_window=candles,
            trade_type=TrendType.BULLISH
        )


def test_ranging_trade_returns_zero(evaluator):
    """Ranging trades must not be classified as bullish or bearish wins."""
    candles = pd.DataFrame({
        "high": [1.1100],
        "low": [1.0900],
        "close": [1.1050]
    })

    result = evaluator.simulate(
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        trade_window=candles,
        trade_type=TrendType.RANGING
    )

    assert result == 0
