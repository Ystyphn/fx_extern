import pandas as pd
import pytest
from unittest.mock import Mock, call

from .. import parameter_optimizers as optimizer_module
from .. import utils

from ..parameter_optimizers import Ex003Optimizer


class ConcreteEx003Optimizer(Ex003Optimizer):
    """
    Concrete implementation used for testing Ex003Optimizer.
    """

    def create_signals(self, *args, **kwargs):
        """
        Implement the abstract method required by ParameterOptimizer.
        """
        pass


def make_optimizer():
    """
    Create an Ex003Optimizer instance with a minimal candle dataset.
    """
    candles_df = pd.DataFrame({
        "time": pd.date_range(
            start="2026-01-01",
            periods=3,
            freq="15min"
        ),
        "open": [1.1000, 1.1010, 1.1020],
        "high": [1.1010, 1.1020, 1.1030],
        "low": [1.0990, 1.1000, 1.1010],
        "close": [1.1005, 1.1015, 1.1025]
    })

    optimizer = ConcreteEx003Optimizer(candles_df)

    optimizer.params = {
        "trade_duration": 24
    }

    optimizer._result_pool = []

    return optimizer


class TestAddIndicators:
    """
    Test suite for Ex003Optimizer.add_indicators().
    """

    def test_add_indicators(self):
        """
        Verify that the appropriate indicators are added using
        their corresponding parameters and column names.
        """
        optimizer = make_optimizer()

        expected_df = pd.DataFrame({
            "time": [1, 2, 3],
            "fast_sma": [1.1, 1.2, 1.3]
        })

        applier = Mock()
        applier.add_sma.return_value = applier
        applier.add_atr.return_value = applier
        applier.add_atr_log_return.return_value = applier
        applier.get_data.return_value = expected_df

        optimizer._indicator_applier = applier

        result = optimizer.add_indicators(
            fast_sma_period=3,
            slow_sma_period=9,
            atr_period=3,
            atr_log_lag=5
        )

        assert result is expected_df

        assert applier.add_sma.call_args_list == [
            call(3, "fast_sma"),
            call(9, "slow_sma")
        ]

        applier.add_atr.assert_called_once_with(
            3, "atr"
        )

        applier.add_atr_log_return.assert_called_once_with(
            3, 5, "atr_log_return"
        )

        applier.get_data.assert_called_once_with()


class TestEvaluateCombination:
    """
    Test suite for Ex003Optimizer.evaluate_combination().
    """

    def test_evaluate_combination(self, monkeypatch):
        """
        Verify that a parameter combination passes through the
        indicator, signal, evaluation, and result-recording stages.
        """
        optimizer = make_optimizer()

        combination = {
            "fast_sma_period": 3,
            "slow_sma_period": 9,
            "atr_period": 3,
            "atr_log_lag": 5
        }

        modded_data = pd.DataFrame({
            "time": [1, 2, 3]
        })

        signals_df = pd.DataFrame({
            "long_signal": [0, 1, 0],
            "short_signal": [0, 0, 0]
        })

        outcomes_df = pd.DataFrame({
            "long_outcome": [0, 1, 0],
            "short_outcome": [0, 0, 0]
        })

        trade_result = Mock()

        optimizer._indicator_applier.reset = Mock()

        optimizer.add_indicators = Mock(
            return_value=modded_data
        )

        optimizer._signal_creator.make_signals = Mock(
            return_value=signals_df
        )

        optimizer.evaluate_signals = Mock(
            return_value=outcomes_df
        )

        trade_result_constructor = Mock(
            return_value=trade_result
        )

        monkeypatch.setattr(
            optimizer_module.reporting,
            "TradeResult",
            trade_result_constructor
        )

        optimizer.evaluate_combination(combination)

        optimizer._indicator_applier.reset.assert_called_once_with()

        optimizer.add_indicators.assert_called_once_with(
            **combination
        )

        optimizer._signal_creator.make_signals.assert_called_once_with(
            modded_data
        )

        optimizer.evaluate_signals.assert_called_once_with(
            optimizer.candles_df,
            signals_df,
            **optimizer.params
        )

        trade_result_constructor.assert_called_once_with(
            signals_df,
            outcomes_df,
            combination
        )

        assert optimizer._result_pool == [trade_result]


class TestMakeEntry:
    """
    Test suite for Ex003Optimizer.make_entry().
    """

    def test_make_entry(self):
        """
        Verify that the ATR value corresponding to the supplied index
        is retrieved and passed to the entry maker.
        """
        optimizer = make_optimizer()

        indicator_data = pd.DataFrame({
            "atr": [0.0002, 0.0003, 0.0004]
        })

        optimizer._indicator_applier.get_data = Mock(
            return_value=indicator_data
        )

        expected_result = (
            1.1000,
            1.0990,
            1.1020
        )

        optimizer._entry_maker.make_entry = Mock(
            return_value=expected_result
        )

        result = optimizer.make_entry(
            entry_price=1.1000,
            index=1,
            multiplier=2
        )

        optimizer._indicator_applier.get_data.assert_called_once_with()

        optimizer._entry_maker.make_entry.assert_called_once_with(
            entry_price=1.1000,
            atr_value=0.0003,
            index=1,
            multiplier=2
        )

        assert result == expected_result


class TestOptimize:
    """
    Test suite for Ex003Optimizer.optimize().
    """

    def test_optimize(self, monkeypatch):
        """
        Verify that parameter permutations are generated and every
        combination is submitted to the multiprocessing pool.
        """
        optimizer = make_optimizer()

        optimizer.params = {
            "fast_sma_list": [3, 5],
            "slow_sma_list": [9, 12],
            "atr_list": [3, 5],
            "atr_log_lag_list": [5, 10]
        }

        combinations = [
            {"fast_sma_period": 3},
            {"fast_sma_period": 5},
            {"fast_sma_period": 3, "slow_sma_period": 12}
        ]

        generator = Mock(spec=utils.CombinationGenerator)

        generator.__len__ = Mock(return_value=len(combinations))
        generator.__iter__ = Mock(return_value=iter(combinations))

        optimizer._combination_generator = generator
        optimizer.evaluate_combination = Mock()

        class FakePool:
            """
            Fake multiprocessing pool for testing.
            """

            def __init__(self, processes):
                """
                Initialize the fake pool.
                """
                self.processes = processes

            def __enter__(self):
                """
                Return the fake pool.
                """
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                """
                Exit the fake pool context.
                """
                pass

            def imap_unordered(self, function, iterable):
                """
                Execute the submitted function over the iterable.
                """
                return map(function, iterable)

        monkeypatch.setattr(
            optimizer_module,
            "Pool",
            FakePool
        )

        monkeypatch.setattr(
            optimizer_module,
            "tqdm",
            lambda iterable, **kwargs: iterable
        )

        optimizer.optimize()

        expected_params = {
            "fast_sma_period": [3, 5],
            "slow_sma_period": [9, 12],
            "atr_period": [3, 5],
            "atr_log_lag": [5, 10]
        }

        generator.generate_combination.assert_called_once_with(
            expected_params
        )

        assert optimizer.evaluate_combination.call_args_list == [
            call(combination) for combination in combinations
        ]

        assert optimizer.evaluate_combination.call_count == len(combinations)
