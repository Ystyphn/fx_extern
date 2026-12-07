from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ..reporting import TradeResult, BestResultFactory


class TestGetBest:

    # -------------------------------------------
    # Fixtures
    # -------------------------------------------

    @pytest.fixture
    def results_pool(self):
        """Create TradeResult mocks with different winrates."""

        winrates = [75.0, 60.0, 90.0, 35.0, 50.0]

        results = []

        for winrate in winrates:
            result = MagicMock(spec=TradeResult)
            result.get_winrate.return_value = winrate
            results.append(result)

        return results

    @pytest.fixture
    def factory(self, results_pool):
        """Create a BestResultFactory using the mocked results."""
        return BestResultFactory(
            results_pool=results_pool,
            top_n=3,
            winrate_threshold=40.0
        )

    # -------------------------------------------
    # Tests
    # -------------------------------------------

    def test_returns_list(self, factory):
        """Verify that get_best returns a list."""
        result = factory.get_best()

        assert isinstance(result, list)

    def test_returns_top_n_results(self, factory, results_pool):
        """Verify that get_best returns the requested number of qualifying results."""
        result = factory.get_best()

        assert len(result) == 3
        assert result == [
            results_pool[2],
            results_pool[0],
            results_pool[1]
        ]

    def test_returns_results_in_descending_winrate_order(self, factory):
        """Verify that results are ordered from highest to lowest winrate."""
        result = factory.get_best()

        winrates = [r.get_winrate() for r in result]

        assert winrates == [90.0, 75.0, 60.0]

    def test_excludes_results_below_threshold(self, factory, results_pool):
        """Verify that results below the winrate threshold are excluded."""
        result = factory.get_best()

        assert results_pool[3] not in result
        assert results_pool[4] not in result

    def test_returns_poor_results_when_no_result_meets_threshold(self):
        """Verify that the best available poor results are returned when no result meets the threshold."""
        results = []

        for winrate in [35.0, 20.0, 30.0, 15.0]:
            result = MagicMock(spec=TradeResult)
            result.get_winrate.return_value = winrate
            results.append(result)

        factory = BestResultFactory(
            results_pool=results,
            top_n=3,
            winrate_threshold=40.0
        )

        best_results = factory.get_best()

        assert len(best_results) == 3
        assert best_results == [
            results[0],
            results[2],
            results[1]
        ]

    def test_returns_fewer_than_top_n_when_insufficient_qualifying_results(self):
        """Verify that get_best returns all qualifying results when fewer than top_n exist."""
        results = []

        for winrate in [80.0, 60.0, 30.0]:
            result = MagicMock(spec=TradeResult)
            result.get_winrate.return_value = winrate
            results.append(result)

        factory = BestResultFactory(
            results_pool=results,
            top_n=5,
            winrate_threshold=40.0
        )

        best_results = factory.get_best()

        assert len(best_results) == 2
        assert best_results == [results[0], results[1]]

    def test_does_not_modify_original_results_pool(self, factory, results_pool):
        """Verify that removing results from the working copy does not modify the original pool."""
        original_pool = results_pool.copy()

        factory.get_best()

        assert factory.results_pool == original_pool

    def test_returns_empty_list_for_empty_results_pool(self):
        """Verify that get_best returns an empty list when no results are available."""
        factory = BestResultFactory(
            results_pool=[],
            top_n=3,
            winrate_threshold=40.0
        )

        result = factory.get_best()

        assert result == []


class TestGetBestResult:

    # -------------------------------------------
    # Fixtures
    # -------------------------------------------

    @pytest.fixture
    def results(self):
        """Create TradeResult mocks with different winrates."""

        winrates = [75.0, 60.0, 90.0, 35.0]

        results = []

        for winrate in winrates:
            result = MagicMock(spec=TradeResult)
            result.get_winrate.return_value = winrate
            results.append(result)

        return results

    # -------------------------------------------
    # Tests
    # -------------------------------------------

    def test_returns_trade_result(self, results):
        """Verify that get_best_result returns a TradeResult instance."""
        factory = BestResultFactory(results)

        result = factory.get_best_result(results)

        assert result is results[2]

    def test_returns_highest_winrate_result(self, results):
        """Verify that get_best_result selects the result with the highest winrate."""
        factory = BestResultFactory(results)

        result = factory.get_best_result(results)

        assert result.get_winrate() == 90.0

    def test_returns_first_result_when_winrates_are_equal(self):
        """Verify that the first result is retained when multiple results share the highest winrate."""
        first = MagicMock(spec=TradeResult)
        first.get_winrate.return_value = 90.0

        second = MagicMock(spec=TradeResult)
        second.get_winrate.return_value = 90.0

        results = [first, second]
        factory = BestResultFactory(results) # pyright: ignore

        result = factory.get_best_result(results) # pyright: ignore

        assert result is first

    def test_returns_only_result_when_list_contains_one_result(self):
        """Verify that get_best_result returns the only available result."""
        result = MagicMock(spec=TradeResult)
        result.get_winrate.return_value = 75.0

        factory = BestResultFactory([result])

        best_result = factory.get_best_result([result])

        assert best_result is result

    def test_raises_exception_for_empty_results(self):
        """Verify that get_best_result raises an exception when given an empty list."""
        factory = BestResultFactory([])

        with pytest.raises(Exception, match="get_best_result is trying to return None"):
            factory.get_best_result([])
