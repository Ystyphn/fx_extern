"""
Test file for CombinationGenerator declared in extern/utils.py
"""
import pytest
from sklearn.model_selection import ParameterGrid

from ..utils import CombinationGenerator


@pytest.fixture
def params():
    """
    Provides sample parameters for generating combinations.
    """
    return {
        "fast_sma_period": [3, 5],
        "slow_sma_period": [9, 12],
        "atr_period": [14, 21]
    }


@pytest.fixture
def generator(params):
    """
    Provides an initialized CombinationGenerator instance
    containing the sample parameter combinations.
    """
    generator = CombinationGenerator()
    generator.generate_combination(params)
    return generator


# ---------------------------------------------------------
# generate_combination()
# ---------------------------------------------------------

def test_generate_combination_returns_correct_number(generator):
    """
    Tests whether generate_combination generates the correct
    number of parameter combinations.
    """
    assert len(generator._param_combination) == 8


def test_generate_combination_returns_correct_combinations(params, generator):
    """
    Tests whether generate_combination produces the same
    combinations as sklearn's ParameterGrid.
    """
    expected = list(ParameterGrid(params))

    assert generator._param_combination == expected


def test_generate_combination_with_single_parameter():
    """
    Tests whether generate_combination correctly handles
    parameter dictionaries containing only one parameter.
    """
    generator = CombinationGenerator()

    generator.generate_combination({
        "atr_period": [14, 21, 28]
    })

    assert generator._param_combination == [
        {"atr_period": 14},
        {"atr_period": 21},
        {"atr_period": 28}
    ]


def test_generate_combination_with_empty_parameters():
    """
    Tests whether generate_combination correctly handles
    an empty parameter dictionary.

    ParameterGrid produces one empty combination when given
    an empty parameter dictionary.
    """
    generator = CombinationGenerator()
    generator.generate_combination({})

    assert generator._param_combination == [{}]


# ---------------------------------------------------------
# __getitem__()
# ---------------------------------------------------------

def test_getitem_returns_correct_combination(generator):
    """
    Tests whether __getitem__ correctly retrieves a parameter
    combination using its corresponding index.
    """
    assert generator[0] == {
        "atr_period": 14,
        "fast_sma_period": 3,
        "slow_sma_period": 9
    }


def test_getitem_supports_negative_indexing(generator):
    """
    Tests whether __getitem__ supports negative indexing
    to retrieve combinations from the end of the list.
    """
    assert generator[-1] == {
        "atr_period": 21,
        "fast_sma_period": 5,
        "slow_sma_period": 12
    }


def test_getitem_raises_index_error_for_invalid_index(generator):
    """
    Tests whether __getitem__ raises IndexError when attempting
    to retrieve a combination outside the valid index range.
    """
    with pytest.raises(IndexError):
        generator[8]


# ---------------------------------------------------------
# is_empty()
# ---------------------------------------------------------

def test_is_empty_returns_true_when_parameters_are_empty():
    """
    Tests whether is_empty returns True when the parameter
    combination list has not been initialized.
    """
    generator = CombinationGenerator()
    generator._param_combination = []

    assert generator.is_empty() is True


def test_is_empty_returns_false_when_parameters_exist(generator):
    """
    Tests whether is_empty returns False when parameter
    combinations have been generated.
    """
    assert generator.is_empty() is False


# ---------------------------------------------------------
# __iter__()
# ---------------------------------------------------------

def test_iter_returns_generator_instance(generator):
    """
    Tests whether __iter__ returns the CombinationGenerator
    instance itself as its iterator.
    """
    assert iter(generator) is generator


# ---------------------------------------------------------
# __next__()
# ---------------------------------------------------------

def test_next_returns_first_combination(generator):
    """
    Tests whether __next__ returns the first parameter
    combination when iteration begins.
    """
    expected = {
        "atr_period": 14,
        "fast_sma_period": 3,
        "slow_sma_period": 9
    }

    assert next(generator) == expected


def test_next_increments_current_index(generator):
    """
    Tests whether __next__ increments the current index
    after retrieving a parameter combination.
    """
    next(generator)

    assert generator._current_index == 1


def test_next_returns_combinations_sequentially(generator):
    """
    Tests whether __next__ retrieves parameter combinations
    sequentially without skipping or repeating combinations.
    """
    expected = list(ParameterGrid({
        "fast_sma_period": [3, 5],
        "slow_sma_period": [9, 12],
        "atr_period": [14, 21]
    }))

    for combination in expected:
        assert next(generator) == combination


def test_next_raises_stop_iteration_when_exhausted(generator):
    """
    Tests whether __next__ raises StopIteration when all
    parameter combinations have been retrieved.
    """
    for _ in generator._param_combination:
        next(generator)

    with pytest.raises(StopIteration):
        next(generator)


def test_next_raises_exception_when_parameters_are_uninitialized():
    """
    Tests whether __next__ raises an Exception when the parameter
    combination list is empty.
    """
    generator = CombinationGenerator()
    generator._param_combination = []

    with pytest.raises(
        Exception,
        match="Parameter list is not initialized!"
    ):
        next(generator)


# ---------------------------------------------------------
# reset()
# ---------------------------------------------------------

def test_reset_resets_current_index(generator):
    """
    Tests whether reset restores the current index to zero,
    allowing iteration to begin again.
    """
    next(generator)
    next(generator)

    generator.reset()

    assert generator._current_index == 0


def test_iteration_restarts_after_reset(generator):
    """
    Tests whether iteration returns the first parameter
    combination again after reset is called.
    """
    expected = generator[0]

    next(generator)
    next(generator)

    generator.reset()

    assert next(generator) == expected


# ---------------------------------------------------------
# for loop compatibility
# ---------------------------------------------------------

def test_for_loop_iterates_through_all_combinations(generator):
    """
    Tests whether CombinationGenerator supports Python's
    for loop and retrieves every parameter combination.
    """
    expected = list(ParameterGrid({
        "fast_sma_period": [3, 5],
        "slow_sma_period": [9, 12],
        "atr_period": [14, 21]
    }))

    result = []

    for combination in generator:
        result.append(combination)

    assert result == expected


def test_for_loop_does_not_return_duplicate_combinations(generator):
    """
    Tests whether iterating through CombinationGenerator
    produces unique parameter combinations.
    """
    result = list(generator)

    assert len(result) == len(set(
        tuple(sorted(combination.items()))
        for combination in result
    ))
