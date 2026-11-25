"""
Test cases for ParameterParser found in utils.py
"""
import pytest
from ..utils import ParameterParser


@pytest.fixture
def parser():
    """Provides a ParameterParser instance for testing."""
    return ParameterParser()


def test_parse_params_converts_string_values(parser):
    """Verify that string parameter values are converted into integer lists."""
    params = {
        "fast_sma": "1-5",
        "slow_sma": "10-15"
    }

    result = parser.parse_params(params)

    assert result == {
        "fast_sma": [1, 2, 3, 4, 5],
        "slow_sma": [10, 11, 12, 13, 14, 15]
    }


def test_parse_params_preserves_non_string_values(parser):
    """Verify that non-string parameter values remain unchanged."""
    params = {
        "period": 14,
        "threshold": 0.5,
        "enabled": True,
        "values": [1, 2, 3]
    }

    result = parser.parse_params(params)

    assert result == params


def test_parse_params_handles_mixed_values(parser):
    """Verify that only string values are parsed in a dictionary containing mixed types."""
    params = {
        "fast_sma": "1-5",
        "slow_sma": 20,
        "threshold": 0.5,
        "enabled": True
    }

    result = parser.parse_params(params)

    assert result == {
        "fast_sma": [1, 2, 3, 4, 5],
        "slow_sma": 20,
        "threshold": 0.5,
        "enabled": True
    }


def test_parse_params_preserves_original_dictionary(parser):
    """Verify that parsing does not modify the original dictionary."""
    params = {
        "fast_sma": "1-5",
        "slow_sma": 20
    }

    original = params.copy()

    parser.parse_params(params)

    assert params == original


def test_parse_params_returns_new_dictionary(parser):
    """Verify that parsing returns a different dictionary object."""
    params = {"fast_sma": "1-5"}

    result = parser.parse_params(params)

    assert result is not params


def test_parse_params_handles_empty_dictionary(parser):
    """Verify that an empty dictionary produces an empty dictionary."""
    params = {}

    result = parser.parse_params(params)

    assert result == {}


def test_parse_string_converts_range(parser):
    """Verify that a numeric range string is converted into an integer list."""
    result = parser.parse_string("1-5")

    assert result == [1, 2, 3, 4, 5]


def test_parse_string_converts_single_number(parser):
    """Verify that a string containing a single number is parsed correctly."""
    result = parser.parse_string("5")

    assert result == [5]


def test_parse_string_converts_multiple_ranges(parser):
    """Verify that comma-separated ranges and numbers are parsed correctly."""
    result = parser.parse_string("1-3,5,8-10")

    assert result == [1, 2, 3, 5, 8, 9, 10]


def test_parse_string_raises_error_for_invalid_input(parser):
    """Verify that invalid range strings raise an exception."""
    with pytest.raises(Exception):
        parser.parse_string("invalid")
