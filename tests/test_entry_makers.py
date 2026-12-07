import pytest

from typing import Tuple

from ..trade_simulator import TrendType
from ..utils import EntryMakerEx003


class TestEntryMakerEx003:
    @pytest.fixture
    def entry_maker(self):
        """Creates a fresh EntryMakerEx003 instance."""
        return EntryMakerEx003()

    @pytest.fixture
    def bullish_kwargs(self):
        """Provides valid parameters for a bullish entry."""
        return {
            "entry_price": 1.1000,
            "atr_value": 0.0020,
            "reward_mul": 2.0,
            "atr_offset": 0.0005,
            "trade_type": TrendType.BULLISH,
        }

    @pytest.fixture
    def bearish_kwargs(self):
        """Provides valid parameters for a bearish entry."""
        return {
            "entry_price": 1.1000,
            "atr_value": 0.0020,
            "reward_mul": 2.0,
            "atr_offset": 0.0005,
            "trade_type": TrendType.BEARISH,
        }

    # --------------------------------------------------
    # BULLISH ENTRY TESTS
    # --------------------------------------------------

    def test_bullish_entry_calculation(
        self, entry_maker, bullish_kwargs
    ):
        """Checks whether bullish SL and TP are calculated correctly."""
        result = entry_maker.make_entry(**bullish_kwargs)

        expected = (
            1.1000,
            1.0975,
            1.1050
        )

        assert result == pytest.approx(expected)

    # --------------------------------------------------
    # BEARISH ENTRY TESTS
    # --------------------------------------------------

    def test_bearish_entry_calculation(
        self, entry_maker, bearish_kwargs
    ):
        """Checks whether bearish SL and TP are calculated correctly."""
        result = entry_maker.make_entry(**bearish_kwargs)

        expected = (
            1.1000,
            1.1025,
            1.0950
        )

        assert result == pytest.approx(expected)

    # --------------------------------------------------
    # RETURN TYPE TESTS
    # --------------------------------------------------

    def test_returns_tuple(self, entry_maker, bullish_kwargs):
        """Ensures the function returns a tuple rather than a list."""
        result = entry_maker.make_entry(**bullish_kwargs)

        assert isinstance(result, tuple)

    def test_returns_exactly_three_values(
        self, entry_maker, bullish_kwargs
    ):
        """Ensures the returned tuple contains exactly three values."""
        result = entry_maker.make_entry(**bullish_kwargs)

        assert len(result) == 3

    def test_returns_float_values(
        self, entry_maker, bullish_kwargs
    ):
        """Ensures entry, stop-loss, and take-profit are floats."""
        result = entry_maker.make_entry(**bullish_kwargs)

        assert all(isinstance(value, float) for value in result)

    # --------------------------------------------------
    # PARAMETER VALIDATION TESTS
    # --------------------------------------------------

    def test_missing_parameter_raises_key_error(
        self, entry_maker, bullish_kwargs
    ):
        """Missing required parameters must raise KeyError."""
        bullish_kwargs.pop("atr_offset")

        with pytest.raises(KeyError):
            entry_maker.make_entry(**bullish_kwargs)

    @pytest.mark.skip(reason="Shouldn't care if there's extra parameters.")
    def test_unexpected_parameter_raises_key_error(
        self, entry_maker, bullish_kwargs
    ):
        """Unexpected keyword arguments must raise KeyError."""
        bullish_kwargs["unexpected_parameter"] = 123.0

        with pytest.raises(KeyError):
            entry_maker.make_entry(**bullish_kwargs)

    def test_parameter_mismatch_raises_key_error(self, entry_maker):
        """
        Supplying incorrect parameter names must raise KeyError.

        This specifically tests a combination of missing and
        unexpected parameters.
        """
        incorrect_kwargs = {
            "entry_price": 1.1000,
            "atr_value": 0.0020,
            "reward_multiplier": 2.0,
            "atr_offset": 0.0005,
            "trade_type": TrendType.BULLISH,
        }

        with pytest.raises(KeyError):
            entry_maker.make_entry(**incorrect_kwargs)

    def test_empty_parameters_raise_key_error(self, entry_maker):
        """Calling make_entry without parameters must raise KeyError."""
        with pytest.raises(KeyError):
            entry_maker.make_entry()

    # --------------------------------------------------
    # TRADE TYPE TESTS
    # --------------------------------------------------

    def test_ranging_trade_raises_exception(
        self, entry_maker, bullish_kwargs
    ):
        """Ranging trades must not produce an entry."""
        bullish_kwargs["trade_type"] = TrendType.RANGING

        with pytest.raises(Exception, match="Cannot enter trade"):
            entry_maker.make_entry(**bullish_kwargs)

    def test_invalid_trade_type_raises_error(
        self, entry_maker, bullish_kwargs
    ):
        """Unsupported trade types must not silently produce invalid entries."""
        bullish_kwargs["trade_type"] = "INVALID"

        with pytest.raises(Exception):
            entry_maker.make_entry(**bullish_kwargs)
