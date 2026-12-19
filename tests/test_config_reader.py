import pathlib
import pytest

from ..config_reader import ConfigReader


class TestConfigReader:
    """Tests for the ConfigReader constructor."""

    @pytest.fixture
    def config_path(self) -> pathlib.Path:
        """Return the path to the fake TOML configuration."""
        return pathlib.Path("config/fake_params.toml")

    def test_constructor(self, config_path):
        """Test that the constructor reads and assigns all TOML parameters."""
        reader = ConfigReader(config_path)

        assert reader.toml_path == config_path

        assert reader.strategy_parameter == {
            "fast_sma_list": "15-20",
            "slow_sma_list": "30-50",
            "atr_list": "1-14",
            "atr_log_lag_list": "1-2",
        }

        assert reader.entry_parameter == {
            "atr_offset": 0.0002,
            "reward_mul": 2.25,
            "trade_duration": 24,
        }

        assert reader.reporting_parameter == {
            "save_results": True,
            "top_n": 10,
            "winrate_threshold": 20,
            "filename": "third_quarter_smaV0.csv",
        }

    def test_constructor_accepts_string_path(self, config_path):
        """Test that the constructor accepts a string path."""
        reader = ConfigReader(str(config_path))

        assert reader.toml_path == str(config_path)
        assert reader.strategy_parameter["fast_sma_list"] == "15-20"
