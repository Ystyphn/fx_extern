"""
This file contains test cases for the helper functions defined in ../parameter_optimizers.py
"""
import pytest

import pandas as pd

from .. import parameter_optimizers as po



class TestChooseParameterOptimizer:
    def test_choose_parameter_optimizer_returns_valid_optimizers(self):
        candles_df: pd.DataFrame =  pd.DataFrame()
        strategy_name =             "SMACrossover"
        version =                   0
        fake_kwargs =               {}
        optimizer_strategy =        po.choose_parameter_optimizer(candles_df, 
                                                                  strategy_name, 
                                                                  version, 
                                                                  **fake_kwargs)
        assert isinstance(optimizer_strategy, po.Ex003Optimizer)

    @pytest.mark.parametrize("parameters", [
        ({'strategy_name': "Something1", "version": 32},
         {'strategy_name': "SMACrossover", "version": 3})
    ])
    def test_choose_parameter_optimizer_raises_invalid_optimizers(self, parameters):
        with pytest.raises(Exception):
            candles_df: pd.DataFrame =  pd.DataFrame()
            strategy_name =             parameters['strategy_name']
            version =                   parameters['version']
            fake_kwargs =               {}
            optimizer_strategy =        po.choose_parameter_optimizer(candles_df, 
                                                                      strategy_name, 
                                                                      version, 
                                                                      **fake_kwargs)
