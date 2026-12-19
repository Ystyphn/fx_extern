import pathlib
import tomllib
import traceback
import typing



class ConfigReader:
    strategy_parameter: typing.Dict
    entry_parameter: typing.Dict
    reporting_parameter: typing.Dict

    def __init__(self, toml_path: pathlib.Path | str):
        self.toml_path = toml_path
        self._read_toml()

    def _read_toml(self):
        try:
            with open(self.toml_path, 'rb') as f:
                toml_dat = tomllib.load(f)
                self.strategy_parameter =   toml_dat['strategy_parameter']
                self.entry_parameter =      toml_dat['entry_parameter']
                self.reporting_parameter =  toml_dat['reporting_parameter']
        except FileNotFoundError as e:
            traceback.print_exception(e, limit=2)
        except KeyError as e:
            traceback.print_exception(e, limit=2)
