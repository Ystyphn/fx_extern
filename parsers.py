import argparse
import intranges

import datetime as dt



def parse_args_std(prog: str,
                   desc: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
            prog="EURUSD SMA Crossover",
            description="A simple SMA Crossover EA")
    parser.add_argument('-c', '--config')
    return parser.parse_args()



def parse_date(date: str) -> dt.datetime:
    if date.lower() == 'now':
        return dt.datetime.now()
    return dt.datetime.strptime(date, "%m/%d/%Y %H:%M")



def parse_date_range(start_date_str: str,
                     end_date_str: str) -> tuple[dt.datetime, dt.datetime]:
    start_date: dt.datetime = parse_date(start_date_str)
    split_end_date: list[str] = end_date_str.split(" ")
    if len(split_end_date) > 1: # If the end date is splitted
        match split_end_date[1].lower(): # get modifier
            case "week" | "weeks":
                weekly_delta: dt.timedelta = (
                    dt.timedelta(weeks=int(split_end_date[0])))
                end_date: dt.datetime = start_date - weekly_delta
                return start_date, end_date
            case _:
                raise ValueError(
                    f"Date modifier {split_end_date[1]} was unsupported...")
    end_date: dt.datetime = parse_date(end_date_str)
    return start_date, end_date



def parse_params(params: dict) -> dict:
    new_params = params.copy()
    keys: list = list(new_params.keys())
    for key in keys:
        if isinstance(params[key], str):
            value = params[key]
            new_params[key] = intranges.parse(value)
    return new_params



class ParameterParser:
    """
    Parse string based parameters into python readable values.
    """
    def parse_params(self, params: dict) -> dict:
        new_params = params.copy()
        keys: list = list(new_params.keys())
        for key in keys:
            if isinstance(params[key], str):
                value = params[key]
                new_params[key] = intranges.parse(value)
        return new_params


    def parse_string(self, value: str):
        return intranges.parse(value)
