import MetaTrader5 as mt5


def log_order_result(result):
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        result_dict: dict = result._asdict()
        for field in result_dict.keys():
            print(f"{field} = {result_dict[field]}")
            if field == 'request':
                trade_request_dict: dict = result_dict[field]._asdict()
                for tradereq_field in trade_request_dict:
                    print(f"trade_request: {tradereq_field} = {trade_request_dict[tradereq_field]}")
        print(f"Error: {mt5.last_error()}") # pyright: ignore
    else:
        print("Order sent success")
