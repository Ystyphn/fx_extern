import MetaTrader5 as mt5



def initialize_mt5():
    if not mt5.initialize(): # pyright: ignore
        print(f"Couldn't initialize MT5: {mt5.last_error()}") # pyright: ignore
        quit()
