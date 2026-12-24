import talib

import numpy as np
import pandas as pd

from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Dict, Tuple

from . import types


# HELPER FUNCTIONS
def simulate(
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        trade_window: pd.DataFrame,
        trade_type: types.TrendType,
        exit_threshold: float = 1.0
    ) -> int:
        """
        Simulates the trade.
        """

        if trade_window.empty:
            raise ValueError("Trade window cannot be empty.")

        match trade_type:
            case types.TrendType.BULLISH:
                for _, candle in trade_window.iterrows():
                    if candle["low"] <= stop_loss:
                        return 0

                    if candle["high"] >= take_profit:
                        return 1

                distance = abs(entry_price - stop_loss)
                threshold_price = entry_price + (exit_threshold * distance)

                return int(trade_window.iloc[-1]["close"] >= threshold_price)

            case types.TrendType.BEARISH:
                for _, candle in trade_window.iterrows():
                    if candle["high"] >= stop_loss:
                        return 0

                    if candle["low"] <= take_profit:
                        return 1

                distance = abs(entry_price - stop_loss)
                threshold_price = entry_price - (exit_threshold * distance)

                return int(trade_window.iloc[-1]["close"] <= threshold_price)

            case types.TrendType.RANGING:
                return 0

            case _:
                raise ValueError(f"Unsupported trade type: {trade_type}")


# CLASSES
class SignalEvaluator:
    def simulate(
        self,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        trade_window: pd.DataFrame,
        trade_type: types.TrendType,
        exit_threshold: float = 1.0
    ) -> int:
        """
        Simulates the trade.
        """

        if trade_window.empty:
            raise ValueError("Trade window cannot be empty.")

        match trade_type:
            case types.TrendType.BULLISH:
                for _, candle in trade_window.iterrows():
                    if candle["low"] <= stop_loss:
                        return 0

                    if candle["high"] >= take_profit:
                        return 1

                distance = abs(entry_price - stop_loss)
                threshold_price = entry_price + (exit_threshold * distance)

                return int(trade_window.iloc[-1]["close"] >= threshold_price)

            case types.TrendType.BEARISH:
                for _, candle in trade_window.iterrows():
                    if candle["high"] >= stop_loss:
                        return 0

                    if candle["low"] <= take_profit:
                        return 1

                distance = abs(entry_price - stop_loss)
                threshold_price = entry_price - (exit_threshold * distance)

                return int(trade_window.iloc[-1]["close"] <= threshold_price)

            case types.TrendType.RANGING:
                return 0

            case _:
                raise ValueError(f"Unsupported trade type: {trade_type}")



def make_entry(candle, signal, reward=2.0, atr_offset=0.0002):
    entry_price = candle["open"]
    risk = candle["atr"] + atr_offset

    if signal["long_signal"] == 1:
        stop_loss_price = entry_price - risk
        take_profit_price = entry_price + (risk * reward)

    elif signal["short_signal"] == 1:
        stop_loss_price = entry_price + risk
        take_profit_price = entry_price - (risk * reward)

    else:
        raise ValueError("Invalid signal: No bullish or bearish direction")

    return entry_price, stop_loss_price, take_profit_price


def evaluate_trade(
        candles_df,
        signals_df,
        max_holding_period,
        show_report=False,
        calloff_threshold=0.75,
        log_level: int = 1):
    if max_holding_period < 1:
        raise ValueError("max_holding_period must be at least 1")

    if not 0 <= calloff_threshold <= 1:
        raise ValueError("calloff_threshold must be between 0 and 1")

    # Initialize output DataFrame
    outcomes = pd.DataFrame({
        "time": candles_df["time"].copy(),
        "long_outcome": 0,
        "short_outcome": 0
    }, index=candles_df.index)

    # Match signals using timestamps
    signal_lookup = signals_df.set_index("time")

    # Report tracking
    report = {
        "long": {"wins": 0, "losses": 0},
        "short": {"wins": 0, "losses": 0}
    }

    for i in range(len(candles_df)):

        candle = candles_df.iloc[i]
        timestamp = candle["time"]

        if timestamp not in signal_lookup.index:
            continue

        signal = signal_lookup.loc[timestamp]

        # Skip invalid signals
        if signal["long_signal"] == 0 and signal["short_signal"] == 0:
            continue

        # Generate entry information
        entry_price, stop_loss_price, take_profit_price = make_entry(
            candle,
            signal,
            reward=1.4
        )

        # Determine trade direction
        if signal["long_signal"] == 1:
            direction = "long"
        elif signal["short_signal"] == 1:
            direction = "short"
        else:
            continue

        # Calculate initial risk distance
        risk = abs(entry_price - stop_loss_price)

        if risk == 0:
            raise ValueError("Stop loss cannot equal entry price")

        # Determine future candles to evaluate
        end = min(
            i + max_holding_period + 1,
            len(candles_df)
        )

        future_candles = candles_df.iloc[i + 1:end]

        # No future candles available
        if future_candles.empty:
            continue

        outcome = 0
        result_type = "calloff"

        # Evaluate each future candle
        for _, future in future_candles.iterrows():

            if direction == "long":

                sl_hit = future["low"] <= stop_loss_price
                tp_hit = future["high"] >= take_profit_price

            else:

                sl_hit = future["high"] >= stop_loss_price
                tp_hit = future["low"] <= take_profit_price

            # Conservative assumption:
            # If both are touched in the same candle, SL wins.
            if sl_hit:
                outcome = 0
                result_type = "stop_loss"
                break

            if tp_hit:
                outcome = 1
                result_type = "take_profit"
                break

        else:
            # Maximum holding period reached.
            # Evaluate the final candle's closing price.
            final_close = future_candles.iloc[-1]["close"]

            if direction == "long":
                favorable_movement = final_close - entry_price
            else:
                favorable_movement = entry_price - final_close

            required_movement = risk * calloff_threshold

            if favorable_movement >= required_movement:
                outcome = 1

            result_type = "calloff"

        # Store outcome
        if direction == "long":
            outcomes.loc[outcomes.index[i], "long_outcome"] = outcome
        else:
            outcomes.loc[outcomes.index[i], "short_outcome"] = outcome

        # Update report
        if outcome == 1:
            report[direction]["wins"] += 1
        else:
            report[direction]["losses"] += 1

        if show_report and log_level >= 2:
            print(
                f"{timestamp} | {direction.upper()} | "
                f"{result_type.upper()} | "
                f"{'WIN' if outcome else 'LOSS'}"
            )

    # Display percentage-based report
    if show_report:

        print("\n========== TRADE REPORT ==========")

        for direction in ["long", "short"]:

            wins = report[direction]["wins"]
            losses = report[direction]["losses"]
            total = wins + losses

            winrate = (
                (wins / total) * 100
                if total > 0 else 0
            )

            print(f"\n{direction.upper()} TRADES")
            print(f"Total trades: {total}")
            print(f"Wins: {wins}")
            print(f"Losses: {losses}")
            print(f"Winrate: {winrate:.2f}%")

        total_wins = sum(
            report[d]["wins"] for d in report
        )

        total_trades = sum(
            report[d]["wins"] + report[d]["losses"]
            for d in report
        )

        overall_winrate = (
            total_wins / total_trades * 100
            if total_trades > 0 else 0
        )

        print("\n----------------------------------")
        print(f"OVERALL WINRATE: {overall_winrate:.2f}%")
        print("==================================")

    return outcomes


def strategy_tester(
        candles_df,
        signals_df,
        max_holding_period,
        show_report=False,
        calloff_threshold=0.75,
        log_level: int = 1):

    if max_holding_period < 1:
        raise ValueError("max_holding_period must be at least 1")

    if not 0 <= calloff_threshold <= 1:
        raise ValueError("calloff_threshold must be between 0 and 1")

    outcomes = pd.DataFrame({
        "time": candles_df["time"].copy(),
        "long_outcome": 0,
        "short_outcome": 0
    }, index=candles_df.index)

    signal_lookup = signals_df.set_index("time")

    report = {
        "long": {"wins": 0, "losses": 0},
        "short": {"wins": 0, "losses": 0}
    }

    for i in range(len(candles_df)):

        candle = candles_df.iloc[i]
        timestamp = candle["time"]

        if timestamp not in signal_lookup.index:
            continue

        signal = signal_lookup.loc[timestamp]

        if signal["long_signal"] == 0 and signal["short_signal"] == 0:
            continue

        entry_price, stop_loss_price, take_profit_price = make_entry(
            candle,
            signal,
            reward=1.4
        )

        if signal["long_signal"] == 1:
            direction = "long"
        elif signal["short_signal"] == 1:
            direction = "short"
        else:
            continue

        risk = abs(entry_price - stop_loss_price)

        if risk == 0:
            raise ValueError("Stop loss cannot equal entry price")

        end = min(
            i + max_holding_period + 1,
            len(candles_df)
        )

        future_candles = candles_df.iloc[i + 1:end]

        if future_candles.empty:
            continue

        outcome = 0
        result_type = "calloff"

        for _, future in future_candles.iterrows():

            if direction == "long":
                sl_hit = future["low"] <= stop_loss_price
                tp_hit = future["high"] >= take_profit_price
            else:
                sl_hit = future["high"] >= stop_loss_price
                tp_hit = future["low"] <= take_profit_price

            # Stop loss takes priority if both are touched.
            if sl_hit:
                outcome = 0
                result_type = "stop_loss"
                break

            if tp_hit:
                outcome = 1
                result_type = "take_profit"
                break

        else:

            final_close = future_candles.iloc[-1]["close"]

            if direction == "long":
                favorable_movement = final_close - entry_price
            else:
                favorable_movement = entry_price - final_close

            required_movement = risk * calloff_threshold

            if favorable_movement >= required_movement:
                outcome = 1

            result_type = "calloff"

        if direction == "long":
            outcomes.loc[outcomes.index[i], "long_outcome"] = outcome
        else:
            outcomes.loc[outcomes.index[i], "short_outcome"] = outcome

        if outcome == 1:
            report[direction]["wins"] += 1
        else:
            report[direction]["losses"] += 1

        if show_report and log_level >= 2:
            print(
                f"{timestamp} | {direction.upper()} | "
                f"{result_type.upper()} | "
                f"{'WIN' if outcome else 'LOSS'}"
            )

    # Calculate statistics
    total_long_win = report["long"]["wins"]
    total_short_win = report["short"]["wins"]

    total_long_loss = report["long"]["losses"]
    total_short_loss = report["short"]["losses"]

    total_long_trades = total_long_win + total_long_loss
    total_short_trades = total_short_win + total_short_loss

    total_wins = total_long_win + total_short_win
    total_trades = total_long_trades + total_short_trades

    overall_winrate = (
        round((total_wins / total_trades) * 100, 2)
        if total_trades > 0 else 0.0
    )

    # Display report
    if show_report:

        for direction in ["long", "short"]:

            wins = report[direction]["wins"]
            losses = report[direction]["losses"]
            total = wins + losses

            winrate = (
                (wins / total) * 100
                if total > 0 else 0
            )

            print(f"\n{direction.upper()} TRADES")
            print(f"Total trades: {total}")
            print(f"Wins: {wins}")
            print(f"Losses: {losses}")
            print(f"Winrate: {winrate:.2f}%")

        print("\n========== TRADE REPORT ==========")
        print(f"Overall winrate: {overall_winrate:.2f}%")
        print("==================================")

    # Return statistics as a single-row DataFrame
    statistics = pd.DataFrame([{
        "total_long_trades": total_long_trades,
        "total_short_trades": total_short_trades,
        "total_long_loss": total_long_loss,
        "total_short_loss": total_short_loss,
        "total_long_win": total_long_win,
        "total_short_win": total_short_win,
        "overall_winrate": float(overall_winrate)
    }])

    return statistics



