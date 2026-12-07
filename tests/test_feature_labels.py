import numpy as np
import pandas as pd
import pytest

pytest.skip("Skipping test_feature_labels.py", 
            allow_module_level=True)

from .. import feature_labels as feature_label_module
from ..feature_labels import FeatureLabelEx003


# ============================================================
# MOCK CLASSES
# ============================================================
#
# These classes replace the actual dependencies of
# FeatureLabelEx003.
#
# The purpose is to isolate FeatureLabelEx003 and test its
# behavior without depending on the internal implementations
# of EntryMakerEx003, SMACrossOver_V0, or SignalEvaluator.
#
# ============================================================


class MockEntryMaker:
    """
    Mock implementation of EntryMakerEx003.

    Records every call to make_entry() so that tests can
    inspect the arguments passed by FeatureLabelEx003.

    Returns deterministic entry, stop-loss, and take-profit
    values based on the requested trade direction.
    """

    def __init__(self):
        self.calls = []

    def make_entry(self, **kwargs):

        self.calls.append(kwargs)

        entry_price = kwargs["entry_price"]
        distance = kwargs["atr_value"] + kwargs["atr_offset"]
        reward = kwargs["reward_mul"]

        if kwargs["trade_type"].name == "BULLISH":

            return (
                entry_price,
                entry_price - distance,
                entry_price + distance * reward
            )

        return (
            entry_price,
            entry_price + distance,
            entry_price - distance * reward
        )


class MockSignalCreator:
    """
    Mock implementation of SMACrossOver_V0.

    Counts how many times make_signals() is called.

    The returned signals are intentionally irrelevant because
    the current FeatureLabelEx003 implementation does not
    actually use the resulting DataFrame.
    """

    def __init__(self, candles_df, *args, **kwargs):

        self.candles_df = candles_df
        self.calls = 0

    def make_signals(self):

        self.calls += 1

        return pd.DataFrame({
            "signal": np.zeros(len(self.candles_df))
        })


class MockSignalEvaluator:
    """
    Mock implementation of SignalEvaluator.

    Records every simulation request, including its trade
    direction and evaluation window.

    Returns deterministic results:

        BULLISH -> 1
        BEARISH -> 0

    This allows the tests to verify that bullish and bearish
    outcomes are stored in their respective columns.
    """

    def __init__(self):

        self.calls = []

    def simulate(
        self,
        entry_price,
        stop_loss,
        take_profit,
        trade_window,
        trade_type
    ):

        self.calls.append({
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "trade_window": trade_window.copy(),
            "trade_type": trade_type
        })

        if trade_type.name == "BULLISH":
            return 1

        return 0


# ============================================================
# TEST CLASS
# ============================================================


class TestFeatureLabelEx003:

    @pytest.fixture
    def subject(self, monkeypatch, tmp_path):
        """
        Creates a fresh FeatureLabelEx003 instance for each test.

        Responsibilities:

        1. Replace the actual dependencies with mock classes.
        2. Generate a temporary OHLCV dataset.
        3. Instantiate FeatureLabelEx003 using that dataset.
        4. Provide access to the initialized mock dependencies.

        A fresh instance is used for every test to prevent
        previous test executions from affecting later tests.
        """

        # ----------------------------------------------------
        # Replace actual dependencies with mock implementations
        # ----------------------------------------------------

        monkeypatch.setattr(
            feature_label_module.ts,
            "EntryMakerEx003",
            MockEntryMaker
        )

        monkeypatch.setattr(
            feature_label_module.ts,
            "SMACrossOver_V0",
            MockSignalCreator
        )

        monkeypatch.setattr(
            feature_label_module.ts,
            "SignalEvaluator",
            MockSignalEvaluator
        )

        # ----------------------------------------------------
        # Create a predictable OHLCV dataset
        # ----------------------------------------------------

        df_size = 30

        candles_df = pd.DataFrame({
            "time": pd.date_range(
                start="2026-01-01",
                periods=df_size,
                freq="15min"
            ),
            "open": np.linspace(1.1000, 1.1030, df_size),
            "high": np.linspace(1.1010, 1.1040, df_size),
            "low": np.linspace(1.0990, 1.1020, df_size),
            "close": np.linspace(1.1005, 1.1035, df_size),
            "volume": np.ones(df_size),
            "atr_3": np.full(df_size, 0.0005)
        })

        data_path = tmp_path / "test_candles.csv"

        candles_df.to_csv(data_path, index=False)

        # ----------------------------------------------------
        # Provide implementations for the remaining abstract
        # methods inherited from CreateFeatureLabel.
        #
        # These methods are not relevant to the current tests.
        # ----------------------------------------------------

        class TestableFeatureLabelEx003(FeatureLabelEx003):

            def _merge_feature_labels(self, labels):
                pass

            def _save_data(self):
                pass

            def generate_feature_labels(self):
                return self.generate_labels()

        return TestableFeatureLabelEx003(data_path)

    # ========================================================
    # 1. BASIC OUTPUT VALIDATION
    # ========================================================

    def test_returns_pandas_dataframe(self, subject):
        """
        PURPOSE:
            Verify that generate_labels() returns a pandas
            DataFrame rather than another data structure.

        WHY:
            The method is expected to produce a DataFrame
            that can later be merged with the feature dataset.
        """

        result = subject.generate_labels()

        assert isinstance(result, pd.DataFrame)

    def test_returns_correct_columns(self, subject):
        """
        PURPOSE:
            Verify that the resulting DataFrame contains
            exactly the expected columns.

        EXPECTED:
            - time
            - long_outcome
            - short_outcome

        WHY:
            Prevents accidental changes to the output schema
            that could break subsequent processing.
        """

        result = subject.generate_labels()

        expected_columns = [
            "time",
            "long_outcome",
            "short_outcome"
        ]

        assert list(result.columns) == expected_columns

    def test_returns_correct_number_of_rows(self, subject):
        """
        PURPOSE:
            Verify that the output DataFrame has the same
            number of rows as the original candle dataset.

        WHY:
            Even candles that cannot be evaluated must remain
            in the output because their labels are represented
            by NaN rather than being discarded.
        """

        result = subject.generate_labels()

        assert len(result) == len(subject.candles_df)

    def test_preserves_original_time_column(self, subject):
        """
        PURPOSE:
            Ensure that the timestamp column is preserved
            without modification.

        WHY:
            Labels must remain aligned with their original
            candles when merged with other features.
        """

        result = subject.generate_labels()

        pd.testing.assert_series_equal(
            result["time"],
            subject.candles_df["time"],
            check_names=True
        )

    # ========================================================
    # 2. WINDOW BOUNDARY VALIDATION
    # ========================================================

    def test_evaluates_only_candles_with_sufficient_future_data(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that candles lacking enough future data
            are not passed to the signal evaluator.

        TEST CONDITIONS:
            Dataset contains 30 candles.
            Default window size is 24.

        EXPECTED:
            Only the first 7 candles can be evaluated.

            The remaining 23 candles must receive NaN labels.

        WHY:
            Prevents incomplete trade windows from producing
            potentially misleading training labels.
        """

        result = subject.generate_labels()

        expected_valid_count = 30 - 24 + 1

        # First seven candles should have actual labels.
        assert result["long_outcome"].iloc[:expected_valid_count].notna().all()
        assert result["short_outcome"].iloc[:expected_valid_count].notna().all()

        # Remaining candles should not be evaluated.
        assert result["long_outcome"].iloc[expected_valid_count:].isna().all()
        assert result["short_outcome"].iloc[expected_valid_count:].isna().all()

    def test_does_not_evaluate_candles_beyond_window_boundary(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify the exact number of calls made to the
            signal evaluator.

        EXPECTED:
            7 bullish evaluations.
            7 bearish evaluations.
            14 total evaluations.

        WHY:
            Checking only the resulting NaN values is not
            enough. We must also ensure that the evaluator
            was never called for invalid candles.
        """

        subject.generate_labels()

        evaluator = subject._FeatureLabelEx003__signal_evaluator

        expected_valid_count = 7
        expected_total_calls = expected_valid_count * 2

        assert len(evaluator.calls) == expected_total_calls

    def test_does_not_create_entries_for_invalid_candles(
        self,
        subject
    ):
        """
        PURPOSE:
            Ensure that EntryMaker is not called for candles
            that lack sufficient future data.

        EXPECTED:
            7 bullish entry creations.
            7 bearish entry creations.

        WHY:
            Skipping the evaluator alone is insufficient.
            Entry creation should also be skipped because
            no valid trade simulation will take place.
        """

        subject.generate_labels()

        entry_maker = subject._FeatureLabelEx003__entry_maker

        expected_valid_count = 7

        assert len(entry_maker.calls) == expected_valid_count * 2

    def test_window_contains_requested_number_of_candles(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that every valid trade window contains
            exactly 24 candles when using the default settings.

        WHY:
            The window must contain the intended number of
            forward candles, not a shrinking or fixed range.

        NOTE:
            Reports the evaluation index and trade direction
            whenever an assertion fails.
        """

        subject.generate_labels()

        evaluator = subject._FeatureLabelEx003__signal_evaluator

        for index, call in enumerate(evaluator.calls):

            actual_size = len(call["trade_window"])
            trade_type = call["trade_type"].name

            assert actual_size == 24, (
                f"Window size mismatch!\n"
                f"Evaluation index: {index}\n"
                f"Trade direction: {trade_type}\n"
                f"Expected window size: 24\n"
                f"Actual window size: {actual_size}"
            )

    def test_window_advances_with_each_candle(self, subject):
        """
        PURPOSE:
            Verify that the evaluation window advances
            alongside the current candle index.

        EXPECTED:
            Index 0 -> candles 0 through 23.
            Index 1 -> candles 1 through 24.
            Index 2 -> candles 2 through 25.
            And so on.

        WHY:
            Prevents accidentally evaluating every candle
            against the same fixed DataFrame endpoint.
        """

        subject.generate_labels()

        evaluator = subject._FeatureLabelEx003__signal_evaluator

        df = subject.candles_df

        bullish_calls = evaluator.calls[:7]

        for index, call in enumerate(bullish_calls):

            expected_window = df.iloc[index:index + 24]

            pd.testing.assert_frame_equal(
                call["trade_window"].reset_index(drop=True),
                expected_window.reset_index(drop=True)
            )

    # ========================================================
    # 3. LABEL DIRECTION VALIDATION
    # ========================================================

    def test_bullish_results_are_stored_in_long_outcome(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that bullish simulation results are stored
            exclusively in the long_outcome column.

        MOCK BEHAVIOR:
            Every bullish simulation returns 1.

        EXPECTED:
            Valid bullish labels should equal 1.
        """

        result = subject.generate_labels()

        assert (result["long_outcome"].iloc[:7] == 1).all()

    def test_bearish_results_are_stored_in_short_outcome(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that bearish simulation results are stored
            exclusively in the short_outcome column.

        MOCK BEHAVIOR:
            Every bearish simulation returns 0.

        EXPECTED:
            Valid bearish labels should equal 0.

        WHY:
            Catches accidentally assigning bearish results
            to long_outcome instead of short_outcome.
        """

        result = subject.generate_labels()

        assert (result["short_outcome"].iloc[:7] == 0).all()

    def test_bullish_and_bearish_labels_do_not_overwrite_each_other(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that both outcome columns retain their
            respective simulation results.

        EXPECTED:
            long_outcome = 1
            short_outcome = 0

        WHY:
            Ensures that the two evaluation loops operate
            independently and write to the correct columns.
        """

        result = subject.generate_labels()

        assert (result["long_outcome"].iloc[:7] == 1).all()
        assert (result["short_outcome"].iloc[:7] == 0).all()

    # ========================================================
    # 4. SIGNAL CREATOR VALIDATION
    # ========================================================

    def test_signal_creator_is_called_once(self, subject):
        """
        PURPOSE:
            Verify that make_signals() is called exactly once
            during label generation.

        WHY:
            Repeated signal creation would introduce
            unnecessary computation.
        """

        subject.generate_labels()

        signal_creator = subject._FeatureLabelEx003__signal_creator

        assert signal_creator.calls == 1

    # ========================================================
    # 5. ENTRY MAKER VALIDATION
    # ========================================================

    def test_entry_maker_receives_correct_default_parameters(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that the default ATR offset and reward
            multiplier are correctly forwarded to EntryMaker.

        EXPECTED:
            atr_offset = 0.0003
            reward_mul = 2.0
        """

        subject.generate_labels()

        entry_maker = subject._FeatureLabelEx003__entry_maker

        for call in entry_maker.calls:

            assert call["atr_offset"] == 0.0003
            assert call["reward_mul"] == 2.0

    def test_entry_maker_receives_correct_candle_values(
        self,
        subject):
        """
        PURPOSE:
            Verify that EntryMaker receives the correct open price
            and ATR value belonging to each evaluated candle.

        WHY:
            Prevents accidentally using another candle's price
            or ATR value when constructing trade entries.

        TEST CONDITIONS:
            Dataset contains 30 candles.
            Default window size is 24 candles.
            Therefore, only the first 7 candles are evaluated.

        EXPECTED:
            Each bullish and bearish entry must receive the
            corresponding candle's open price and ATR value.

        FAILURE INFORMATION:
            Reports the candle index, trade direction, expected
            values, and actual values.
        """

        subject.generate_labels()

        entry_maker = subject._FeatureLabelEx003__entry_maker

        df_size = len(subject.candles_df)
        window_size = 24

        # Calculate how many candles have sufficient future data.
        valid_count = df_size - window_size + 1

        # Verify that EntryMaker received the expected number of calls.
        assert len(entry_maker.calls) == valid_count * 2, (
            f"Unexpected number of EntryMaker calls!\n"
            f"Expected: {valid_count * 2}\n"
            f"Actual: {len(entry_maker.calls)}"
        )

        # Only iterate through candles that can be evaluated.
        for index in range(valid_count):

            candle = subject.candles_df.iloc[index]

            # Bullish calls occupy the first group.
            bullish_call = entry_maker.calls[index]

            # Bearish calls occupy the second group.
            bearish_call = entry_maker.calls[index + valid_count]

            for call, trade_type in (
                (bullish_call, "BULLISH"),
                (bearish_call, "BEARISH")
            ):

                actual_entry = call["entry_price"]
                actual_atr = call["atr_value"]

                expected_entry = candle["open"]
                expected_atr = candle["atr_3"]

                assert actual_entry == pytest.approx(expected_entry), (
                    f"Entry price mismatch!\n"
                    f"Candle index: {index}\n"
                    f"Trade direction: {trade_type}\n"
                    f"Expected entry price: {expected_entry}\n"
                    f"Actual entry price: {actual_entry}"
                )

                assert actual_atr == pytest.approx(expected_atr), (
                    f"ATR value mismatch!\n"
                    f"Candle index: {index}\n"
                    f"Trade direction: {trade_type}\n"
                    f"Expected ATR: {expected_atr}\n"
                    f"Actual ATR: {actual_atr}"
                )

    def test_entry_maker_receives_correct_trade_direction(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that the first group of EntryMaker calls
            uses BULLISH and the second group uses BEARISH.

        WHY:
            Ensures that each evaluation loop creates entries
            using the intended trade direction.
        """

        subject.generate_labels()

        entry_maker = subject._FeatureLabelEx003__entry_maker

        valid_count = 7

        for call in entry_maker.calls[:valid_count]:

            assert call["trade_type"].name == "BULLISH"

        for call in entry_maker.calls[valid_count:]:

            assert call["trade_type"].name == "BEARISH"

    # ========================================================
    # 6. CUSTOM PARAMETER VALIDATION
    # ========================================================

    def test_accepts_custom_atr_offset(self, subject):
        """
        PURPOSE:
            Verify that a user-provided ATR offset overrides
            the default value.

        EXPECTED:
            Every EntryMaker call receives 0.0005.
        """

        subject.generate_labels(atr_offset=0.0005)

        entry_maker = subject._FeatureLabelEx003__entry_maker

        for call in entry_maker.calls:

            assert call["atr_offset"] == 0.0005

    def test_accepts_custom_reward_multiplier(self, subject):
        """
        PURPOSE:
            Verify that a user-provided reward multiplier
            overrides the default value.

        EXPECTED:
            Every EntryMaker call receives 3.0.
        """

        subject.generate_labels(reward_mul=3.0)

        entry_maker = subject._FeatureLabelEx003__entry_maker

        for call in entry_maker.calls:

            assert call["reward_mul"] == 3.0

    def test_accepts_custom_window_size(self, subject):
        """
        PURPOSE:
            Verify that a custom window size changes the
            number of candles eligible for evaluation.

        TEST CONDITIONS:
            Dataset contains 30 candles.
            Requested window size is 5.

        EXPECTED:
            26 valid starting candles.
            4 invalid starting candles.

            52 total evaluator calls.
        """

        result = subject.generate_labels(window_size=5)

        valid_count = 30 - 5 + 1

        evaluator = subject._FeatureLabelEx003__signal_evaluator

        assert len(evaluator.calls) == valid_count * 2

        assert result["long_outcome"].iloc[:valid_count].notna().all()
        assert result["short_outcome"].iloc[:valid_count].notna().all()

        assert result["long_outcome"].iloc[valid_count:].isna().all()
        assert result["short_outcome"].iloc[valid_count:].isna().all()

    def test_accepts_multiple_custom_parameters(self, subject):
        """
        PURPOSE:
            Verify that multiple custom parameters can be
            supplied simultaneously.

        EXPECTED:
            atr_offset = 0.0005
            reward_mul = 3.0
            window_size = 5

        WHY:
            Ensures that providing one custom parameter does
            not interfere with the others.
        """

        subject.generate_labels(
            atr_offset=0.0005,
            reward_mul=3.0,
            window_size=5
        )

        entry_maker = subject._FeatureLabelEx003__entry_maker

        for call in entry_maker.calls:

            assert call["atr_offset"] == 0.0005
            assert call["reward_mul"] == 3.0

        evaluator = subject._FeatureLabelEx003__signal_evaluator

        for call in evaluator.calls:

            assert len(call["trade_window"]) == 5

    # ========================================================
    # 7. INSUFFICIENT DATA VALIDATION
    # ========================================================

    def test_all_labels_are_nan_when_dataset_is_smaller_than_window(
        self,
        subject
    ):
        """
        PURPOSE:
            Verify that no labels are generated when the
            dataset is smaller than the requested window.

        TEST CONDITIONS:
            Dataset contains 30 candles.
            Requested window size is 31.

        EXPECTED:
            Every label is NaN.
            No entries are created.
            No simulations are performed.

        WHY:
            Prevents the method from generating labels using
            incomplete future market data.
        """

        result = subject.generate_labels(window_size=31)

        assert result["long_outcome"].isna().all()
        assert result["short_outcome"].isna().all()

        entry_maker = subject._FeatureLabelEx003__entry_maker
        evaluator = subject._FeatureLabelEx003__signal_evaluator

        assert len(entry_maker.calls) == 0
        assert len(evaluator.calls) == 0

    # ========================================================
    # 8. EXCEPTION PROPAGATION
    # ========================================================

    def test_propagates_entry_maker_exception(self, subject):
        """
        PURPOSE:
            Verify that exceptions raised by EntryMaker are
            propagated instead of being silently suppressed.

        WHY:
            An entry construction failure should not produce
            misleading or incomplete labels.
        """

        entry_maker = subject._FeatureLabelEx003__entry_maker

        def raise_error(**kwargs):
            raise ValueError("Entry maker failure")

        entry_maker.make_entry = raise_error

        with pytest.raises(
            ValueError,
            match="Entry maker failure"
        ):

            subject.generate_labels()

    def test_propagates_signal_evaluator_exception(self, subject):
        """
        PURPOSE:
            Verify that exceptions raised by SignalEvaluator
            are propagated to the caller.

        WHY:
            A failed simulation should not be mistaken for
            a valid winning or losing trade.
        """

        evaluator = subject._FeatureLabelEx003__signal_evaluator

        def raise_error(*args, **kwargs):
            raise RuntimeError("Signal evaluator failure")

        evaluator.simulate = raise_error

        with pytest.raises(
            RuntimeError,
            match="Signal evaluator failure"
        ):

            subject.generate_labels()

    # ========================================================
    # 9. FEATURE-LABEL GENERATION VALIDATION
    # ========================================================

    def test_generate_feature_labels_returns_pandas_dataframe(self, subject):
        """
        PURPOSE:
            Verify that generate_feature_labels() returns
            a pandas DataFrame.

        WHY:
            The resulting dataset must remain compatible with
            subsequent pandas operations and ML preprocessing.
        """

        result = FeatureLabelEx003.generate_feature_labels(subject)

        assert isinstance(result, pd.DataFrame)


    def test_generate_feature_labels_returns_correct_columns(self, subject):
        """
        PURPOSE:
            Verify that the resulting DataFrame contains
            all original feature columns and both outcome columns.

        EXPECTED:
            - Original feature columns sorted in descending
              alphabetical order.
            - long_outcome
            - short_outcome

        WHY:
            Ensures that feature sorting and label merging
            do not accidentally remove or duplicate columns.
        """

        result = FeatureLabelEx003.generate_feature_labels(subject)

        expected_feature_columns = sorted(
            subject.candles_df.columns,
            reverse=True
        )

        expected_columns = expected_feature_columns + [
            "long_outcome",
            "short_outcome"
        ]

        assert list(result.columns) == expected_columns


    def test_generate_feature_labels_preserves_chronological_alignment(
        self,
        subject,
        monkeypatch
    ):
        """
        PURPOSE:
            Verify that labels are merged with their corresponding
            feature rows using their timestamps.

        TEST CONDITIONS:
            Labels are deliberately returned in reverse
            chronological order.

            Each timestamp receives a unique label value.

        EXPECTED:
            The resulting DataFrame must retain the original
            chronological feature order.

            Each feature row must receive the labels belonging
            to its own timestamp, regardless of the order
            in which the labels were supplied.

        WHY:
            A dataset with incorrectly aligned labels could
            silently train an ML model using the wrong outcomes.
            This is particularly dangerous for time-series data.
        """

        original_times = subject.candles_df["time"].reset_index(drop=True)

        # Create unique labels so that incorrect timestamp
        # matching can be detected easily.
        label_values = np.arange(len(original_times))

        labels = pd.DataFrame({
            "time": original_times,
            "long_outcome": label_values,
            "short_outcome": label_values + 100
        })

        # Deliberately reverse the label order.
        # This ensures the implementation relies on timestamps
        # rather than assuming both DataFrames have matching row positions.
        labels = labels.iloc[::-1].reset_index(drop=True)

        monkeypatch.setattr(
            subject,
            "generate_labels",
            lambda: labels
        )

        result = FeatureLabelEx003.generate_feature_labels(subject)

        # The feature dataset should retain its original chronological order.
        pd.testing.assert_series_equal(
            result["time"].reset_index(drop=True),
            original_times,
            check_names=True
        )

        # Every timestamp must receive its corresponding labels.
        np.testing.assert_array_equal(
            result["long_outcome"].to_numpy(),
            label_values
        )

        np.testing.assert_array_equal(
            result["short_outcome"].to_numpy(),
            label_values + 100
        )


    def test_generate_feature_labels_removes_rows_with_nan_values(
        self,
        subject,
        monkeypatch
    ):
        """
        PURPOSE:
            Verify that rows containing NaN values are removed
            from the final feature-label dataset.

        TEST CONDITIONS:
            One label row contains a NaN value.

        EXPECTED:
            The affected row must be removed.

            All remaining feature rows and labels must retain
            their correct timestamp alignment.

        WHY:
            Training data should not contain incomplete
            feature-label records.
        """

        original_times = subject.candles_df["time"].reset_index(drop=True)

        label_values = np.arange(len(original_times))

        labels = pd.DataFrame({
            "time": original_times,
            "long_outcome": label_values,
            "short_outcome": label_values + 100
        })

        # Introduce one invalid label.
        invalid_index = 5
        labels.loc[invalid_index, "short_outcome"] = np.nan

        monkeypatch.setattr(
            subject,
            "generate_labels",
            lambda: labels
        )

        result = FeatureLabelEx003.generate_feature_labels(subject)

        # The row containing the NaN label must be removed.
        assert len(result) == len(subject.candles_df) - 1

        assert not result.isna().any().any()

        # Verify that the remaining timestamps are still chronological.
        expected_times = original_times.drop(index=invalid_index).reset_index(drop=True)

        pd.testing.assert_series_equal(
            result["time"].reset_index(drop=True),
            expected_times,
            check_names=True
        )

        # Verify that removing the invalid row did not shift
        # the labels onto neighboring feature rows.
        expected_long = np.delete(label_values, invalid_index)
        expected_short = np.delete(label_values + 100, invalid_index)

        np.testing.assert_array_equal(
            result["long_outcome"].to_numpy(),
            expected_long
        )

        np.testing.assert_array_equal(
            result["short_outcome"].to_numpy(),
            expected_short
        )
