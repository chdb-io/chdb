"""
to_sql() of a DataFrame source reads the frame as __df__, so
Connection.query_df(sql, frame) replays it (#721).
"""

import pandas as pd
import pytest

from datastore import DataStore
from datastore.executor import get_executor
from tests.test_utils import assert_frame_equal


@pytest.mark.parametrize("execution_format", [False, True])
@pytest.mark.parametrize("constructor", [DataStore, DataStore.from_df])
def test_dataframe_filter_sql_can_be_replayed(execution_format, constructor):
    frame = pd.DataFrame({"a": [3, 1, 2]}, index=[30, 10, 20])
    ds = constructor(frame)

    sql = ds[ds["a"] > 1].to_sql(execution_format=execution_format)
    result = get_executor().query_dataframe(sql, frame)

    pd.testing.assert_frame_equal(result, frame[frame["a"] > 1])


def test_dataframe_assignment_sql_keeps_source_and_expression():
    frame = pd.DataFrame({"a": [3, 1, 2]})
    ds = DataStore(frame)
    ds["b"] = ds["a"] * 2

    result = get_executor().query_dataframe(ds.to_sql(execution_format=True), frame)

    pd.testing.assert_frame_equal(result, frame.assign(b=frame["a"] * 2))


def test_dataframe_sql_before_pandas_step_reads_source_only():
    frame = pd.DataFrame({"a": [3, 1, 2]})
    ds = DataStore(frame).sort_values("a")

    result = get_executor().query_dataframe(ds.to_sql(execution_format=True), frame)

    pd.testing.assert_frame_equal(result, frame)


def test_issue_chain_sql_reads_source():
    frame = pd.DataFrame({"a": [1, 2, 3]})
    ds = DataStore(frame)
    ds_result = ds.assign(b=ds["a"] * 2).query("b > 2")

    # The SQL is the assignment; query() runs in pandas on its result
    sql = ds_result.to_sql(execution_format=True)
    result = get_executor().query_dataframe(sql, frame).query("b > 2")

    pd_result = frame.assign(b=frame["a"] * 2).query("b > 2")
    pd.testing.assert_frame_equal(result, pd_result)
    assert_frame_equal(ds_result.to_pandas(), pd_result)


@pytest.mark.parametrize("constructor", [DataStore, DataStore.from_df])
def test_dataframe_categorical_groupby_sql_reads_source_only(constructor):
    frame = pd.DataFrame(
        {"k": pd.Categorical(["y", "x", "y"], categories=["y", "x"]), "v": [1, 2, 3]}
    )
    ds = constructor(frame)
    ds_result = ds.groupby("k", observed=True).agg({"v": "sum"})

    # pandas runs the groupby to keep the keys' category order
    assert ds_result.to_sql(execution_format=True) == "SELECT * FROM __df__"
    assert_frame_equal(
        ds_result.to_pandas(), frame.groupby("k", observed=True).agg({"v": "sum"})
    )
