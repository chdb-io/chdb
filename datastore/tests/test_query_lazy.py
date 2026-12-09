"""
query() stays lazy (issue #721).

pandas evaluates query() when it is called. DataStore records it as a lazy op
run with pandas at execution time, taking the @variables of the caller's
scope when query() is called, so building the chain doesn't run the pipeline.
"""

import pandas as pd
import pytest

import datastore.core as core
from datastore import DataStore
from tests.test_utils import assert_datastore_equals_pandas


@pytest.fixture
def execute_calls(monkeypatch):
    calls = []
    original = core.DataStore._execute

    def counting_execute(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(core.DataStore, "_execute", counting_execute)
    return calls


def _frame():
    return pd.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": [10, 20, 30, 40],
            "c": ["w", "x", "y", "z"],
        }
    )


@pytest.fixture
def parquet_path(tmp_path):
    path = str(tmp_path / "data.parquet")
    _frame().to_parquet(path)
    return path


class TestQueryLazy:
    def test_issue_chain_is_lazy(self, execute_calls):
        df = pd.DataFrame({"a": [1, 2, 3]})
        ds = DataStore(df)

        ds_result = ds.assign(b=ds["a"] * 2).query("b > 2")
        assert len(execute_calls) == 0

        pd_result = df.assign(b=df["a"] * 2).query("b > 2")
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_file_source_renders_source_sql(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)

        ds_result = ds.assign(d=ds["a"] * 2).query('d > 2 and c != "z"')
        sql = ds_result.to_sql(execution_format=True)
        assert len(execute_calls) == 0
        assert "FROM file(" in sql

        df = pd.read_parquet(parquet_path)
        pd_result = df.assign(d=df["a"] * 2).query('d > 2 and c != "z"')
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_variable_value_is_taken_when_called(self, execute_calls):
        df = _frame()
        ds = DataStore(df)
        threshold = 2

        ds_result = ds.query("a > @threshold")
        pd_result = df.query("a > @threshold")
        threshold = 100  # noqa: F841
        assert len(execute_calls) == 0

        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_variables_of_function_scope(self):
        df = _frame()

        def select(frame):
            limit = 25
            values = ["w", "y"]
            return frame.query("b < @limit and c in @values")

        assert_datastore_equals_pandas(select(DataStore(df)), select(df))

    def test_level_reads_outer_scope(self):
        df = _frame()
        limit = 25  # noqa: F841

        def select(frame):
            return frame.query("b < @limit", level=1)

        assert_datastore_equals_pandas(select(DataStore(df)), select(df))

    def test_local_dict(self):
        df = _frame()

        ds_result = DataStore(df).query("b < @x", local_dict={"x": 35})
        pd_result = df.query("b < @x", local_dict={"x": 35})
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_backticks_and_index(self):
        df = _frame()

        ds_result = DataStore(df).query("`a` > 1 & index < 3")
        pd_result = df.query("`a` > 1 & index < 3")
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_chain_after_query(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        df = pd.read_parquet(parquet_path)

        ds_result = ds[ds["a"] > 1].query("b < 40").sort_values("b", ascending=False).head(2)
        assert len(execute_calls) == 0

        pd_result = df[df["a"] > 1].query("b < 40").sort_values("b", ascending=False).head(2)
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_assign_source_column_after_query(self):
        df = _frame()
        ds = DataStore(df)

        ds_result = ds.query("a > 1")
        ds_result["e"] = ds["b"] + 1
        pd_result = df.query("a > 1")
        pd_result["e"] = df["b"] + 1
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_non_string_expr_raises(self):
        df = _frame()
        with pytest.raises(ValueError, match="expr must be a string"):
            df.query(1)
        with pytest.raises(ValueError, match="expr must be a string"):
            DataStore(df).query(1)
