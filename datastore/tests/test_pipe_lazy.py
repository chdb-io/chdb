"""
pipe() stays lazy (issue #722).

pandas calls the piped function with the frame. DataStore calls it with the
lazy DataStore, so ``ds.pipe(lambda d: d[d['a'] > 1])`` builds a query
instead of materializing the pipeline during pipe(). A function that needs a
real DataFrame, such as ``pd.concat``, is called with the DataFrame.
"""

import chdb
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
            "region": ["a", "b", "c", "d"],
            "price": [1, 2, 3, 4],
            "qty": [10, 30, 20, 40],
        }
    )


@pytest.fixture
def sales_parquet(tmp_path):
    path = str(tmp_path / "sales.parquet")
    _frame().to_parquet(path)
    return path


def _expensive(d, min_price):
    return d[d["price"] >= min_price]


def _with_revenue(d, factor=1):
    return d.assign(revenue=d["price"] * d["qty"] * factor)


class TestPipeLazy:
    def test_issue_chain_passes_datastore_and_stays_lazy(self, execute_calls):
        seen = []

        def f(d):
            seen.append(type(d))
            return d[d["price"] > 1]

        pd_result = _frame().pipe(f)
        ds_result = DataStore(_frame()).pipe(f)

        assert seen == [pd.DataFrame, DataStore]
        assert len(execute_calls) == 0
        assert isinstance(ds_result, DataStore)
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_file_source_renders_source_sql(self, sales_parquet, execute_calls):
        ds_result = (
            DataStore.from_file(sales_parquet)
            .pipe(_expensive, 2)
            .pipe(_with_revenue, factor=10)
        )
        sql = ds_result.to_sql(execution_format=True)
        assert len(execute_calls) == 0
        assert "FROM file(" in sql

        pd_result = (
            pd.read_parquet(sales_parquet)
            .pipe(_expensive, 2)
            .pipe(_with_revenue, factor=10)
        )
        assert_datastore_equals_pandas(ds_result, pd_result)
        assert_datastore_equals_pandas(chdb.query(sql, "DataFrame"), pd_result)

    def test_tuple_target_keyword(self, execute_calls):
        def f(min_price, data):
            return data[data["price"] >= min_price]

        pd_result = _frame().pipe((f, "data"), 3)
        ds_result = DataStore(_frame()).pipe((f, "data"), 3)

        assert len(execute_calls) == 0
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_tuple_target_also_in_kwargs_raises(self):
        def f(data):
            return data

        with pytest.raises(ValueError, match="both the pipe target"):
            _frame().pipe((f, "data"), data=1)
        with pytest.raises(ValueError, match="both the pipe target"):
            DataStore(_frame()).pipe((f, "data"), data=1)

    def test_scalar_result(self):
        def f(d):
            return d["qty"].sum()

        assert DataStore(_frame()).pipe(f) == _frame().pipe(f)

    def test_inplace_change_does_not_reach_caller(self):
        def f(d):
            d["price"] = d["price"] + 1
            return d

        pd_result = _frame().pipe(f)
        ds = DataStore(_frame())
        ds_result = ds.pipe(f)

        assert_datastore_equals_pandas(ds_result, pd_result)
        assert_datastore_equals_pandas(ds, _frame())


class TestPipeNeedsDataFrame:
    def test_concat(self):
        def f(d):
            return pd.concat([d, d])

        ds_result = DataStore(_frame()).pipe(f)

        assert isinstance(ds_result, DataStore)
        assert_datastore_equals_pandas(ds_result, _frame().pipe(f))

    def test_concat_after_filter_on_file_source(self, sales_parquet):
        def f(d):
            return pd.concat([d, d], ignore_index=True)

        ds_result = DataStore.from_file(sales_parquet)
        ds_result = ds_result[ds_result["price"] > 1].pipe(f)

        pd_result = pd.read_parquet(sales_parquet)
        pd_result = pd_result[pd_result["price"] > 1].pipe(f)
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_inplace_change_before_failure_is_applied_once(self):
        def f(d):
            d["price"] = d["price"] + 1
            return pd.concat([d, d])

        ds_result = DataStore(_frame()).pipe(f)

        assert_datastore_equals_pandas(ds_result, _frame().pipe(f))
