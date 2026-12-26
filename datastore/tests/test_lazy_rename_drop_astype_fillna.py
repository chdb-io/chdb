"""
rename(), drop(), astype(), and fillna() stay lazy (issue #699).

DataStore records these methods as lazy ops instead of calling _get_df()
eagerly while building the pipeline.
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
            "a": [1, 2, None],
            "b": [1.5, None, 3.0],
            "c": ["x", "y", "z"],
        }
    )


@pytest.fixture
def parquet_path(tmp_path):
    path = str(tmp_path / "data.parquet")
    _frame().to_parquet(path)
    return path


class TestLazyRenameDropAstypeFillna:
    def test_rename_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.rename(columns={"a": "aa"})
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).rename(columns={"a": "aa"})
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_rename_index_preserves_index_alignment(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        pd_df = pd.read_parquet(parquet_path)

        ds_by_kw = ds.rename(index={0: 2, 2: 0})
        ds_by_mapper = ds.rename({0: 2, 2: 0})
        ds_unaligned = ds.rename(index={0: 100})
        assert len(execute_calls) == 0

        assert_datastore_equals_pandas(
            ds_by_kw[ds["a"] > 1],
            pd_df.rename(index={0: 2, 2: 0})[pd_df["a"] > 1],
        )
        assert_datastore_equals_pandas(
            ds_by_mapper[ds["a"] > 1],
            pd_df.rename({0: 2, 2: 0})[pd_df["a"] > 1],
        )
        with pytest.raises(pd.errors.IndexingError):
            ds_unaligned[ds["a"] > 1].to_df()

    def test_drop_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.drop(columns=["a"])
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).drop(columns=["a"])
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_drop_rows_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.drop(index=[0])
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).drop(index=[0])
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_drop_rows_and_columns_then_filter_by_dropped_column(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds2 = ds.drop(index=[0], columns=["a"])
        assert len(execute_calls) == 0

        ds_result = ds2[ds["a"] > 1]
        pd_df = pd.read_parquet(parquet_path)
        pd_result = pd_df.drop(index=[0], columns=["a"])[pd_df["a"] > 1]
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_astype_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.astype({"a": "float64"})
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).astype({"a": "float64"})
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_fillna_scalar_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.fillna(0)
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).fillna(0)
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_fillna_dict_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.fillna({"a": 0})
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).fillna({"a": 0})
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_fillna_method_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = ds.fillna(method="ffill")
        assert len(execute_calls) == 0

        pd_result = pd.read_parquet(parquet_path).ffill()
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_chained_pipeline_is_lazy(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path)
        ds_result = (
            ds.fillna({"a": 0, "b": 0.0}).astype({"a": "int64"}).rename(columns={"a": "a_int"}).drop(columns=["c"])
        )
        assert len(execute_calls) == 0

        pd_result = (
            pd.read_parquet(parquet_path)
            .fillna({"a": 0, "b": 0.0})
            .astype({"a": "int64"})
            .rename(columns={"a": "a_int"})
            .drop(columns=["c"])
        )
        assert_datastore_equals_pandas(ds_result, pd_result)

    def test_lazy_drop_columns_tuple_label_not_split(self):
        from datastore.lazy_ops import LazyDropColumns

        cols = [("a", "b"), "a", "b", "c"]
        assert LazyDropColumns(columns=("a", "b")).transform_columns(cols) == ["a", "b", "c"]
        assert LazyDropColumns(labels=("a", "b"), axis=1).transform_columns(cols) == ["a", "b", "c"]
        assert LazyDropColumns(columns=["a", "b"]).transform_columns(["a", "b", "c"]) == ["c"]
        assert LazyDropColumns(columns=("a", "b")).describe() == "Drop columns: ('a', 'b')"

    def test_drop_rename_fillna_astype_clear_computed_columns(self, parquet_path, execute_calls):
        ds = DataStore.from_file(parquet_path).select("a", "b")
        ds["flag"] = ds["a"] > 1
        assert "flag" in ds._get_accessible_columns()

        pd_df = pd.read_parquet(parquet_path)[["a", "b"]]
        pd_df["flag"] = pd_df["a"] > 1

        ds_dropped_flag = ds.drop(columns=["flag"])
        assert len(execute_calls) == 0
        assert "flag" not in ds_dropped_flag._get_accessible_columns()
        assert not ds_dropped_flag._is_column_accessible("flag")
        assert "flag" in ds._computed_columns

        ds_dropped_a = ds.drop(columns=["a"])
        assert len(execute_calls) == 0
        assert_datastore_equals_pandas(
            ds_dropped_a[ds_dropped_a["flag"]],
            pd_df.drop(columns=["a"])[pd_df["flag"]],
        )

        ds_renamed = ds.rename(columns={"a": "a_new", "flag": "flag_new"})
        assert "flag" not in ds_renamed._get_accessible_columns()
        assert "flag_new" in ds_renamed._get_accessible_columns()
        assert_datastore_equals_pandas(
            ds_renamed[ds_renamed["flag_new"]],
            pd_df.rename(columns={"a": "a_new", "flag": "flag_new"})[pd_df["flag"]],
        )

        ds_filled = ds.fillna({"a": 100.0})
        assert_datastore_equals_pandas(
            ds_filled[ds_filled["flag"]],
            pd_df.fillna({"a": 100.0})[pd_df["flag"]],
        )

        ds_cast = ds.astype({"a": "str"})
        assert_datastore_equals_pandas(
            ds_cast[ds_cast["flag"]],
            pd_df.astype({"a": "str"})[pd_df["flag"]],
        )
        assert "flag" in ds._computed_columns
