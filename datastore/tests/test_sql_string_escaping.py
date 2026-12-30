"""Regression tests for ClickHouse SQL string literal backslash escaping."""

import pandas as pd
import pytest

from datastore import DataStore
from datastore.case_when import CaseWhenExpr
from datastore.expression_evaluator import ExpressionEvaluator
from datastore.expressions import DateTimeMethodExpr, Field, Literal
from datastore.lazy_ops import LazyWhere
from datastore.sql_executor import SQLExecutionEngine
from datastore.table_functions import FileTableFunction


class TestLiteralBackslashEscaping:
    """Literal.to_sql() must escape backslashes before single quotes."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", "''"),
            ("plain", "'plain'"),
            ("it's", "'it''s'"),
            (r"a\b", r"'a\\b'"),
            ("trailing\\", r"'trailing\\'"),
            (r"a\'b", r"'a\\''b'"),
            (r"\n\t", r"'\\n\\t'"),
        ],
    )
    def test_literal_to_sql(self, raw, expected):
        assert Literal(raw).to_sql() == expected

    def test_literal_filter_roundtrip_with_backslash(self):
        df = pd.DataFrame({"path": [r"C:\Users\alice", "trailing\\", r"a\'b", "plain"]})
        ds = DataStore.from_df(df)
        for val in df["path"]:
            res = ds[ds["path"] == val].to_df()
            assert res["path"].tolist() == [val]


class TestCaseWhenBackslashEscaping:
    """CaseWhenExpr._value_to_sql() must escape backslashes before single quotes."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", "''"),
            ("plain", "'plain'"),
            ("it's", "'it''s'"),
            (r"a\b", r"'a\\b'"),
            ("trailing\\", r"'trailing\\'"),
            (r"a\'b", r"'a\\''b'"),
        ],
    )
    def test_case_when_value_to_sql(self, raw, expected):
        expr = CaseWhenExpr([(Field("x") == 1, raw)], default="ok", datastore=None)
        assert expr._value_to_sql(raw) == expected


class TestInsertUpdateBackslashEscaping:
    """INSERT and UPDATE SQL generators must escape backslashes before single quotes."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", "''"),
            ("plain", "'plain'"),
            ("it's", "'it''s'"),
            (r"a\b", r"'a\\b'"),
            ("trailing\\", r"'trailing\\'"),
            (r"a\'b", r"'a\\''b'"),
        ],
    )
    def test_format_insert_value(self, raw, expected):
        assert DataStore._format_insert_value(raw) == expected

    def test_generate_update_sql(self):
        ds = DataStore(table="items")
        ds._update_fields = [
            ("path", "trailing\\"),
            ("note", r"a\'b"),
            ("empty", ""),
        ]
        sql = ds._generate_update_sql('"')
        assert sql == (
            'ALTER TABLE "items" UPDATE '
            '"path"=\'trailing\\\\\', "note"=\'a\\\\\'\'b\', "empty"=\'\''
        )


class TestTableFunctionSettingsEscaping:
    """TableFunction._build_settings_clause() must escape backslashes and single quotes."""

    def test_build_settings_clause_escaping(self):
        tf = FileTableFunction(path="data.csv", format="CSV")
        tf.with_settings(
            format_csv_delimiter="\\",
            custom_quote="it's",
            both=r"a\'b",
            empty="",
        )
        clause = tf._build_settings_clause()
        assert "format_csv_delimiter='\\\\'" in clause
        assert "custom_quote='it''s'" in clause
        assert "both='a\\\\''b'" in clause
        assert "empty=''" in clause


class TestWhereMaskOtherEscaping:
    """where()/mask() string 'other' values must escape backslashes and single quotes."""

    @pytest.mark.parametrize(
        "other",
        [
            r"C:\Users\alice",
            "trailing\\",
            "it's",
            r"a\'b",
            "",
        ],
    )
    def test_where_other_roundtrip(self, other):
        df = pd.DataFrame({"s": ["y", "n"]})
        ds = DataStore.from_df(df)
        res = ds.where(ds["s"] == "y", other=other).to_df()
        assert res["s"].tolist() == ["y", other]

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (r"C:\Users\alice", r"'C:\\Users\\alice'"),
            ("trailing\\", r"'trailing\\'"),
            ("it's", "'it''s'"),
            (r"a\'b", r"'a\\''b'"),
            ("", "''"),
        ],
    )
    def test_lazy_where_get_sql_case_when(self, raw, expected):
        op = LazyWhere(condition=Field("s") == "y", other=raw)
        sql_map = op.get_sql_case_when(["s"])
        assert f"ELSE {expected} END" in sql_map["s"]


class TestFormatSettingsEscaping:
    """DataStore and SQLExecutionEngine SETTINGS clauses must escape string values."""

    def test_from_file_with_backslash_csv_delimiter(self, tmp_path):
        csv_path = tmp_path / "backslash.csv"
        csv_path.write_text("a\\b\n1\\2\n3\\4\n", encoding="utf-8")
        df = (
            DataStore.from_file(str(csv_path), format="CSVWithNames")
            .with_format_settings(format_csv_delimiter="\\")
            .to_df()
        )
        assert df["a"].tolist() == [1, 3]
        assert df["b"].tolist() == [2, 4]

    def test_settings_sql_builders_escape_values(self):
        ds = DataStore(table="items").with_format_settings(
            format_csv_delimiter="\\",
            custom_quote="it's",
            both=r"a\'b",
            empty="",
        )
        for sql in (
            ds.to_sql(),
            ds._append_format_settings("SELECT 1"),
            SQLExecutionEngine(ds)._append_settings("SELECT 1"),
        ):
            assert "format_csv_delimiter='\\\\'" in sql
            assert "custom_quote='it''s'" in sql
            assert "both='a\\\\''b'" in sql
            assert "empty=''" in sql


class TestDateTimeStrftimeEscaping:
    """DateTimeMethodExpr strftime format strings must escape backslashes and single quotes."""

    @pytest.mark.parametrize(
        "fmt,expected",
        [
            ("%Y-%m-%d", "%Y-%m-%d"),
            ("%Y's", "%Y''s"),
            (r"%Y\%m", r"%Y\\%m"),
            (r"%Y\'s", r"%Y\\''s"),
            ("", ""),
        ],
    )
    def test_strftime_to_sql_escaping(self, fmt, expected):
        expr = DateTimeMethodExpr(Field("d"), "strftime", (fmt,))
        assert expr.to_sql() == f'formatDateTime("d", \'{expected}\')'

    @pytest.mark.parametrize(
        "fmt,expected",
        [
            ("%Y-%m-%d", "%Y-%m-%d"),
            ("%Y's", "%Y''s"),
            (r"%Y\%m", r"%Y\\%m"),
            (r"%Y\'s", r"%Y\\''s"),
            ("", ""),
        ],
    )
    def test_strftime_evaluator_chdb_escaping(self, fmt, expected):
        df = pd.DataFrame({"d": ["2025-01-02"]})
        evaluator = ExpressionEvaluator(df, DataStore.from_df(df))
        captured = []
        evaluator._execute_sql_expression = lambda sql: captured.append(sql) or pd.Series(["ok"])
        expr = DateTimeMethodExpr(Field("d"), "strftime", (fmt,))
        evaluator._evaluate_datetime_method_chdb(expr)
        assert len(captured) == 1
        assert captured[0] == (
            f"formatDateTime(parseDateTimeBestEffort(toString(\"d\")), '{expected}')"
        )
