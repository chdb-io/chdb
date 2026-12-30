"""Tests for connection string construction in chdb.query()."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import chdb


class _FakeResult:
    def has_error(self):
        return False

    def __str__(self):
        return "1\n"


class _FakeConn:
    def query(self, sql, fmt, *, params=None):
        return _FakeResult()


class _FakeTransientContext:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def mark_dirty_if_mutating(self, sql_class):
        pass


class TestQueryConnStr(unittest.TestCase):
    def _run_query_capturing_conn_str(self, **kwargs):
        captured = []

        def fake_transient(conn_str):
            captured.append(conn_str)
            return _FakeTransientContext(_FakeConn())

        with patch.object(chdb._memory_pool, "transient_connection", side_effect=fake_transient), patch.object(
            chdb, "_classify_sql", return_value="READ_ONLY"
        ):
            chdb.query("SELECT 1", **kwargs)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_options_appended_with_ampersand_when_path_has_query_params(self):
        conn_str = self._run_query_capturing_conn_str(
            path="data.db?mode=ro",
            options={"max_threads": 2},
        )
        self.assertEqual(conn_str, "data.db?mode=ro&max_threads=2")

    def test_flag_and_value_options_with_existing_query_params(self):
        conn_str = self._run_query_capturing_conn_str(
            path="data.db?mode=ro",
            options={"verbose": "", "max_threads": 2},
        )
        self.assertEqual(conn_str, "data.db?mode=ro&verbose&max_threads=2")

    def test_memory_path_with_existing_query_params_and_options(self):
        conn_str = self._run_query_capturing_conn_str(
            path=":memory:?max_threads=1",
            options={"log-level": "test"},
        )
        self.assertEqual(conn_str, ":memory:?max_threads=1&log-level=test")

    def test_debug_format_with_existing_query_params(self):
        conn_str = self._run_query_capturing_conn_str(
            output_format="Debug",
            path="data.db?mode=ro",
        )
        self.assertEqual(conn_str, "data.db?mode=ro&verbose&log-level=test")

    def test_options_appended_with_question_mark_when_path_has_no_query_params(self):
        conn_str = self._run_query_capturing_conn_str(
            path="data.db",
            options={"max_threads": 2},
        )
        self.assertEqual(conn_str, "data.db?max_threads=2")

    def test_path_with_query_params_and_no_options_unchanged(self):
        conn_str = self._run_query_capturing_conn_str(
            path="data.db?mode=ro",
            options=None,
        )
        self.assertEqual(conn_str, "data.db?mode=ro")


if __name__ == "__main__":
    unittest.main()
