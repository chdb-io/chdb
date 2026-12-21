"""chdb's chdb/__init__.py replaces chdb-core's, and chdb wraps chdb-core's Connection,
StreamingResult and Session. Check that what chdb-core provides keeps working through both:
its public names, UDFs and UDAFs in sessions and databases, the tables= bindings, several
active streams and concurrent queries on one connection, error codes, and the ImportError on a
Python the wheel has no helper library for.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

import pandas as pd

import chdb
from chdb.session import Session
from chdb.sqltypes import INT64

_STATE = importlib.import_module("chdb.state")
_UDF = importlib.import_module("chdb.udf")
# chdb-core 26.12 added the database API (chdb.open, chdb.Database), the tables= bindings, and
# connections that run concurrent queries and several active streams.
_CORE_2612 = hasattr(_STATE, "Database")
needs_2612 = unittest.skipUnless(_CORE_2612, "needs chdb-core 26.12 or later")


def _rows(result):
    return str(result).strip().splitlines()


class TestPublicNames(unittest.TestCase):
    def test_chdb_core_names_are_available(self):
        names = [
            "query", "sql", "connect", "PyReader", "ChdbError", "dbapi", "session", "udf",
            "utils", "to_arrowTable", "to_polars", "to_datastore", "chdb_version",
            "engine_version",
        ]
        names += [
            name
            for name in (
                "create_function", "drop_function", "create_aggregate_function",
                "drop_aggregate_function", "NullHandling", "ExceptionHandling", "UDFType",
            )
            if hasattr(chdb._chdb, name)
        ]
        names += [name for name in ("func", "agg") if hasattr(_UDF, name)]
        names += [name for name in ("Database", "open") if hasattr(_STATE, name)]
        self.assertEqual([name for name in names if not hasattr(chdb, name)], [])

    def test_star_import_keeps_the_builtin_open(self):
        self.assertNotIn("open", chdb.__all__)


class TestUDFs(unittest.TestCase):
    def setUp(self):
        self.functions = []
        self.aggregates = []

    def tearDown(self):
        for name in self.functions:
            chdb.drop_function(name)
        for name in self.aggregates:
            chdb.drop_aggregate_function(name)

    def _plus_one(self, name):
        chdb.create_function(name, lambda x: x + 1, [INT64], INT64)
        self.functions.append(name)

    def test_udf_in_a_session(self):
        self._plus_one("compat_udf_session")
        session = Session()
        try:
            self.assertEqual(_rows(session.query("SELECT compat_udf_session(41)", "CSV")), ["42"])
        finally:
            session.close()

    def test_udf_in_query_and_connection(self):
        self._plus_one("compat_udf_query")
        self.assertEqual(_rows(chdb.query("SELECT compat_udf_query(1)", "CSV")), ["2"])
        conn = chdb.connect(":memory:")
        try:
            self.assertEqual(_rows(conn.query("SELECT compat_udf_query(2)", "CSV")), ["3"])
        finally:
            conn.close()

    @needs_2612
    def test_udf_in_a_database_connection(self):
        self._plus_one("compat_udf_database")
        db = chdb.open(":memory:")
        try:
            conn = db.connect()
            self.assertEqual(_rows(conn.query("SELECT compat_udf_database(9)", "CSV")), ["10"])
            conn.close()
        finally:
            db.close()

    def test_arrow_udf_in_a_session(self):
        pc = importlib.import_module("pyarrow.compute")
        chdb.create_function("compat_udf_arrow", lambda x: pc.multiply(x, 10), [INT64], INT64, type="arrow")
        self.functions.append("compat_udf_arrow")
        session = Session()
        try:
            self.assertEqual(_rows(session.query("SELECT compat_udf_arrow(toInt64(4))", "CSV")), ["40"])
        finally:
            session.close()

    @unittest.skipUnless(hasattr(_UDF, "agg"), "needs Python UDAFs")
    def test_udaf_in_a_session(self):
        @chdb.agg([INT64], INT64)
        class compat_udaf_sum:  # noqa: N801 - the class name is the SQL name
            def __init__(self):
                self.total = 0

            def update(self, value):
                self.total += value

            def merge(self, other):
                self.total += other.total

            def evaluate(self):
                return self.total

        self.aggregates.append("compat_udaf_sum")
        session = Session()
        try:
            self.assertEqual(_rows(session.query("SELECT compat_udaf_sum(toInt64(number)) FROM numbers(10)", "CSV")), ["45"])
        finally:
            session.close()


@needs_2612
class TestDatabase(unittest.TestCase):
    def test_connections_of_a_database_share_its_tables(self):
        db = chdb.open(":memory:")
        try:
            self.assertIsInstance(db, chdb.Database)
            first = db.connect()
            first.query("CREATE TABLE compat_db_t (x UInt8) ENGINE = Memory")
            first.query("INSERT INTO compat_db_t VALUES (7)")
            second = db.connect()
            self.assertEqual(_rows(second.query("SELECT x FROM compat_db_t", "CSV")), ["7"])
            first.close()
            second.close()
        finally:
            db.close()

    def test_session_tables_stay_in_the_session(self):
        session = Session()
        try:
            session.query("CREATE TABLE compat_session_t (x UInt8) ENGINE = Memory")
            session.query("INSERT INTO compat_session_t VALUES (5)")
            self.assertEqual(_rows(session.query("SELECT x FROM compat_session_t", "CSV")), ["5"])
        finally:
            session.close()


@needs_2612
class TestTablesBindings(unittest.TestCase):
    SQL = "SELECT sum(a) FROM Python(t)"

    def setUp(self):
        self.tables = {"t": pd.DataFrame({"a": [1, 2, 3]})}

    def test_module_query(self):
        self.assertEqual(_rows(chdb.query(self.SQL, "CSV", tables=self.tables)), ["6"])

    def test_module_query_dataframe(self):
        df = chdb.query("SELECT sum(a) AS s FROM Python(t)", "DataFrame", tables=self.tables)
        self.assertEqual(int(df["s"][0]), 6)

    def test_connection_query_and_stream(self):
        conn = chdb.connect(":memory:")
        try:
            self.assertEqual(_rows(conn.query(self.SQL, "CSV", tables=self.tables)), ["6"])
            stream = conn.send_query(self.SQL, "CSV", tables=self.tables)
            self.assertEqual([row for chunk in stream for row in _rows(chunk)], ["6"])
        finally:
            conn.close()

    def test_session_query(self):
        session = Session()
        try:
            self.assertEqual(_rows(session.query(self.SQL, "CSV", tables=self.tables)), ["6"])
        finally:
            session.close()


@needs_2612
class TestOneConnection(unittest.TestCase):
    def setUp(self):
        self.conn = chdb.connect(":memory:")

    def tearDown(self):
        self.conn.close()

    @staticmethod
    def _drain(stream):
        return [row for chunk in stream for row in _rows(chunk)]

    def test_two_active_streams(self):
        first = self.conn.send_query("SELECT number FROM numbers(5)", "CSV")
        second = self.conn.send_query("SELECT number FROM numbers(3)", "CSV")
        self.assertEqual(self._drain(first), ["0", "1", "2", "3", "4"])
        self.assertEqual(self._drain(second), ["0", "1", "2"])

    def test_query_while_a_stream_is_active(self):
        stream = self.conn.send_query("SELECT number FROM numbers(4)", "CSV")
        self.assertEqual(_rows(self.conn.query("SELECT 42", "CSV")), ["42"])
        self.assertEqual(self._drain(stream), ["0", "1", "2", "3"])

    def test_concurrent_queries(self):
        results = {}

        def run(i):
            results[i] = _rows(self.conn.query(f"SELECT {i} FROM numbers(1)", "CSV"))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, {i: [str(i)] for i in range(8)})


@needs_2612
class TestErrorCodes(unittest.TestCase):
    def test_module_query_error_code(self):
        with self.assertRaises(chdb.ChdbError) as ctx:
            chdb.query("SELECT * FROM compat_missing_table", "CSV")
        self.assertEqual(ctx.exception.error_code, 60)


class TestUnsupportedPython(unittest.TestCase):
    """chdb-core's __init__.py raises ImportError on a Python its stable-ABI module has no helper
    library for, where the module's loader would end the process. chdb's replacement must too."""

    def test_import_raises_import_error(self):
        package_dir = os.path.dirname(os.path.abspath(chdb.__file__))
        extension = os.path.basename(chdb._chdb.__file__)
        if os.path.dirname(os.path.abspath(chdb._chdb.__file__)) != package_dir:
            self.skipTest("chdb-core is not installed next to chdb's __init__.py")
        if extension not in ("_chdb.abi3.so", "_chdb.pyd"):
            self.skipTest(f"{extension} is not the stable-ABI module")
        version = "%d.%d" % sys.version_info[:2]
        helper = chdb._HELPER_PREFIX + version + chdb._HELPER_SUFFIX
        if not os.path.exists(os.path.join(package_dir, helper)):
            self.skipTest("no per-version helper libraries in this build")
        with tempfile.TemporaryDirectory() as root:
            # The package's top-level Python files, and empty stand-ins for its binaries other
            # than this Python's helper library: the check runs before anything is loaded.
            stand_in = os.path.join(root, "chdb")
            os.mkdir(stand_in)
            for name in os.listdir(package_dir):
                source = os.path.join(package_dir, name)
                if not os.path.isfile(source) or name == helper:
                    continue
                if name.endswith(".py"):
                    shutil.copy2(source, stand_in)
                else:
                    open(os.path.join(stand_in, name), "wb").close()
            proc = subprocess.run(
                [sys.executable, "-c", "import chdb"],
                cwd=root,
                env=dict(os.environ, PYTHONPATH=root),
                capture_output=True,
                text=True,
                timeout=300,
            )
        self.assertNotEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ImportError: chdb-core", proc.stderr)
        self.assertIn(f"does not support Python {version}: {helper} is not in", proc.stderr)


if __name__ == "__main__":
    unittest.main()
