"""chdb - in-process OLAP SQL Engine powered by ClickHouse.

This __init__.py ensures chdb-core's engine is properly initialized regardless
of install method (regular pip install, editable install, or upgrade path).

When both chdb (wrapper) and chdb-core (engine) are installed, this file
takes precedence and bootstraps the engine from chdb-core's _chdb extension.
"""

import sys
import os
import threading
import importlib
import atexit
import gc

_this_dir = os.path.dirname(os.path.abspath(__file__))

# For editable installs the local chdb/ directory may shadow chdb-core's
# site-packages directory.  Ensure the latter is on __path__ so that
# `from . import _chdb` and subpackage imports resolve correctly.
for _sp in sys.path:
    if not _sp or not os.path.isdir(_sp):
        continue
    _core_dir = os.path.join(_sp, "chdb")
    if (
        os.path.isdir(_core_dir)
        and os.path.normpath(_core_dir) != os.path.normpath(_this_dir)
        and _core_dir not in __path__
    ):
        __path__.append(_core_dir)


# chdb-core keeps ChdbError and the polars conversion out of its own
# __init__.py, which this file shadows, so both are shared with the engine.
from ._exceptions import ChdbError  # noqa: E402
from .polars_io import to_polars, _require_polars  # noqa: E402

_arrow_format = set({"arrowtable"})
_polars_format = set({"polars"})
_df_format = set({"dataframe", "datastore"})
_process_result_format_funs = {
    "arrowtable": lambda x: to_arrowTable(x),
    "datastore": lambda x: to_datastore(x),
    "polars": lambda x: to_polars(x),
}

g_udf_path = ""

__version__ = "unknown"
try:
    import importlib.metadata

    __version__ = importlib.metadata.version("chdb")
except Exception:
    pass

try:
    core_version = importlib.metadata.version("chdb-core")
except Exception:
    core_version = "unknown"

__chdb_core_version__ = core_version


def _find_chdb_extension():
    """The path of chdb-core's _chdb extension, or None."""
    import importlib.machinery

    for candidate_dir in [_this_dir] + [p for p in __path__ if p != _this_dir]:
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            ext_path = os.path.join(candidate_dir, "_chdb" + suffix)
            if os.path.exists(ext_path):
                return ext_path
    return None


# Mirrored from chdb-core's __init__.py, which this file replaces. The stable-ABI module loads a
# helper library built for each Python X.Y, named <prefix>X.Y<suffix> and found next to the
# module, and its loader ends the process when the file is missing, as on a Python released
# after the wheel was built. Checking first turns that into an ImportError.
if sys.platform == "win32":
    _HELPER_PREFIX, _HELPER_SUFFIX = "pybind11nonlimitedapi_chdb_", ".dll"
elif sys.platform == "darwin":
    _HELPER_PREFIX, _HELPER_SUFFIX = "libpybind11nonlimitedapi_chdb_", ".dylib"
else:
    _HELPER_PREFIX, _HELPER_SUFFIX = "libpybind11nonlimitedapi_chdb_", ".so"


def _unsupported_python_error(package_dir):
    """ImportError for a Python the module has no helper library for, or None."""
    version = "%d.%d" % sys.version_info[:2]
    helper = _HELPER_PREFIX + version + _HELPER_SUFFIX
    if os.path.exists(os.path.join(package_dir, helper)):
        return None
    supported = sorted(
        (name[len(_HELPER_PREFIX):-len(_HELPER_SUFFIX)] for name in os.listdir(package_dir)
         if name.startswith(_HELPER_PREFIX) and name.endswith(_HELPER_SUFFIX)),
        key=lambda v: tuple(int(part) for part in v.split(".") if part.isdigit()),
    )
    if supported:
        supported_text = "It supports Python %s." % ", ".join(supported)
    else:
        supported_text = "It has no helper library for any Python version."
    return ImportError(
        "chdb-core %s does not support Python %s: %s is not in %s. %s"
        % (core_version, version, helper, package_dir, supported_text))


def _preload_chdb_with_deepbind(ext_path=None):
    if sys.platform != "linux":
        return
    if ext_path is None:
        ext_path = _find_chdb_extension()
        if ext_path is None:
            return
    import ctypes

    _RTLD_DEEPBIND = 0x00008
    try:
        ctypes.CDLL(ext_path, mode=sys.getdlopenflags() | _RTLD_DEEPBIND)
    except OSError:
        pass


if sys.version_info[:2] >= (3, 7):
    _ext_path = _find_chdb_extension()
    # The stable-ABI module is _chdb.abi3.so, or _chdb.pyd on Windows.
    if _ext_path is not None and os.path.basename(_ext_path) in ("_chdb.abi3.so", "_chdb.pyd"):
        _error = _unsupported_python_error(os.path.dirname(_ext_path))
        if _error is not None:
            raise _error
    _preload_chdb_with_deepbind(_ext_path)
    try:
        _chdb = importlib.import_module(__name__ + "._chdb")
    except ModuleNotFoundError as e:
        if e.name != __name__ + "._chdb":
            raise
        raise ImportError(
            "chdb-core engine not found. Install it with: pip install chdb-core"
        ) from e
else:
    raise NotImplementedError("Python 3.6 or lower version is not supported")

from ._pool import (  # noqa: E402
    MemoryConnectionPool as _MemoryConnectionPool,
    classify_sql as _classify_sql,
    install_subpackage_hooks as _install_subpackage_hooks,
    is_memory_path as _is_memory_path,
)

_memory_pool = _MemoryConnectionPool(_chdb)
_install_subpackage_hooks(_memory_pool)

# Installed after the pool hooks, so the fork guards wrap the pool's
# sqlitelike instrumentation and fail fast before it takes any pool lock.
from . import _fork  # noqa: E402

_fork.install(sys.modules[__name__], _chdb)

if callable(getattr(_chdb, "engine_version", None)):
    engine_version = str(_chdb.engine_version())


# Close pooled `:memory:` handles and any user-owned Python connections at
# interpreter exit before C++ static destruction runs.
def _close_open_connections():
    _memory_pool.shutdown()

    arrow_mod = sys.modules.get("chdb.arrow")
    if arrow_mod is not None:
        arrow_session_cls = getattr(arrow_mod, "ArrowSession", None)
        if arrow_session_cls is not None:
            for obj in [o for o in gc.get_objects() if isinstance(o, arrow_session_cls)]:
                try:
                    obj.close()
                except Exception:
                    pass

    sqlitelike = sys.modules.get("chdb.state.sqlitelike")
    if sqlitelike is None:
        return
    connection_class = sqlitelike.Connection
    open_connections = [obj for obj in gc.get_objects() if issubclass(type(obj), connection_class)]
    for conn in open_connections:
        try:
            conn.close()
        except Exception:
            pass


def _on_process_exit():
    if _fork.should_fast_exit_on_shutdown():
        _fork.fast_exit_child()
        return
    if _fork.is_forked_after_init():
        return
    _close_open_connections()


atexit.register(_on_process_exit)

chdb_version = tuple(__version__.split("."))


def to_arrowTable(res):
    """Convert query result to PyArrow Table."""
    try:
        import pyarrow as pa
        import pandas as pd  # noqa
    except ImportError:
        print('Please install pyarrow and pandas via "pip install pyarrow pandas"')
        raise ImportError("Failed to import pyarrow or pandas") from None
    if len(res) == 0:
        return pa.Table.from_batches([], schema=pa.schema([]))
    memview = res.get_memview()
    return pa.RecordBatchFileReader(memview.view()).read_all()


def to_datastore(df):
    """Wrap a pandas DataFrame in a chdb DataStore.

    Requires pandas and pyarrow (declared dependencies of the ``chdb`` pip
    package, but absent on ``pip install --no-deps`` installs).
    """
    try:
        from chdb.datastore import DataStore
    except ImportError as e:
        raise ImportError(
            'DataStore output format requires pandas and pyarrow. '
            'Install them via "pip install pandas pyarrow".'
        ) from e
    return DataStore(df)


g_conn_lock = threading.RLock()
_udf_lock = threading.Lock()

from .progress_display import (  # noqa: E402
    is_notebook as _is_notebook,
    create_auto_progress_callback as _create_auto_progress_callback,
)


def _result_error(res):
    """The ChdbError for a failed result, with its error code where chdb-core reports one."""
    error_code = getattr(res, "error_code", None)
    if callable(error_code):
        try:
            return ChdbError(res.error_message(), error_code=error_code())
        except TypeError:
            # ChdbError takes error_code from chdb-core 26.12 on.
            pass
    return ChdbError(res.error_message())


def query(sql, output_format="CSV", path="", udf_path="", params=None, options=None, tables=None):
    """Execute SQL query using chDB engine.

    Args:
        sql: SQL query string to execute
        output_format: Output format (CSV, JSON, Arrow, Parquet, DataFrame, ArrowTable,
            Polars, Debug)
        path: Database file path ("" for in-memory, or a file path)
        udf_path: Path to User-Defined Functions directory
        params: Named query parameters matching placeholders like {key:Type}
        options: Connection options passed to ClickHouse as startup arguments
        tables: Python objects for this query only, by name (chdb-core 26.12 and later)

    Returns:
        Query result in the specified format.

    Raises:
        ChdbError: If the SQL query execution fails
    """
    global g_udf_path
    _fork.check_fork_safety()
    params = params or {}
    options = dict(options or {})
    with _udf_lock:
        if udf_path != "":
            g_udf_path = udf_path
        active_udf_path = g_udf_path
    conn_str = ":memory:" if path == "" else f"{path}"
    if active_udf_path != "":
        options["udf_path"] = active_udf_path
    if output_format == "Debug":
        output_format = "CSV"
        options.setdefault("verbose", "")
        options.setdefault("log-level", "test")
    progress_mode = options.get("progress")
    if isinstance(progress_mode, str):
        progress_mode = progress_mode.lower()
    if progress_mode == "auto":
        options.pop("progress", None)
        if not _is_notebook() and (sys.stdout.isatty() or sys.stderr.isatty()):
            options["progress"] = "tty"
    if options:
        parts = []
        for key, value in options.items():
            if value == "":
                parts.append(f"{key}")
            else:
                parts.append(f"{key}={value}")
        sep = "&" if "?" in conn_str else "?"
        conn_str = f"{conn_str}{sep}{'&'.join(parts)}"

    lower_output_format = output_format.lower()
    result_func = _process_result_format_funs.get(lower_output_format, lambda x: x)
    if lower_output_format in _polars_format:
        # Fail before running the query, like Connection.query does.
        _require_polars(f'output format "{output_format}"')
    if lower_output_format in _arrow_format or lower_output_format in _polars_format:
        output_format = "Arrow"

    # Only pass tables= when given: chdb-core before 26.12 does not take it.
    query_kwargs = {"params": params}
    if tables is not None:
        query_kwargs["tables"] = tables

    if progress_mode != "auto" and _is_memory_path(conn_str):
        sql_class = "READ_ONLY"
        had_error = True
        with _fork.native_operation():
            conn, gen, owner_tid = _memory_pool.borrow()
            try:
                sql_class = _classify_sql(conn, sql)
                if lower_output_format in _df_format:
                    res = conn.query_df(sql, **query_kwargs)
                else:
                    res = conn.query(sql, output_format, **query_kwargs)
            except RuntimeError as e:
                if isinstance(e, ChdbError):
                    raise
                raise ChdbError(str(e)) from e.with_traceback(None)
            else:
                if lower_output_format not in _df_format and res.has_error():
                    raise _result_error(res)
                out = result_func(res)
                had_error = False
                return out
            finally:
                _memory_pool.release(conn, gen, owner_tid, sql_class=sql_class, had_error=had_error)

    with _fork.native_operation(), _memory_pool.transient_connection(conn_str) as ctx:
        conn = ctx.conn
        ctx.mark_dirty_if_mutating(_classify_sql(conn, sql))
        progress_callback = None
        if progress_mode == "auto":
            progress_callback = _create_auto_progress_callback()
            if progress_callback is not None:
                conn.set_progress_callback(progress_callback)

        try:
            if lower_output_format in _df_format:
                res = conn.query_df(sql, **query_kwargs)
            else:
                res = conn.query(sql, output_format, **query_kwargs)
        except RuntimeError as e:
            if isinstance(e, ChdbError):
                raise
            raise ChdbError(str(e)) from e.with_traceback(None)
        else:
            if lower_output_format not in _df_format and res.has_error():
                raise _result_error(res)
            return result_func(res)
        finally:
            if progress_callback is not None:
                progress_callback.close()
                conn.set_progress_callback(None)


sql = query

PyReader = _chdb.PyReader

# UDF/UDAF module-level surfaces. Mirrored from chdb-core but guarded with
# hasattr so chdb keeps working against older chdb-core releases: the scalar
# names pre-date the `promote create_function to module-level API` refactor
# (e.g. 26.3.0), and the aggregate ones were added later still.
_udf_exports = []
for _name in (
    "create_function",
    "drop_function",
    "create_aggregate_function",
    "drop_aggregate_function",
    "NullHandling",
    "ExceptionHandling",
    "UDFType",
):
    if hasattr(_chdb, _name):
        globals()[_name] = getattr(_chdb, _name)
        _udf_exports.append(_name)

_lazy_submodules = {"agents", "arrow", "dbapi", "session", "udf", "utils"}

# Decorators re-exported from chdb.udf. `agg` is absent on chdb-core releases
# that pre-date Python UDAF support.
_udf_decorators = ("func", "agg")


def _import_udf_decorator(name):
    """Return ``chdb.udf.<name>``, or None when this chdb-core build lacks it."""
    try:
        return getattr(importlib.import_module(f"{__name__}.udf"), name)
    except (ImportError, AttributeError):
        return None


# chdb-core's own __init__.py, which this file replaces, also exports its two-level database
# API from 26.12 on. Resolved on first use, like connect(), so `import chdb` imports nothing more.
# `open` stays out of __all__: `from chdb import *` would replace the builtin open().
_state_exports = ("Database", "open")


def _import_state_export(name):
    """Return ``chdb.state.<name>``, or None when this chdb-core build lacks it."""
    try:
        value = getattr(importlib.import_module(f"{__name__}.state"), name)
    except (ImportError, AttributeError):
        return None
    _fork.ensure_sqlitelike_patched()
    if name == "open":
        import functools

        core_open = value

        @functools.wraps(core_open)
        def value(*args, **kwargs):
            _fork.check_fork_safety()
            return core_open(*args, **kwargs)

    return value


def __getattr__(name):
    if name == "engine_version":
        with _fork.native_operation():
            ver = _memory_pool.resolve_engine_version(core_version)
        globals()["engine_version"] = ver
        return ver
    if name in _lazy_submodules:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        _fork.ensure_sqlitelike_patched()
        return module
    if name in _udf_decorators:
        decorator = _import_udf_decorator(name)
        if decorator is not None:
            globals()[name] = decorator
            return decorator
    if name in _state_exports:
        value = _import_state_export(name)
        if value is not None:
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    names = set(globals().keys()) | _lazy_submodules | {"engine_version"}
    names |= {name for name in _state_exports if _import_state_export(name) is not None}
    return sorted(names)


def connect(*args, **kwargs):
    _fork.check_fork_safety()
    from .state import connect as _connect

    _fork.ensure_sqlitelike_patched()
    return _connect(*args, **kwargs)

for _name in _udf_decorators:
    _decorator = _import_udf_decorator(_name)
    if _decorator is not None:
        globals()[_name] = _decorator
        _udf_exports.append(_name)


def query_arrow(sql, *, path="", params=None, settings=None, options=None):
    """Return a PyArrow table via chDB's direct C Data result path.

    Unlike ``query(sql, 'ArrowTable')``, this does not encode Arrow IPC.
    Requires a chdb-core build with the native Python Arrow bridge.
    """
    from .arrow import query_arrow as _query_arrow

    return _query_arrow(sql, path=path, params=params, settings=settings, options=options)


def query_arrow_batches(sql, *, path="", params=None, settings=None, options=None):
    """Return a closable iterator of PyArrow batches from a streaming query."""
    from .arrow import query_arrow_batches as _query_arrow_batches

    return _query_arrow_batches(sql, path=path, params=params, settings=settings, options=options)

__all__ = [
    "_chdb",
    "PyReader",
    "ChdbError",
    "query",
    "query_arrow",
    "query_arrow_batches",
    "sql",
    "chdb_version",
    "engine_version",
    "to_arrowTable",
    "to_datastore",
    "to_polars",
    "dbapi",
    "session",
    "udf",
    "utils",
    "connect",
    "arrow",
    "agents",
] + _udf_exports
