"""
Core DataStore class - main entry point for data operations
"""

import itertools
import math
import time
import weakref
from contextlib import contextmanager
from datetime import datetime, date
import pandas as pd
import numpy as np
from typing import Any, Optional, List, Dict, Tuple, Union, TYPE_CHECKING
from copy import copy

if TYPE_CHECKING:
    from .column_expr import ColumnExpr
    from .groupby import LazyGroupBy
    from .case_when import CaseWhenBuilder
    from .query_planner import ExecutionSegment, QueryPlan

from .expressions import (
    ArithmeticExpression,
    Field,
    Expression,
    Literal,
    RowPosition,
    Star,
    bind_projection_item,
    projection_name,
    qualify_columns,
)
from .conditions import Condition
from .utils import (
    immutable,
    ignore_copy,
    format_identifier,
    normalize_ascending,
    map_agg_func,
    row_position_scope,
    DEFAULT_ROW_POSITION,
    compose_slice,
    merge_orderby_fields,
)
from .exceptions import (
    QueryError,
    ConnectionError,
    ExecutionError,
    UnsupportedOperationError,
    translate_remote_error,
)
from .connection import Connection, QueryResult
from .executor import Executor
from .table_functions import create_table_function, FileTableFunction, PythonTableFunction, TableFunction
from .uri_parser import parse_uri
from .pandas_compat import PandasCompatMixin
from .lazy_ops import LazyOp, LazyRelationalOp
from .sql_executor import (
    ExtractedClauses,
    extract_clauses_from_ops,
    build_groupby_select_fields,
    SQLExecutionEngine,
    SQLBuildResult,
)
from .config import (
    get_logger,
    config as _global_config,
    DataStoreConfig,
    is_cache_enabled,
    get_cache_ttl,
    get_profiler,
    is_profiling_enabled,
)
from .adapters import get_adapter, SourceAdapter

__all__ = ["DataStore"]

# Sentinel value to distinguish "no argument passed" from "None passed explicitly"
_MISSING = object()


def _dtype_null_is_nan(dtype) -> bool:
    """Whether a pandas column of ``dtype`` is never NA or holds NaN/NaT for it."""
    if isinstance(dtype, pd.StringDtype):
        na_value = dtype.na_value
        return isinstance(na_value, float) and math.isnan(na_value)
    if isinstance(dtype, pd.DatetimeTZDtype):
        return True
    return isinstance(dtype, np.dtype) and dtype.kind in "biufmM"


def _clickhouse_type_null_is_nan(ch_type: str) -> bool:
    """Whether a column of ClickHouse type ``ch_type`` materializes in pandas
    as never-NA or with NaN/NaT for NULL (Float, String, Date/DateTime)."""
    ch_type = ch_type.strip()
    if ch_type.startswith("LowCardinality(") and ch_type.endswith(")"):
        ch_type = ch_type[len("LowCardinality(") : -1]
    if not (ch_type.startswith("Nullable(") and ch_type.endswith(")")):
        return True
    inner = ch_type[len("Nullable(") : -1]
    return inner.startswith(("Float", "String", "FixedString", "Date"))


def _dtype_value_kind(dtype) -> Optional[str]:
    """The kind of values ('int', 'float', 'bool' or 'str') a pandas column
    of ``dtype`` holds, numpy or nullable; None for any other dtype (object,
    datetime, categorical, a pd.NA string dtype, ...)."""
    if isinstance(dtype, pd.StringDtype):
        return "str" if _dtype_null_is_nan(dtype) else None
    if isinstance(dtype, pd.CategoricalDtype):
        return None
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    return None


def _clickhouse_type_value_kind(ch_type: str) -> Optional[str]:
    """``_dtype_value_kind`` of the column a ClickHouse type materializes as."""
    ch_type = ch_type.strip()
    for wrapper in ("LowCardinality(", "Nullable(", "LowCardinality("):
        if ch_type.startswith(wrapper) and ch_type.endswith(")"):
            ch_type = ch_type[len(wrapper) : -1]
    if ch_type.startswith("Float"):
        return "float"
    if ch_type.startswith(("Int", "UInt")):
        return "int"
    if ch_type == "Bool":
        return "bool"
    if ch_type.startswith(("String", "FixedString")):
        return "str"
    return None


def _projected_value_kinds(fields, kinds: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    """Value kinds (see ``_column_value_kinds``) of a SELECT field list's output."""
    from .column_expr import ColumnExpr
    from .expressions import is_star_item, projection_name

    projected = dict(kinds) if any(is_star_item(f) for f in fields) else {}
    for item in fields:
        if is_star_item(item):
            continue
        if isinstance(item, str):
            name = item.strip('"')
            projected[name] = kinds.get(name)
            continue
        expr = item._expr if isinstance(item, ColumnExpr) else item
        name = projection_name(expr) if isinstance(expr, Expression) else None
        if name is not None:
            projected[name] = kinds.get(expr.name) if isinstance(expr, Field) else None
    return projected


def _sql_replacement_keeps_dtype(kind: Optional[str], other, variant: bool = False) -> bool:
    """
    Whether SQL's if()/CASE of a column holding values of ``kind`` (see
    ``_dtype_value_kind``) and the scalar replacement ``other`` gives what
    pandas' where()/mask() gives: the column's dtype and ``other`` as that
    dtype holds it. pandas turns the column into object for a replacement of
    another kind (a str into numbers, a number into bools, ...), or into
    float for a float into ints, which SQL's common type doesn't reproduce.
    With ``variant``, a number into strings is kept as a number too (the
    CASE casts both branches to a Variant, see ``WhereMaskCaseExpr``).
    """
    if isinstance(other, (bool, np.bool_)):
        return kind == "bool"
    if isinstance(other, (int, np.integer)):
        return kind in ("int", "float") or (variant and kind == "str")
    if isinstance(other, (float, np.floating)):
        return not math.isnan(other) and (kind == "float" or (variant and kind == "str"))
    if isinstance(other, str):
        return kind == "str"
    return False


_PROVENANCE_TOKENS = itertools.count(1)


def _token(obj) -> int:
    """A number naming ``obj``; unlike ``id()`` it is never reused after the
    object is gone, so lineages can name ops without keeping them alive."""
    token = obj.__dict__.get("_provenance_token")
    if token is None:
        token = obj.__dict__["_provenance_token"] = next(_PROVENANCE_TOKENS)
    return token


_ROW_OPS = frozenset({"WHERE", "ORDER BY", "LIMIT", "OFFSET", "PANDAS_FILTER"})


def _op_effect(op) -> tuple:
    """
    ``(token, effect)`` of an op in a lineage, where ``effect`` says what it
    does to columns and rows without holding its data: ``("rows",)``,
    ``("assign", column)``, ``("select", names, keeps_others, computed)``,
    ``("columns",)`` (drops or selects columns, keeping values and rows),
    ``("values",)`` (keeps the rows, changes values of unknown columns) or
    ``("other",)``.
    """
    from .expressions import is_star_item, projection_name
    from .lazy_ops import (
        LazyAsType,
        LazyAssignCallable,
        LazyColumnAssignment,
        LazyColumnSelection,
        LazyDropColumns,
        LazyFillNA,
        LazyMask,
        LazyQuery,
        LazyRenameColumns,
        LazyWhere,
    )

    cached = op.__dict__.get("_provenance_effect")
    if cached is not None:
        return cached
    effect = ("other",)
    if isinstance(op, LazyRelationalOp):
        if op.op_type in _ROW_OPS:
            effect = ("rows",)
        elif op.op_type == "SELECT":
            fields = op.fields or []
            if any(is_star_item(f) for f in fields):
                computed = frozenset(projection_name(f) for f in fields if not is_star_item(f))
                effect = ("select", computed, True, computed)
            else:
                plain = frozenset(
                    f if isinstance(f, str) else f.name
                    for f in fields
                    if isinstance(f, str) or (isinstance(f, Field) and not f.alias)
                )
                names = frozenset(projection_name(f) for f in fields)
                effect = ("select", plain, False, names - plain)
    elif isinstance(op, LazyQuery):
        effect = ("rows",)
    elif isinstance(op, (LazyColumnAssignment, LazyAssignCallable)):
        effect = ("assign", op.column)
    elif isinstance(op, (LazyColumnSelection, LazyDropColumns)):
        effect = ("columns",)
    elif isinstance(op, (LazyAsType, LazyFillNA, LazyMask, LazyRenameColumns, LazyWhere)):
        effect = ("values",)
    cached = op.__dict__["_provenance_effect"] = (_token(op), effect)
    return cached


def _group_key_names(keys) -> set:
    return {k.name if isinstance(k, Field) else str(k) for k in keys or ()}


def _columns_read(value) -> Optional[set]:
    """
    Names of the columns a value reads, including its group keys; ``None``
    if unknown.
    """
    from .column_expr import ColumnExpr
    from .lazy_result import LazyCondition, LazySeries

    if isinstance(value, Expression):
        return value.columns_read()
    if isinstance(value, LazyCondition):
        return _columns_read(value.condition)
    if isinstance(value, LazySeries):
        if value._executor is not None:
            return None
        parts = [value._column_expr, *value._args, *value._kwargs.values()]
        names = _group_key_names(value._op_groupby_cols)
    elif isinstance(value, ColumnExpr):
        if value._exec_mode == "expr":
            parts = [value._expr]
        elif value._exec_mode in ("method", "agg"):
            parts = [value._source, *value._method_args, *value._method_kwargs.values()]
        elif value._exec_mode == "op":
            parts = [value._op_source, *value._op_args, *value._op_kwargs.values()]
        else:
            return None
        names = _group_key_names(value._groupby_fields) | _group_key_names(
            value._op_groupby_cols
        )
    else:
        return None if _is_lazy_value(value) else set()
    for part in parts:
        part_names = _columns_read(part)
        if part_names is None:
            return None
        names |= part_names
    return names


def _reads_within(reads: Optional[set], names) -> bool:
    """Whether every column in ``reads`` is one of ``names``; False when the
    columns read are unknown (``None``)."""
    return reads is not None and reads <= set(names)


def _may_read(reads: Optional[set], names) -> bool:
    """Whether ``reads`` may include one of ``names``; True when the columns
    read are unknown (``None``)."""
    names = set(names)
    return bool(names) and (reads is None or bool(reads & names))


def _keeps_read_columns(
    effect: tuple, reads: Optional[set], rowwise: bool, values_only: bool = False
) -> bool:
    """
    Whether an op with ``effect`` (see ``_op_effect``) keeps the values of the
    columns in ``reads`` (``None``: unknown columns) and, unless ``rowwise``,
    the rows. Unless ``values_only``, the columns must also still be there: a
    projection or drop that leaves one out doesn't keep it.
    """
    kind = effect[0]
    if kind == "rows":
        return rowwise
    if kind == "columns":
        return values_only
    if kind == "assign":
        return not _may_read(reads, {effect[1]})
    if kind == "select":
        names, keeps_others, computed = effect[1], effect[2], effect[3]
        if keeps_others or values_only:
            return not _may_read(reads, computed)
        return _reads_within(reads, names)
    return False


def _keeps_rows(effect: tuple) -> bool:
    """Whether an op with ``effect`` keeps the rows and their order."""
    return effect[0] in ("select", "assign", "columns", "values")


def _is_row_wise(value) -> bool:
    """Whether a value is computed row by row, so a row of it depends only on
    the same row of its input (see ``Expression.is_row_wise``)."""
    from .column_expr import ColumnExpr
    from .lazy_result import LazyCondition

    if isinstance(value, LazyCondition):
        value = value.condition
    if isinstance(value, ColumnExpr):
        if value._exec_mode != "expr" or value._expr is None:
            return False
        value = value._expr
    return isinstance(value, Expression) and value.is_row_wise


def _label_source_rows(df: pd.DataFrame, build_result) -> pd.DataFrame:
    """
    Label the rows of ``df``, the result of ``build_result``'s SQL, with
    their source positions, as pandas labels the rows it reads from a file
    (see ``SQLExecutionEngine.build_sql_from_plan``).
    """
    column = build_result.row_label_column
    if column is not None and column in df.columns:
        labels = df[column].to_numpy(dtype=np.int64)
        df = df.drop(columns=[column])
        df.index = pd.Index(labels)
        if not build_result.rows_sorted and not df.index.is_monotonic_increasing:
            # Unsorted rows are in source order
            df = df.sort_index(kind="stable")
    elif build_result.row_label_start:
        start = build_result.row_label_start
        df.index = pd.RangeIndex(start, start + len(df))
    return df


def _pandas_groupby_agg(segment):
    """
    The aggregation of ``segment`` when pandas can run the whole segment, as
    a categorical group key needs: the aggregation has a pandas form and no
    SELECT computes a column (with pandas, a SELECT only picks the columns
    SQL computed, so an assigned column would be missing or keep its old
    values). None otherwise.
    """
    from .query_planner import QueryPlanner

    groupby_agg = segment.plan.groupby_agg if segment.plan else None
    if groupby_agg is None or not groupby_agg.runs_in_pandas():
        return None
    if any(
        isinstance(op, LazyRelationalOp) and QueryPlanner._computed_columns_of(op)
        for op in segment.ops
    ):
        return None
    return groupby_agg


def _is_lazy_value(value) -> bool:
    """Whether ``value`` is an unevaluated expression or lazy result."""
    return isinstance(value, Expression) or hasattr(value, "_execute")


def _reads_null_as_nan(expr: Expression, kinds: Dict[str, bool]) -> bool:
    """Whether every column ``expr`` reads is True in ``kinds``; False when
    the columns it reads aren't known."""
    return _reads_within(expr.columns_read(), {name for name, kind in kinds.items() if kind})


def _assigned_null_as_nan(op, kinds: Dict[str, bool]) -> bool:
    """
    Whether the column a LazyColumnAssignment produces is never NA or NA only
    as NaN/NaT, given ``kinds`` of the columns it reads; False if unknown.
    """
    from .column_expr import ColumnExpr

    value = op.expr
    if not op.reads_frame:
        return False
    if isinstance(value, ColumnExpr):
        if value._exec_mode != "expr" or value._expr is None:
            return False
        value = value._expr
    if isinstance(value, Expression):
        return _reads_null_as_nan(value, kinds)
    if isinstance(value, (pd.Series, pd.Index, np.ndarray)):
        return _dtype_null_is_nan(value.dtype)
    if pd.api.types.is_scalar(value):
        return _dtype_null_is_nan(pd.Series([value]).dtype)
    return False


_CLICKHOUSE_NUMERIC_TYPES = frozenset(
    {"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float32", "Float64"}
)


def _clickhouse_type_numpy_dtype(ch_type: str) -> Optional[np.dtype]:
    """NumPy dtype of a numeric column of ClickHouse type ``ch_type`` in
    pandas (int8 for Nullable(Int8)), or None for other types."""
    ch_type = ch_type.strip()
    for wrapper in ("LowCardinality(", "Nullable("):
        if ch_type.startswith(wrapper) and ch_type.endswith(")"):
            ch_type = ch_type[len(wrapper) : -1]
    return np.dtype(ch_type.lower()) if ch_type in _CLICKHOUSE_NUMERIC_TYPES else None


def _assigned_numpy_dtype(op, dtypes: Dict[str, np.dtype]) -> Optional[np.dtype]:
    """NumPy dtype (see ``_column_numpy_dtypes``) of the column a
    LazyColumnAssignment produces, or None if unknown."""
    from .column_expr import ColumnExpr
    from .lazy_ops import numpy_result_dtype

    value = op.expr
    if isinstance(value, ColumnExpr):
        if value._exec_mode != "expr":
            return None
        value = value._expr
    if not op.reads_frame or not isinstance(value, Expression):
        return None
    return numpy_result_dtype(value, dtypes)


def _projected_numpy_dtypes(fields, dtypes: Dict[str, np.dtype]) -> Dict[str, np.dtype]:
    """NumPy dtypes (see ``_column_numpy_dtypes``) of a SELECT field list's output."""
    from .column_expr import ColumnExpr
    from .expressions import is_star_item, projection_name
    from .lazy_ops import numpy_result_dtype

    projected = dict(dtypes) if any(is_star_item(f) for f in fields) else {}
    for item in fields:
        if is_star_item(item):
            continue
        if isinstance(item, str):
            name = item.strip('"')
            projected[name] = dtypes.get(name)
            continue
        expr = item._expr if isinstance(item, ColumnExpr) else item
        name = projection_name(expr) if isinstance(expr, Expression) else None
        if name is not None:
            projected[name] = numpy_result_dtype(expr, dtypes)
    return projected


def _projected_null_kinds(fields, kinds: Dict[str, bool]) -> Dict[str, bool]:
    """Null kinds (see ``_column_null_kinds``) of a SELECT field list's output."""
    from .column_expr import ColumnExpr
    from .conditions import NullSafeCondition
    from .expressions import is_star_item, projection_name

    projected = dict(kinds) if any(is_star_item(f) for f in fields) else {}
    for item in fields:
        if is_star_item(item):
            continue
        if isinstance(item, str):
            name = item.strip('"')
            projected[name] = kinds.get(name, False)
            continue
        expr = item._expr if isinstance(item, ColumnExpr) else item
        name = projection_name(expr) if isinstance(expr, Expression) else None
        if name is None:
            continue
        if isinstance(expr, NullSafeCondition):
            # Rendered as toBool(ifNull(...)): never NULL
            projected[name] = True
        elif expr.find(Condition):
            # A plain SQL comparison is NULL for a NULL input
            projected[name] = False
        else:
            projected[name] = _reads_null_as_nan(expr, kinds)
    return projected

# Source types that map to a ClickHouse connection (see ADAPTER_MAP in
# adapters.py, where 'remote'/'remotesecure' both resolve to ClickHouseAdapter).
# Compare against source_type.lower() since it is stored as given.
_CLICKHOUSE_SOURCE_TYPES = frozenset({"clickhouse", "remote", "remotesecure"})


def _reads_tsv_crlf(path, format) -> bool:
    """Whether a file source should read \\r\\n line ends as \\n.

    TSV files written in text mode on Windows end their lines with \\r\\n, which
    ClickHouse's TSV reader rejects unless input_format_tsv_crlf_end_of_line is set,
    while pandas reads both. The raw TSV formats ignore that setting and would keep
    the \\r in the last column, so they are left to fail as before.
    """
    if not format and isinstance(path, str):
        from .uri_parser import _infer_format_from_path

        format = _infer_format_from_path(path)
    name = (format or "").lower()
    return name.startswith(("tsv", "tabseparated")) and "raw" not in name


class DataStore(PandasCompatMixin):
    """
    DataStore - Pandas-like data manipulation with SQL generation.

    Example:
        >>> ds = DataStore("file", path="data.parquet")
        >>> ds.connect()
        >>> result = ds.select("name", "age").filter(ds.age > 18).execute()

    Logging Configuration:
        >>> import logging
        >>> DataStore.config.log_level = logging.DEBUG  # Enable debug logging
        >>> DataStore.config.enable_debug()  # Or use convenience method
    """

    # Class-level config for all DataStore instances
    config: DataStoreConfig = _global_config

    # Sensitive fields to mask in repr/str output
    _SENSITIVE_FIELDS = frozenset(
        {
            "password",
            "secret",
            "token",
            "key",
            "api_key",
            "secret_key",
            "access_key",
            "secret_access_key",
        }
    )
    _MASKED_VALUE = "***"

    # Provenance (see _frozen and _lineage)
    _frozen_lineage = None  # set on a frozen view: the state it was taken at
    _frozen_origin = None  # weak reference from a frozen view to its DataStore
    _frozen_memo = None  # this DataStore's frozen view of its current state
    _lineage_base = None  # lineage kept when the pipeline's ops are rewritten

    def __init__(
        self,
        source: Union[str, pd.DataFrame] = None,
        table: str = None,
        database: str = ":memory:",
        connection: Connection = None,
        **kwargs,
    ):
        """
        Initialize DataStore.

        Args:
            source: Data source - can be:
                   - pandas DataFrame: wrap directly for manipulation
                   - str: source type ('file', 's3', 'mysql', 'clickhouse', etc.)
                   - None: create empty DataStore
            table: Table name (for regular tables or remote ClickHouse)
            database: Database path (":memory:" for in-memory, or file path)
            connection: Existing Connection object (creates new if None)
            **kwargs: Additional parameters (path, url, format, host, etc.)

        Examples:
            >>> # From pandas DataFrame (most convenient)
            >>> df = pd.DataFrame({'name': ['Alice', 'Bob'], 'age': [25, 30]})
            >>> ds = DataStore(df)

            >>> # Local file (auto-detect format)
            >>> ds = DataStore("file", path="data.parquet")

            >>> # Local file (explicit format)
            >>> ds = DataStore("file", path="data.csv", format="CSV")

            >>> # S3 data (auto-detect format)
            >>> ds = DataStore("s3", url="s3://bucket/data.parquet", nosign=True)

            >>> # S3 data (with credentials and explicit format)
            >>> ds = DataStore("s3", url="s3://bucket/data.parquet",
            ...                access_key_id="KEY", secret_access_key="SECRET",
            ...                format="Parquet")

            >>> # MySQL database
            >>> ds = DataStore("mysql", host="localhost:3306",
            ...                database="mydb", table="users",
            ...                user="root", password="pass")

            >>> # Regular ClickHouse table (no table function)
            >>> ds = DataStore(table="my_table")
        """
        # Handle backward compatibility: source_type keyword argument
        if "source_type" in kwargs:
            if source is None:
                source = kwargs.pop("source_type")
            else:
                # If both provided, just remove from kwargs to avoid passing to connection
                kwargs.pop("source_type")

        # Extract DataFrame constructor kwargs (index, columns, dtype) before other processing
        # These should be passed to pd.DataFrame() when creating from dict/list/etc
        df_constructor_kwargs = {}
        for key in ["index", "columns", "dtype"]:
            if key in kwargs:
                df_constructor_kwargs[key] = kwargs.pop(key)

        # Handle columns-only construction: DataStore(columns=['A', 'B', 'C'])
        # This creates an empty DataFrame with specified columns
        if source is None and "columns" in df_constructor_kwargs:
            df = pd.DataFrame(**df_constructor_kwargs)
            self._init_from_dataframe(df, database, connection, **kwargs)
            return

        # Handle pandas Series input - convert to DataFrame
        if isinstance(source, pd.Series):
            df = source.to_frame()
            if df_constructor_kwargs:
                # Apply any index override
                if "index" in df_constructor_kwargs:
                    df.index = df_constructor_kwargs["index"]
            self._init_from_dataframe(df, database, connection, **kwargs)
            return

        # Handle DataFrame input directly
        if isinstance(source, pd.DataFrame):
            # Initialize with DataFrame - delegate to _init_from_dataframe
            self._init_from_dataframe(source, database, connection, **kwargs)
            return

        # Handle dict input - convert to DataFrame first
        if isinstance(source, dict):
            df = pd.DataFrame(source, **df_constructor_kwargs)
            self._init_from_dataframe(df, database, connection, **kwargs)
            return

        # Handle list/tuple input (list of lists or list of dicts)
        if isinstance(source, (list, tuple)):
            df = pd.DataFrame(source, **df_constructor_kwargs)
            self._init_from_dataframe(df, database, connection, **kwargs)
            return

        # Handle numpy array input
        if isinstance(source, np.ndarray):
            df = pd.DataFrame(source, **df_constructor_kwargs)
            self._init_from_dataframe(df, database, connection, **kwargs)
            return

        # Handle file path input directly (convenience feature)
        # Detect if source looks like a file path and convert to proper format
        import os

        if isinstance(source, str) and source not in (
            "chdb",
            "file",
            "s3",
            "gcs",
            "http",
            "https",
            "mysql",
            "postgresql",
            "postgres",
            "clickhouse",
            "remote",
            "mongodb",
            "mongo",
            "sqlite",
            "redis",
            "azure",
            "azureblob",
            "hdfs",
            "iceberg",
            "hudi",
            "delta",
            "deltalake",
            "numbers",
            "generaterandom",
            "python",
            "url",
            "remotesecure",
        ):
            # Check if it looks like a file path (has extension or path separators)
            if (
                "/" in source
                or "\\" in source
                or source.endswith(
                    (
                        ".parquet",
                        ".csv",
                        ".tsv",
                        ".json",
                        ".jsonl",
                        ".arrow",
                        ".feather",
                        ".orc",
                        ".avro",
                    )
                )
            ):
                # Auto-convert file path to proper format
                kwargs["path"] = source
                source = "file"

        self.source_type = source or "chdb"
        self.table_name = table
        self.connection_params = kwargs

        # Table function support
        self._table_function: Optional[TableFunction] = None
        self._format_settings: Dict[str, Any] = {}

        # Source DataFrame (for from_df() - enables on-demand PythonTableFunction creation)
        self._source_df = None
        self._source_df_name: Optional[str] = None

        # Determine if this is a table function source (external data sources)
        # These sources use table functions and should always use :memory: for chDB
        table_function_sources = [
            "file",
            "s3",
            "gcs",
            "http",
            "https",
            "url",
            "mysql",
            "postgresql",
            "postgres",
            "clickhouse",
            "remote",
            "remotesecure",
            "mongodb",
            "mongo",
            "sqlite",
            "redis",
            "azure",
            "azureblob",
            "hdfs",
            "iceberg",
            "hudi",
            "delta",
            "deltalake",
            "numbers",
            "generaterandom",
            "python",
        ]
        is_table_function_source = source and source.lower() in table_function_sources

        # For table function sources, the 'database' parameter refers to the REMOTE
        # database name (e.g., MySQL database, ClickHouse database), NOT the local
        # chDB database path. chDB should always use :memory: for these sources.
        if is_table_function_source:
            self.database = ":memory:"
        else:
            self.database = database

        # Create table function if source is specified
        # For remote database sources (clickhouse, mysql, etc.), only create
        # the table function when a table is specified. Connection-level
        # DataStore (no table) should NOT have a table function — metadata
        # operations like databases()/tables() work via adapters instead.
        remote_db_table_sources = [
            "clickhouse",
            "remote",
            "mysql",
            "postgresql",
            "postgres",
            "mongodb",
            "mongo",
            "sqlite",
        ]
        is_remote_db_source = source and source.lower() in remote_db_table_sources
        # For MongoDB, 'collection' serves the same role as 'table'
        has_table_equivalent = table or (
            source and source.lower() in ("mongodb", "mongo") and kwargs.get("collection")
        )
        skip_table_function = is_remote_db_source and not has_table_equivalent

        if source and source.lower() != "chdb" and not skip_table_function:
            try:
                # For database sources with explicit table, pass table name
                if table and is_remote_db_source:
                    kwargs["table"] = table

                # For database sources, pass the database name to the table function
                # (this is the REMOTE database, not the local chDB path)
                if (
                    database
                    and database != ":memory:"
                    and is_remote_db_source
                ):
                    kwargs["database"] = database

                self._table_function = create_table_function(source, **kwargs)
            except Exception:
                # If table function creation fails, it might be a regular table
                # We'll treat it as a regular table and table_function remains None
                pass

        # Here rather than in from_file, so that DataStore("x.tsv"), DataStore("file", ...)
        # and DataStore.uri() read Windows line ends too
        if (
            source
            and source.lower() == "file"
            and _reads_tsv_crlf(kwargs.get("path"), kwargs.get("format"))
        ):
            self._format_settings["input_format_tsv_crlf_end_of_line"] = 1

        # Query state
        self._select_fields: List[Expression] = []
        self._select_star: bool = (
            False  # True when SELECT * is used (possibly with additional computed columns)
        )
        self._where_condition: Optional[Condition] = None
        self._joins: List[tuple] = (
            []
        )  # [(table/datastore, join_type, on_condition), ...]
        self._groupby_fields: List[Expression] = []
        self._having_condition: Optional[Condition] = None
        self._orderby_fields: List[tuple] = []  # [(field, ascending), ...]
        self._orderby_kind: str = "quicksort"  # Sort algorithm (matches pandas default)
        self._limit_value: Optional[int] = None
        self._offset_value: Optional[int] = None
        self._distinct: bool = False
        self._distinct_subset: Optional[List[str]] = None  # For LIMIT 1 BY subset_cols

        # INSERT/UPDATE/DELETE state
        self._insert_columns: List[str] = []
        self._insert_values: List[List[Any]] = []
        self._insert_select: Optional["DataStore"] = None
        self._update_fields: List[tuple] = []  # [(field, value), ...]
        self._delete_flag: bool = False

        # Subquery support
        self._alias: Optional[str] = None
        self._is_subquery: bool = False

        # Connection and execution
        self._connection: Optional[Connection] = connection
        self._executor: Optional[Executor] = None
        self._schema: Optional[Dict[str, str]] = None

        # Configuration
        self.quote_char = '"'

        # Lazy execution support
        self._lazy_ops: List[LazyOp] = []  # Lazy operation chain

        # Generate unique variable name for chDB Python() table function
        # This ensures thread-safety and concurrent execution support
        import uuid

        self._df_var_name: str = f"__ds_df_{uuid.uuid4().hex}__"

        # Operation tracking for explain()
        self._operation_history: List[Dict[str, Any]] = []
        self._original_source_desc: Optional[str] = (
            None  # Preserve original data source for explain()
        )

        # Logger instance
        self._logger = get_logger()

        # Cache state for executed results
        # This implements intelligent automatic caching to avoid re-execution
        # when repr/__str__ are called multiple times
        self._cached_result: Optional[pd.DataFrame] = None
        self._cache_version: int = 0  # Incremented when operations are added
        self._cached_at_version: int = -1  # Version when cache was created
        self._cache_timestamp: Optional[float] = None  # For TTL support
        # Memoized metadata probes/counts, keyed by _cache_version (see _meta_memo)
        self._metadata_memo: Dict[Any, Any] = {}

        # Computed columns tracking for chained assign support
        # Maps column alias -> original Expression (before any aliasing)
        # This allows ds['computed_col'] to return the full expression
        # instead of just Field('computed_col')
        self._computed_columns: Dict[str, Expression] = {}

        # Index preservation for lazy SQL execution
        # Tracks index info when DataFrame has a custom index (from set_index())
        # Format: {'name': index_name, 'names': [names_for_multiindex]} or None
        self._index_info: Optional[Dict[str, Any]] = None

        # Remote connection mode support
        # 'connection' = only host/user/password, no db/table
        # 'database' = has database but no table
        # 'table' = has both (normal mode, existing behavior)
        self._connection_mode: str = "table"  # default

        # Default context for queries (set via use())
        self._default_schema: Optional[str] = None
        self._default_database: Optional[str] = None
        self._default_table: Optional[str] = None

        # Remote connection parameters (for metadata operations)
        self._remote_params: Dict[str, Any] = {}

        # Detect connection mode for remote database sources
        remote_db_sources = [
            "clickhouse",
            "remote",
            "remotesecure",
            "mysql",
            "postgresql",
            "postgres",
        ]
        clickhouse_sources = _CLICKHOUSE_SOURCE_TYPES
        if source and source.lower() in remote_db_sources:
            # Merge port into host if provided separately
            host_val = kwargs.get("host", "")
            port_val = kwargs.get("port")
            if port_val is not None and host_val and ":" not in str(host_val):
                host_val = f"{host_val}:{port_val}"
                kwargs["host"] = host_val  # update kwargs so table function also gets it

            # Auto-detect ClickHouse Cloud / secure connections
            secure_val = kwargs.get("secure", False)
            if source.lower() in clickhouse_sources and host_val:
                from .adapters import normalize_clickhouse_connection
                host_val, secure_val = normalize_clickhouse_connection(host_val, secure_val)
                kwargs["host"] = host_val
                kwargs["secure"] = secure_val

            # Store remote params for metadata operations
            self._remote_params = {
                "host": host_val,
                "user": kwargs.get("user"),
                "password": kwargs.get("password", ""),
                "secure": secure_val,
            }

            # Determine connection mode
            has_database = database and database != ":memory:"
            has_table = table is not None

            if not has_database and not has_table:
                self._connection_mode = "connection"
            elif has_database and not has_table:
                self._connection_mode = "database"
                self._default_database = database
            else:
                self._connection_mode = "table"

    def _init_from_dataframe(
        self,
        df: pd.DataFrame,
        database: str = ":memory:",
        connection: Connection = None,
        **kwargs,
    ):
        """
        Initialize DataStore from a pandas DataFrame.

        This is called internally when DataStore(df) is used.
        """
        from .lazy_ops import LazyDataFrameSource

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

        # Basic setup
        self.source_type = "dataframe"
        self.table_name = None
        self.database = database
        self.connection_params = kwargs

        # Table function support
        self._table_function: Optional[TableFunction] = None
        self._format_settings: Dict[str, Any] = {}

        # Source DataFrame (for from_df() - enables on-demand PythonTableFunction creation)
        self._source_df = None
        self._source_df_name: Optional[str] = None

        # Query state - all cleared for DataFrame source
        self._select_fields: List[Expression] = []
        self._select_star: bool = False
        self._where_condition: Optional[Condition] = None
        self._joins: List[tuple] = []
        self._groupby_fields: List[Expression] = []
        self._having_condition: Optional[Condition] = None
        self._orderby_fields: List[tuple] = []
        self._orderby_kind: str = "quicksort"
        self._limit_value: Optional[int] = None
        self._offset_value: Optional[int] = None
        self._distinct: bool = False
        self._distinct_subset: Optional[List[str]] = None  # For LIMIT 1 BY subset_cols

        # INSERT/UPDATE/DELETE state
        self._insert_columns: List[str] = []
        self._insert_values: List[List[Any]] = []
        self._insert_select: Optional["DataStore"] = None
        self._update_fields: List[tuple] = []
        self._delete_flag: bool = False

        # Subquery support
        self._alias: Optional[str] = None
        self._is_subquery: bool = False

        # Connection and execution
        self._connection: Optional[Connection] = connection
        self._executor: Optional[Executor] = None

        # Build schema from DataFrame dtypes
        self._schema: Optional[Dict[str, str]] = {
            col: str(dtype) for col, dtype in df.dtypes.items()
        }

        # Configuration
        self.quote_char = '"'

        # Add the DataFrame as a lazy source
        self._lazy_ops: List[LazyOp] = [LazyDataFrameSource(df)]

        # Generate unique variable name
        import uuid

        self._df_var_name: str = f"__ds_df_{uuid.uuid4().hex}__"

        # Set source description for explain()
        name = kwargs.get("name")
        shape_str = f"{df.shape[0]} rows x {df.shape[1]} cols"
        self._original_source_desc: Optional[str] = (
            f"DataFrame({name or 'unnamed'}, {shape_str})"
        )

        # Operation tracking
        self._operation_history: List[Dict[str, Any]] = []

        # Logger instance
        self._logger = get_logger()

        # Cache state
        self._cached_result: Optional[pd.DataFrame] = None
        self._cache_version: int = 0
        self._cached_at_version: int = -1
        self._cache_timestamp: Optional[float] = None
        # Memoized metadata probes/counts, keyed by _cache_version (see _meta_memo)
        self._metadata_memo: Dict[Any, Any] = {}

        # Computed columns tracking for chained assign support
        self._computed_columns: Dict[str, Expression] = {}

        # Index preservation for lazy SQL execution
        # Tracks index info when DataFrame has a custom index (from set_index())
        self._index_info: Optional[Dict[str, Any]] = None

        # Remote connection mode support (not applicable for DataFrame sources, but initialized for consistency)
        self._connection_mode: str = "table"
        self._default_schema: Optional[str] = None
        self._default_database: Optional[str] = None
        self._default_table: Optional[str] = None
        self._remote_params: Dict[str, Any] = {}

    # ========== Operation Tracking for explain() ==========

    def _track_operation(
        self, op_type: str, description: str, details: Dict[str, Any] = None
    ):
        """
        Track an operation for explain() output.

        Args:
            op_type: Type of operation ('sql', 'pandas', 'execute')
            description: Human-readable description
            details: Additional details about the operation
        """
        operation = {
            "type": op_type,
            "description": description,
            "details": details or {},
            "is_on_dataframe": op_type == "pandas",
            "executed_at_call": False,
        }
        self._operation_history.append(operation)

    def _get_data_source_description(self):
        """Get a description of the data source."""
        # Return cached description if available
        if hasattr(self, "_original_source_desc") and self._original_source_desc:
            return self._original_source_desc

        # Generate and cache description
        desc = None
        if self._table_function:
            # Show table function
            sql = self._table_function.to_sql(quote_char=self.quote_char)
            if len(sql) > 100:
                sql = sql[:97] + "..."
            desc = f"Data Source: {sql}"
        elif self.table_name:
            # Show table name
            desc = f"Data Source: Table '{self.table_name}'"

        # Cache for future use (survives execution)
        if desc and (
            not hasattr(self, "_original_source_desc") or not self._original_source_desc
        ):
            self._original_source_desc = desc

        return desc

    def _analyze_execution_phases(self):
        """Analyze operation history and group operations into execution phases."""
        if not self._operation_history:
            return [], None, []

        # Find the execution point
        mat_idx = next(
            (
                i
                for i, op in enumerate(self._operation_history)
                if op["type"] == "execute"
            ),
            None,
        )

        if mat_idx is not None:
            # Explicit execution operation present
            return (
                self._operation_history[:mat_idx],
                self._operation_history[mat_idx],
                self._operation_history[mat_idx + 1 :],
            )

        # No explicit execution - split by is_on_dataframe flag
        lazy = [
            op for op in self._operation_history if not op.get("is_on_dataframe", False)
        ]
        executed = [
            op for op in self._operation_history if op.get("is_on_dataframe", False)
        ]

        # If there are only executed ops, the first one becomes the implicit execution point
        if executed and not lazy and executed[0]["type"] in ["pandas", "execute"]:
            return [], executed[0], executed[1:]

        # If both exist, the first executed operation is the implicit execution point
        if lazy and executed:
            return lazy, executed[0], executed[1:]

        return lazy, None, executed

    def _render_operations(self, operations, start_num=1, verbose=False):
        """Render a list of operations."""
        lines = []
        for i, op in enumerate(operations, start_num):
            icon = {"sql": "🔍", "pandas": "🐼", "execute": "🔄"}.get(op["type"], "📝")
            desc = (
                f"SQL on DataFrame: {op['description']}"
                if op["type"] == "sql" and op.get("is_on_dataframe")
                else f"{op['type'].upper()}: {op['description']}"
            )
            lines.append(f" [{i}] {icon} {desc}")
            if verbose and op.get("details"):
                for k, v in op["details"].items():
                    lines.append(f"     └─ {k}: {v}")
        return lines

    def explain(self, verbose: bool = False) -> None:
        """
        Generate and display the execution plan in original operation order.

        This method shows operations in the exact order they were defined,
        which is critical because order affects execution results.

        Uses plan_segments() for accurate SQL-Pandas-SQL interleaving analysis.

        Args:
            verbose: If True, show additional details like full SQL queries

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> ds = ds.select('name', 'age').filter(ds.age > 25)
            >>> ds['computed'] = ds['age'] * 2
            >>> ds = ds.filter(ds['age'] < 50)  # Order matters!
            >>> ds.explain()
        """
        from .query_planner import QueryPlanner

        # Ensure data source description is cached before analysis
        if not hasattr(self, "_original_source_desc") or not self._original_source_desc:
            self._get_data_source_description()

        lines = []
        lines.append("=" * 80)
        lines.append("Execution Plan (in execution order)")
        lines.append("=" * 80)

        counter = 0

        # ========== Data Source ==========
        data_source_desc = self._get_data_source_description()
        if data_source_desc:
            counter += 1
            lines.append(f"\n [{counter}] 📊 {data_source_desc}")

        # ========== Operations in Original Order ==========
        # Use plan_segments() for accurate SQL-Pandas-SQL interleaving analysis
        if self._lazy_ops:
            planner = QueryPlanner()
            has_sql_source = bool(
                self._table_function or self.table_name or self._source_df is not None
            )
            schema = self.schema() if has_sql_source else self._schema
            local_source = self._source_df is not None or isinstance(
                self._table_function, PythonTableFunction
            )
            exec_plan = planner.plan_segments(
                self._lazy_ops,
                has_sql_source,
                schema=schema,
                local_source=local_source,
            )

            lines.append("\nOperations:")
            lines.append("─" * 80)

            # Build segment info for display
            num_segments = len(exec_plan.segments)
            if num_segments > 0:
                # Show segment summary
                # Note: Operation numbering starts at 2 because [1] is the data source
                segment_summaries = []
                op_idx = 0
                for seg_idx, segment in enumerate(exec_plan.segments):
                    # +2 because: +1 for 1-based indexing, +1 for data source being [1]
                    start_op = op_idx + 2
                    end_op = op_idx + len(segment.ops) + 1
                    engine = "chDB" if segment.is_sql() else "Pandas"
                    source_info = (
                        "(from source)"
                        if segment.is_first_segment
                        else "(on DataFrame)"
                    )
                    if segment.ops:
                        segment_summaries.append(
                            f"    ️  Segment {seg_idx + 1} [{engine}] {source_info}: Operations {start_op}-{end_op}"
                        )
                    op_idx += len(segment.ops)

                for summary in segment_summaries:
                    lines.append(summary)
                lines.append(
                    "    ️  Note: SQL operations after Pandas ops use Python() table function"
                )
                lines.append("")

            # Build op -> segment mapping for accurate engine display
            op_to_segment = {}  # op index -> (segment_idx, is_sql)
            op_idx = 0
            for seg_idx, segment in enumerate(exec_plan.segments):
                for _ in segment.ops:
                    op_to_segment[op_idx] = (
                        seg_idx,
                        segment.is_sql(),
                        segment.is_first_segment,
                    )
                    op_idx += 1

            for i, op in enumerate(self._lazy_ops):
                counter += 1
                # Determine which engine will execute this operation based on segment
                seg_idx, is_sql, is_first = op_to_segment.get(i, (0, False, False))

                if is_sql:
                    # SQL engine will execute this
                    if isinstance(op, LazyRelationalOp):
                        lines.append(f" [{counter}] 🚀 [chDB] {op.describe()}")
                    else:
                        engine = op.execution_engine()
                        if engine == "chDB":
                            lines.append(f" [{counter}] 🚀 [chDB] {op.describe()}")
                        else:
                            # Even in SQL segment, some ops use Pandas
                            lines.append(f" [{counter}] 🐼 [Pandas] {op.describe()}")
                else:
                    # Pandas segment
                    if isinstance(op, LazyRelationalOp):
                        lines.append(f" [{counter}] 🐼 [Pandas] {op.describe_pandas()}")
                    else:
                        engine = op.execution_engine()
                        if engine == "chDB":
                            lines.append(f" [{counter}] 🚀 [chDB] {op.describe()}")
                        else:
                            lines.append(f" [{counter}] 🐼 [Pandas] {op.describe()}")

        # ========== Legacy operation history (for pandas compat operations) ==========
        history_lazy_ops, mat_op, history_executed_ops = (
            self._analyze_execution_phases()
        )

        if mat_op:
            lines.append("\nExecution Point:")
            lines.append("─" * 80)
            counter += 1
            lines.append(f" [{counter}] 🔄 {mat_op['description']}")
            lines.append("     └─> Executes SQL query and caches result as DataFrame")
            if verbose and mat_op.get("details"):
                for k, v in mat_op["details"].items():
                    lines.append(f"         • {k}: {v}")

        if history_executed_ops:
            lines.append("\nPost-Execution Operations:")
            lines.append("─" * 80)
            lines.extend(
                self._render_operations(history_executed_ops, counter + 1, verbose)
            )
            counter += len(history_executed_ops)

        # ========== Final State ==========
        lines.append("\n" + "─" * 80)
        if self._lazy_ops or self._has_sql_state():
            lines.append("Final State: 📊 Pending (lazy, not yet executed)")
            lines.append(
                "             └─> Will execute when print(), .to_df(), .execute() is called"
            )
        else:
            lines.append("Final State: 📊 No operations recorded")
            lines.append(
                "             └─> Start by loading data or defining operations"
            )

        # ========== Generated SQL Query ==========
        if self._has_sql_state():
            lines.append("\n" + "─" * 80)
            lines.append("Generated SQL Query:")
            lines.append("─" * 80)
            try:
                # Use execution_format=True to show the actual SQL that will be executed
                sql = self.to_sql(execution_format=True)
                if verbose or len(sql) < 500:
                    lines.append(f"\n{sql}\n")
                else:
                    lines.append(f"\n{sql[:500]}...")
                    lines.append(
                        "[Query truncated. Use explain(verbose=True) for full query]\n"
                    )
            except Exception as e:
                lines.append(f"\nError generating SQL: {e}\n")

        lines.append("=" * 80)

        output = "\n".join(lines)
        print(output)

    def _is_sql_query(self) -> bool:
        """Check if this DataStore represents a SQL query."""
        return (
            self._select_fields
            or self._where_condition
            or self._joins
            or self._groupby_fields
            or self._having_condition
            or self._orderby_fields
            or self._limit_value is not None
            or self._offset_value is not None
            or self._distinct
            or self._distinct_subset
            or self._table_function is not None
            or self.table_name is not None
        )

    def _has_sql_state(self) -> bool:
        """Check if DataStore has any SQL query state."""
        return bool(
            self._select_fields
            or self._where_condition
            or self._joins
            or self._groupby_fields
            or self._having_condition
            or self._orderby_fields
            or self._table_function
            or self.table_name
        )

    def _all_lazy_ops_are_sql_compatible(self, allow_dataframe_source: bool = False) -> bool:
        """Check whether every pending lazy op can be expressed in SQL.

        Shared predicate used by _can_sql_pushdown, _can_use_sql_tail,
        and _can_use_sql_no_load to avoid duplicating the same loop.

        Args:
            allow_dataframe_source: If True, LazyDataFrameSource ops are
                accepted (needed by tail/no-load checks that verify the
                source separately). If False, only relational SQL ops and
                LazyDistinct are accepted.
        """
        if not self._lazy_ops:
            return True
        from .lazy_ops import LazyRelationalOp, LazyDistinct, LazyDataFrameSource
        for op in self._lazy_ops:
            if isinstance(op, LazyDistinct):
                continue
            if isinstance(op, LazyRelationalOp):
                if op.op_type == "PANDAS_FILTER":
                    return False
                continue
            if allow_dataframe_source and isinstance(op, LazyDataFrameSource):
                continue
            return False
        return True

    def _can_sql_pushdown(self) -> bool:
        """Check if SQL pushdown is possible for aggregate operations.

        Returns False if there are non-SQL lazy ops (e.g., pandas transforms)
        in the pipeline, or if the DataStore has no SQL state. Operations like
        count(), count_rows(), nunique(), and value_counts() use this to decide
        whether to use SQL or fall back to pandas execution.
        """
        return self._all_lazy_ops_are_sql_compatible() and self._has_sql_state()

    def _is_remote_source(self) -> bool:
        """Check if the data source is a remote ClickHouse table function."""
        from .table_functions import RemoteTableFunction
        return isinstance(self._table_function, RemoteTableFunction)

    def _require_table_context(self, operation: str) -> None:
        """
        Raise a helpful error if this DataStore is in connection/database mode
        without a bound table.

        Called by properties and methods that only make sense when a table is
        selected (e.g. ``columns``, ``head()``, ``groupby()``).

        Args:
            operation: Description of the attempted operation for the error msg.

        Raises:
            DataStoreError: When no table is bound.
        """
        if (
            self._connection_mode in ("connection", "database")
            and not self._has_sql_state()
            and not self._lazy_ops
        ):
            from .exceptions import DataStoreError

            if self._connection_mode == "connection":
                hint = (
                    'Use ds.table("database", "table") to select a table, '
                    "or specify table= when creating DataStore."
                )
            else:
                db = self._default_database or "?"
                hint = (
                    f'Use ds.table("{db}", "table") to select a table, '
                    "or specify table= when creating DataStore."
                )
            raise DataStoreError(
                f"Cannot perform {operation} — no table specified.\nHint: {hint}"
            )

    def _get_accessible_columns(self) -> Optional[set]:
        """
        Get the set of columns that are accessible for column access operations.

        After select() with specific columns (not *), only those columns and
        any computed columns added afterwards should be accessible. This matches
        pandas behavior where selecting columns restricts what can be referenced.

        This method also tracks column name transformations through lazy ops
        like add_prefix, add_suffix, and rename.

        Returns:
            Set of accessible column names, or None if all columns are accessible
            (e.g., SELECT * or no select operation)
        """
        # Check if there's a SELECT operation with specific fields (not *)
        if self._select_star:
            return None  # All columns accessible

        if not self._select_fields:
            return None  # No restriction

        # If there are joins, we can't restrict columns since joins add new columns
        if hasattr(self, "_joins") and self._joins:
            return None

        # Build list of accessible columns from select fields (order matters for transforms)
        accessible = []
        for f in self._select_fields:
            if isinstance(f, str):
                accessible.append(f)
            elif hasattr(f, "alias") and f.alias:
                # Expression with alias takes priority (e.g., computed columns, as_())
                accessible.append(f.alias)
            elif hasattr(f, "name"):
                # Field or similar with name attribute
                name = f.name.strip('"') if isinstance(f.name, str) else str(f.name)
                accessible.append(name)

        # Apply column transformations and add computed columns from lazy ops
        from .lazy_ops import LazyColumnAssignment, LazyJoin

        for op in self._lazy_ops:
            if isinstance(op, LazyJoin):
                # Joins add columns from other tables - we can't restrict access
                # since we don't know what columns the join will add
                return None
            elif isinstance(op, LazyColumnAssignment):
                # Add new computed column
                accessible.append(op.column)
            elif hasattr(op, "transform_columns"):
                # Apply column name transformation (add_prefix, add_suffix, rename)
                accessible = op.transform_columns(accessible)

        # Add any columns from _computed_columns tracking
        if hasattr(self, "_computed_columns"):
            for col in self._computed_columns.keys():
                if col not in accessible:
                    accessible.append(col)

        return set(accessible) if accessible else None

    def _is_column_accessible(self, column_name: str) -> bool:
        """
        Check if a column is accessible for column operations.

        This enforces pandas-like behavior where select() restricts accessible columns.

        Args:
            column_name: Name of the column to check

        Returns:
            True if the column is accessible, False otherwise
        """
        accessible = self._get_accessible_columns()
        if accessible is None:
            return True  # No restriction
        return column_name in accessible

    def _is_cache_valid(self) -> bool:
        """
        Check if the cached result is still valid.

        Returns:
            True if cache is valid and can be used, False otherwise.
        """
        # Check if caching is enabled globally
        if not is_cache_enabled():
            return False

        # Check if we have a cached result
        if self._cached_result is None:
            return False

        # Check version match (cache invalidated if operations were added)
        if self._cached_at_version != self._cache_version:
            self._logger.debug(
                "Cache invalid: version mismatch (cached=%d, current=%d)",
                self._cached_at_version,
                self._cache_version,
            )
            return False

        # Check TTL if configured
        ttl = get_cache_ttl()
        if ttl > 0 and self._cache_timestamp is not None:
            age = time.time() - self._cache_timestamp
            if age > ttl:
                self._logger.debug(
                    "Cache invalid: TTL expired (age=%.2fs, ttl=%.2fs)", age, ttl
                )
                return False

        return True

    def _invalidate_cache(self):
        """
        Invalidate the cached result.

        Called when new operations are added to the pipeline (and by data/schema
        mutations such as insert()/create_table()). Also drops the metadata memo:
        bumping _cache_version already makes existing probe/count entries
        unreachable, and clearing keeps the dict from accumulating dead entries
        across repeated mutations.
        """
        self._cache_version += 1
        self._metadata_memo = {}
        self._frozen_memo = None
        self._logger.debug("Cache invalidated: version now %d", self._cache_version)

    def clear_cache(self):
        """
        Manually clear the cached result.

        This forces re-execution on the next access.

        Example:
            >>> ds = DataStore.from_dataframe(df)
            >>> ds = ds.filter(ds['value'] > 10)
            >>> print(ds)  # Executes and caches
            >>> ds.clear_cache()  # Clear cache
            >>> print(ds)  # Re-executes
        """
        self._cached_result = None
        self._cached_at_version = -1
        self._cache_timestamp = None
        self._logger.debug("Cache manually cleared")

    def _add_lazy_op(self, op: LazyOp):
        """
        Add a lazy operation to the pipeline and invalidate cache.

        This is the central method for adding lazy operations. It ensures
        that the cache is properly invalidated when the pipeline changes.

        Args:
            op: The lazy operation to add
        """
        from .lazy_ops import LazyColumnAssignment, LazyWhere

        if isinstance(op, LazyColumnAssignment):
            if op.null_as_nan is None:
                op.null_as_nan = self._null_as_nan_inputs(op.expr)
            if (
                op.input_dtypes is None
                and op.reads_frame
                and isinstance(op._sql_tree(), ArithmeticExpression)
            ):
                op.input_dtypes = self._column_numpy_dtypes()
        if isinstance(op, LazyWhere) and op.nan_columns is None:
            op.nan_columns = self._nan_columns(op.condition)
            op.value_kinds = self._column_value_kinds()
        self._lazy_ops.append(op)
        self._invalidate_cache()

    def _source_identity(self) -> tuple:
        """
        What this DataStore reads before its lazy ops: the DataFrame of its
        source op, or the table function or table it reads with the database
        and connection settings it reads them through. Two DataStores whose
        identities are equal read the same data.
        """
        from .lazy_ops import LazyDataFrameSource

        ops = self._lazy_ops
        if ops and isinstance(ops[0], LazyDataFrameSource):
            return ("dataframe", _token(ops[0]))
        table_function = self._table_function
        if isinstance(table_function, PythonTableFunction):
            reads = ("python", _token(table_function))
        elif table_function is not None:
            try:
                reads = ("table_function", table_function.to_sql())
            except Exception:
                reads = ("table_function", id(table_function))
        else:
            reads = ("table", self.table_name)
        settings = sorted((str(k), repr(v)) for k, v in self.connection_params.items())
        return reads + (self.source_type, self.database, tuple(settings))

    def _lineage(self) -> Tuple[tuple, tuple]:
        """
        ``(source identity, ops)``: the pipeline state this DataStore holds,
        with each op as its ``_op_effect`` so a lineage names ops without
        keeping their data alive. A frozen view keeps the state it was taken
        at. Rewriting the ops without changing the result (executing and
        checkpointing to a DataFrame source, turning a DataFrame source into
        a table function) keeps the lineage of the ops it replaced.
        """
        if self._frozen_lineage is not None:
            return self._frozen_lineage
        current = tuple(_op_effect(op) for op in self._lazy_ops)
        base = self._lineage_base
        if base is not None:
            identity, ops, kept, table_function = base
            if (
                table_function == (_token(self._table_function) if self._table_function else None)
                and tuple(t for t, _ in current[: len(kept)]) == kept
            ):
                return identity, ops + current[len(kept) :]
        return self._source_identity(), current

    def _rewrite_lineage(self, lineage: Tuple[tuple, tuple]) -> None:
        """Record that the current ops stand for ``lineage``."""
        self._lineage_base = (
            lineage[0],
            lineage[1],
            tuple(_token(op) for op in self._lazy_ops),
            _token(self._table_function) if self._table_function else None,
        )
        self._frozen_memo = None

    def _frozen(self) -> "DataStore":
        """
        This DataStore's current state as a DataStore that later in-place
        changes to this one don't affect, as a pandas Series keeps the values
        it was taken with. Column values (ColumnExpr, LazySeries) take it when
        they are created and are always evaluated on it. One view is shared
        while the state is unchanged; while this DataStore still holds the
        state, the view runs on it, sharing its cache and checkpoints.
        """
        if self._frozen_lineage is not None:
            return self
        lineage = self._lineage()
        memo = self._frozen_memo
        if memo is not None and memo._frozen_lineage == lineage:
            return memo
        frozen = copy(self)
        # While this DataStore holds the state, the view runs on it and uses
        # its cache; afterwards the view recomputes the state from its ops.
        # Holding the cached result here would keep it alive for as long as
        # the view, i.e. for every assigned value that read the state.
        frozen._cached_result = None
        frozen._cached_at_version = -1
        frozen._computed_columns = dict(self._computed_columns or {})
        frozen._frozen_lineage = lineage
        frozen._frozen_origin = weakref.ref(self)
        self._frozen_memo = frozen
        return frozen

    def _reads_frame(self, value) -> bool:
        """
        Whether ``value`` can be read on this frame's rows: it is not taken
        from a DataStore, or the state it was taken from is this frame's
        state, or an earlier state of it whose later ops keep the columns the
        value reads and, unless the value is row-wise (``_is_row_wise``), the
        rows. Otherwise the value is evaluated on its own state and aligned
        by index, as pandas assigns a Series.
        """
        source = getattr(value, "_datastore", None) if _is_lazy_value(value) else None
        if not isinstance(source, DataStore):
            return True
        later = self._ops_after(source)
        if later is None:
            return False
        reads = _columns_read(value)
        rowwise = _is_row_wise(value)
        return all(_keeps_read_columns(effect, reads, rowwise) for effect in later)

    def _mask_alignment(self, mask, where_clause: bool = False) -> Optional[str]:
        """
        How a boolean mask (a ColumnExpr or LazyCondition) taken from a
        DataStore state applies to this frame's rows, as pandas applies a
        boolean Series: with the values it was taken with, aligned by index.

        None: the frame evaluates the mask on its own rows (in SQL or
        pandas). The mask is a condition expression taken from this frame's
        state or an earlier one whose later ops keep the values of the
        columns it reads, and the frame can still read those columns; a
        later filter or sort keeps them unless the mask isn't row-wise (e.g.
        a shift or rank, see ``_is_row_wise``), an overwrite or fillna of a column
        it reads doesn't, and a projection or drop that leaves one out keeps
        its values but not the column (see ``_reads_available``).

        Otherwise the mask is evaluated on its own state and matched to the
        rows by position ("position") when the later ops keep the rows and
        their order, or by index label ("index"), which raises like pandas
        when the mask's index doesn't cover the rows.
        """
        from .column_expr import ColumnExpr
        from .lazy_result import LazyCondition

        source = getattr(mask, "_datastore", None)
        if not isinstance(source, DataStore):
            return None
        later = self._ops_after(source)
        expression = isinstance(mask, LazyCondition) or (
            isinstance(mask, ColumnExpr)
            and mask._exec_mode == "expr"
            and mask._expr is not None
        )
        if expression:
            reads = _columns_read(mask)
            rowwise = _is_row_wise(mask)
            if (
                later is not None
                and all(
                    _keeps_read_columns(effect, reads, rowwise=rowwise, values_only=True)
                    for effect in later
                )
                and self._reads_available(reads, later, mask, where_clause)
            ):
                return None
            # A column its own state doesn't have is a name for the frame's
            # column (nat.add_prefix('col_').filter(nat.col_age > 25)).
            if reads is None and rowwise:
                return None
            try:
                own_columns = set(source._get_current_columns())
            except Exception:
                own_columns = None
            if own_columns and reads is not None and not _reads_within(reads, own_columns):
                return None
        if later is not None and all(_keeps_rows(effect) for effect in later):
            return "position"
        return "index"

    def _reads_available(
        self, reads: Optional[set], later: list, mask, where_clause: bool
    ) -> bool:
        """
        Whether the frame can read the columns in ``reads`` where it applies
        ``mask``, given the ``later`` effects since the mask's state. Only a
        later projection or drop can leave them out; then the step that runs
        the filter (``where_clause``) or the where/mask added now must still
        have them in its input (see ``_columns_entering``). A filter in a
        projection's SQL layer reads the projection's input
        (``ds.select('a').filter(ds.c > 10)``); one after a step that runs
        apart, such as an unbounded sort run in pandas, reads its output.
        """
        from .lazy_ops import LazyWhere
        from .lazy_result import LazyCondition

        removes = [
            effect
            for effect in later
            if effect[0] == "columns" or (effect[0] == "select" and not effect[2])
        ]
        if not removes:
            return True
        if reads is None:
            return False
        condition = mask.condition if isinstance(mask, LazyCondition) else mask._expr
        probe = (
            LazyRelationalOp("WHERE", "probe", condition=condition)
            if where_clause
            else LazyWhere(condition, 0)
        )
        first, columns, known = self._columns_entering(list(self._lazy_ops) + [probe], probe)
        if first:
            return True
        return known and _reads_within(reads, columns)

    def _ops_after(self, state: "DataStore") -> Optional[list]:
        """
        The effects (see ``_op_effect``) of the ops this pipeline applies
        after ``state``, this pipeline's state or an earlier one; None if
        ``state`` is neither.
        """
        identity, frame_ops = self._lineage()
        state_identity, ops = state._lineage()
        if state_identity != identity or frame_ops[: len(ops)] != ops:
            return None
        return [effect for _, effect in frame_ops[len(ops) :]]

    def _null_as_nan_inputs(self, expr) -> bool:
        """
        Whether every column ``expr`` reads, at the current end of the
        pipeline, is never NULL or NULL only where pandas has NaN/NaT.

        Decided without executing, see ``_column_null_kinds``. Unknown columns
        make the result False.
        """
        from .column_expr import ColumnExpr
        from .conditions import Condition

        if isinstance(expr, ColumnExpr):
            expr = expr._expr
        if not isinstance(expr, Expression) or not expr.find(Condition):
            return True
        return _reads_null_as_nan(expr, self._column_null_kinds())

    def _nan_columns(self, mask) -> frozenset:
        """
        The columns, at the current end of the pipeline, that are never NULL
        or NULL only where pandas has NaN/NaT, when the boolean ``mask`` (an
        expression, ColumnExpr or LazyCondition) compares values; empty
        otherwise. A where()/mask() condition computed in SQL compares these
        null-safely (NaN compares False, != True, as in pandas); a NULL from
        any other column stands for pandas NA, which where() and mask() both
        replace.
        """
        from .column_expr import ColumnExpr
        from .conditions import BinaryCondition
        from .lazy_result import LazyCondition

        if isinstance(mask, LazyCondition):
            mask = mask.condition
        elif isinstance(mask, ColumnExpr):
            mask = mask._expr
        if not isinstance(mask, Expression) or not mask.find(BinaryCondition):
            return frozenset()
        return frozenset(self._column_null_kinds())

    def _column_null_kinds(self) -> Dict[str, bool]:
        """
        Map columns at the end of the pipeline to True when they are never
        NULL or NULL only for NaN/NaT; columns missing from the map are
        unknown or carry pandas NA.

        Each column is followed from the source dtypes (the DataFrame's pandas
        dtypes, or the DESCRIBE types of a SQL source) through the ops: row
        operations keep it, a SELECT projects or computes it, and a column
        assignment derives it from the columns its expression reads or from
        the dtype of its value. Any other op makes every column unknown.
        """
        kinds = self._column_traits(
            _dtype_null_is_nan,
            _clickhouse_type_null_is_nan,
            _assigned_null_as_nan,
            _projected_null_kinds,
        )
        return {name: kind for name, kind in kinds.items() if kind}

    def _column_value_kinds(self) -> Dict[str, Optional[str]]:
        """
        Map every column at the end of the pipeline to the kind of values it
        holds (see ``_dtype_value_kind``), None when it isn't known; empty
        when the columns can't be followed. Followed like
        ``_column_null_kinds``; an assigned column is unknown.
        """
        return self._column_traits(
            _dtype_value_kind,
            _clickhouse_type_value_kind,
            lambda op, kinds: None,
            _projected_value_kinds,
        )

    def _column_numpy_dtypes(self) -> Dict[str, np.dtype]:
        """
        Map numeric columns at the end of the pipeline to the NumPy dtype
        pandas arithmetic on them computes in (see ``numeric_numpy_dtype``);
        other and unknown columns are left out.

        Columns are followed from the source like in ``_column_null_kinds``;
        a computed column gets the dtype pandas gives its expression (see
        ``numpy_result_dtype``). A JOIN makes every column unknown.
        """
        from .lazy_ops import numeric_numpy_dtype

        if self._joins:
            return {}
        dtypes = self._column_traits(
            numeric_numpy_dtype,
            _clickhouse_type_numpy_dtype,
            _assigned_numpy_dtype,
            _projected_numpy_dtypes,
        )
        return {name: dtype for name, dtype in dtypes.items() if dtype is not None}

    def _column_traits(self, of_dtype, of_clickhouse_type, of_assignment, of_projection) -> dict:
        """
        A property of each column at the end of the pipeline, followed from
        the source's dtypes (``of_dtype``) or DESCRIBE types
        (``of_clickhouse_type``) through row operations (kept), SELECTs
        (``of_projection``) and column assignments (``of_assignment``); empty
        when another op makes the columns unknown (see
        ``_pipeline_source_types``).
        """
        from .lazy_ops import LazyColumnAssignment

        source = self._pipeline_source_types()
        if source is None:
            return {}
        ops, dtypes, schema = source
        if dtypes is not None:
            traits = {name: of_dtype(dtype) for name, dtype in dtypes.items()}
        else:
            traits = {name: of_clickhouse_type(ch_type) for name, ch_type in schema.items()}
        for op in ops:
            if isinstance(op, LazyColumnAssignment):
                traits[op.column] = of_assignment(op, traits)
            elif op.op_type == "SELECT" and op.fields:
                traits = of_projection(op.fields, traits)
        return traits

    def _pipeline_source_types(self):
        """
        ``(ops, dtypes, schema)`` to follow columns from the source through the
        lazy ops without executing: the ops after the source, and either the
        source DataFrame's pandas dtypes by column name (``schema`` None) or
        the DESCRIBE types of a SQL source (``dtypes`` None).

        None when an op other than a row operation, SELECT or column
        assignment changes the columns, the source DataFrame has duplicate
        column names, or the schema is unavailable.
        """
        from .lazy_ops import LazyColumnAssignment, LazyDataFrameSource

        ops = list(self._lazy_ops)
        source_df = None
        if ops and isinstance(ops[0], LazyDataFrameSource):
            source_df = ops[0]._df
            ops = ops[1:]
        elif self._source_df is not None:
            source_df = self._source_df
        elif isinstance(self._table_function, PythonTableFunction):
            source_df = self._table_function._df

        if not all(isinstance(op, (LazyRelationalOp, LazyColumnAssignment)) for op in ops):
            return None

        if source_df is not None:
            if not source_df.columns.is_unique:
                return None
            return ops, {str(name): dtype for name, dtype in source_df.dtypes.items()}, None
        try:
            schema = self.schema() or {}
        except Exception:
            return None
        return ops, None, schema

    def _get_source_df_if_pristine(self) -> "Optional[pd.DataFrame]":
        """
        For pristine DataStores (no transformations applied), return the
        underlying source DataFrame directly. Returns None otherwise.

        "Pristine" means:
        - Cache is valid (already executed, result available), OR
        - Exactly one LazyDataFrameSource op with no further ops

        This enables zero-cost metadata access (dtypes, columns, shape)
        for freshly created or already-executed DataStores.
        """
        if self._is_cache_valid():
            return self._cached_result
        from .lazy_ops import LazyDataFrameSource
        if (len(self._lazy_ops) == 1
                and isinstance(self._lazy_ops[0], LazyDataFrameSource)):
            return self._lazy_ops[0]._df
        return None

    def _is_pristine_sql_source(self) -> bool:
        """Check if this is a raw SQL/file source with no operations."""
        return (not self._lazy_ops
                and not self._joins
                and (self._table_function is not None or self.table_name is not None))

    def _probe_dtypes_from_sql_source(self) -> "pd.Series":
        """
        Get pandas dtypes for a pristine SQL source via a LIMIT 0 query.

        Executes SELECT * ... LIMIT 0 which returns an empty DataFrame with
        correct column types, without transferring any actual data.
        """
        if self._executor is None:
            self.connect()

        if self._table_function:
            source = self._table_function.to_sql()
        elif self.table_name:
            source = format_identifier(self.table_name, self.quote_char)
        else:
            return self._get_df().dtypes

        sql = f"SELECT * FROM {source} LIMIT 0"
        if self._format_settings:
            parts = []
            for k, v in self._format_settings.items():
                if isinstance(v, str):
                    escaped = v.replace("\\", "\\\\").replace("'", "''")
                    parts.append(f"{k}='{escaped}'")
                else:
                    parts.append(f"{k}={v}")
            sql += " SETTINGS " + ", ".join(parts)

        result = self._executor.execute(sql)
        return result.to_df().dtypes

    def _execute(self):
        """
        Execute all lazy operations into a DataFrame.

        Execute all pending operations and return a DataFrame.

        This is the core of lazy execution. When caching is enabled (default),
        results are cached and reused for repeated accesses (e.g., multiple repr calls).
        Cache is automatically invalidated when new operations are added.

        Execution strategy (segmented execution):
        1. Check if valid cache exists (return cached result if so)
        2. Use QueryPlanner.plan_segments() to create a segmented execution plan
        3. Execute each segment:
           - SQL segments: via chDB (from source or Python() table function)
           - Pandas segments: execute operations on DataFrame in order
        4. Cache the result if caching is enabled

        Returns:
            pandas DataFrame with all operations applied
        """
        from .query_planner import QueryPlanner

        # Create profiler for this execution
        profiler = get_profiler()

        with profiler.step("Total Execution"):
            # Check cache first
            with profiler.step("Cache Check"):
                if self._is_cache_valid():
                    self._logger.debug(
                        "Using cached result (version=%d)", self._cached_at_version
                    )
                    if is_profiling_enabled():
                        profiler.log_report()
                    return self._cached_result
                origin = self._frozen_origin() if self._frozen_origin else None
                if origin is not None and origin._lineage() == self._frozen_lineage:
                    # The DataStore this view was taken from still holds its
                    # state: run (and cache, checkpoint) it there. The view
                    # keeps no copy of that result, which the DataStore drops
                    # once it moves on.
                    return origin._execute()

            self._logger.debug("=" * 70)
            self._logger.debug("Starting execution (version=%d)", self._cache_version)
            self._logger.debug("=" * 70)

            # Log all lazy operations
            if self._lazy_ops:
                self._logger.debug(
                    "Lazy operations chain (%d operations):", len(self._lazy_ops)
                )
                for i, op in enumerate(self._lazy_ops):
                    self._logger.debug("  [%d] %s", i + 1, op.describe())
            else:
                self._logger.debug("No lazy operations recorded")

            # Segmented planning phase
            with profiler.step("Query Planning", ops_count=len(self._lazy_ops)):
                planner = QueryPlanner()
                has_sql_source = bool(
                    self._table_function
                    or self.table_name
                    or self._source_df is not None
                )
                schema = self.schema() if has_sql_source else self._schema
                local_source = self._source_df is not None or isinstance(
                    self._table_function, PythonTableFunction
                )
                exec_plan = planner.plan_segments(
                    self._lazy_ops,
                    has_sql_source,
                    schema=schema,
                    local_source=local_source,
                )

                self._logger.debug(exec_plan.describe())

            # Execute segments. None until a segment has read the source: an
            # empty DataFrame is a result (a step that kept no rows), which
            # the next segments run on.
            df = None
            has_executed_pandas = False

            for seg_idx, segment in enumerate(exec_plan.segments):
                seg_num = seg_idx + 1
                self._logger.debug("-" * 70)
                self._logger.debug(
                    "Segment %d/%d: %s",
                    seg_num,
                    len(exec_plan.segments),
                    segment.describe(),
                )
                self._logger.debug("-" * 70)

                if segment.is_sql():
                    with profiler.step(f"SQL Segment {seg_num}", ops=len(segment.ops)):
                        df = self._execute_sql_segment(segment, df, schema, profiler)
                else:
                    with profiler.step(
                        f"Pandas Segment {seg_num}", ops=len(segment.ops)
                    ):
                        df = self._execute_pandas_segment(segment, df, profiler)
                        has_executed_pandas = True

            if df is None:
                df = pd.DataFrame()

            self._logger.debug("=" * 70)
            self._logger.debug(
                "Execution complete. Final DataFrame shape: %s", df.shape
            )
            self._logger.debug("=" * 70)

            # Cache the result if caching is enabled
            with profiler.step("Cache Write"):
                if is_cache_enabled():
                    self._cached_result = df
                    self._cache_timestamp = time.time()
                    # The plan just materialized (and _cache_version resets to 0
                    # below); drop probe/count memos so no pre-execution entry can
                    # be re-read. Post-execution metadata comes from _cached_result.
                    self._metadata_memo = {}

                    # Checkpoint if we executed any Pandas operations or multiple SQL segments
                    # This enables incremental execution for future operations
                    needs_checkpoint = (
                        has_executed_pandas or exec_plan.sql_segment_count() > 1
                    )
                    lineage = self._lineage()

                    if self._frozen_lineage is not None:
                        # A frozen view keeps its ops; its result is cached.
                        pass
                    elif needs_checkpoint:
                        from .lazy_ops import LazyDataFrameSource

                        # Replace lazy_ops with a single DataFrame source
                        self._lazy_ops = [LazyDataFrameSource(df)]

                        # Clear SQL state since we're now working from a DataFrame
                        self._table_function = None
                        self.table_name = None
                        self._select_fields = []
                        self._where_condition = None
                        self._joins = []
                        self._groupby_fields = []
                        self._having_condition = None
                        self._orderby_fields = []
                        self._limit_value = None
                        self._offset_value = None
                        self._distinct = False
                        self._distinct_subset = None

                        # Update _source_df to the execution result so the old
                        # source DataFrame can be garbage collected. This points
                        # to the same object as _cached_result (no extra memory).
                        self._source_df = df
                        self._rewrite_lineage(lineage)

                        self._logger.debug(
                            "Pipeline checkpointed: lazy_ops replaced with DataFrame source"
                        )
                    else:
                        # Pure SQL execution with a DataFrame source (via
                        # PythonTableFunction): checkpoint to release the old
                        # source DataFrame. After execution, the computed
                        # columns are materialized in df, so the old
                        # expressions and PythonTableFunction are no longer
                        # needed.
                        if self._source_df is not None:
                            from .lazy_ops import LazyDataFrameSource

                            self._source_df = df
                            self._table_function = None
                            self._lazy_ops = [LazyDataFrameSource(df)]
                            self._select_fields = []
                            self._computed_columns = {}
                            self._rewrite_lineage(lineage)

                        self._logger.debug("Pure SQL execution: SQL state preserved")

                    self._cache_version = 0
                    self._cached_at_version = 0

        if is_profiling_enabled():
            profiler.log_report()

        # Restore index if we tracked index info during _ensure_sql_source
        # Skip if DataFrame already has the correct index (e.g., from set_index(drop=False))
        # In performance mode, skip index preservation entirely
        from .config import is_performance_mode as _is_perf_mode
        from .lazy_ops import LazyGroupByAgg

        # An aggregation replaces the source rows and their labels
        aggregated = any(
            isinstance(op, LazyGroupByAgg)
            for segment in exec_plan.segments
            for op in segment.ops
        )
        if (
            not _is_perf_mode()
            and self._index_info is not None
            and not df.empty
            and not aggregated
        ):
            if self._index_info.get("is_multiindex"):
                # Restore MultiIndex
                index_names = self._index_info["names"]
                # Check if DataFrame already has this MultiIndex
                current_index_names = (
                    list(df.index.names) if isinstance(df.index, pd.MultiIndex) else []
                )
                if current_index_names != index_names:
                    # Check if all index columns exist in the result
                    existing_index_cols = [n for n in index_names if n in df.columns]
                    if existing_index_cols:
                        df = df.set_index(existing_index_cols)
            elif self._index_info.get("is_noncontiguous"):
                # Non-contiguous index was reset for SQL execution
                # The result already has correct row order via _row_id handling in query_df
                # Just ensure the DataFrame has a clean RangeIndex (which it should have)
                if not df.index.equals(pd.RangeIndex(len(df))):
                    df = df.reset_index(drop=True)
            else:
                # Restore single index
                index_name = self._index_info.get("name")
                # Check if DataFrame already has this index
                if index_name is not None and df.index.name != index_name:
                    if index_name in df.columns:
                        df = df.set_index(index_name)

        return df

    def _source_labels_repeat(self) -> bool:
        """Whether this DataStore reads a DataFrame whose column labels
        repeat, which chDB can't read."""
        from .lazy_ops import LazyDataFrameSource

        source_df = self._source_df
        if self._lazy_ops and isinstance(self._lazy_ops[0], LazyDataFrameSource):
            source_df = self._lazy_ops[0]._df
        elif source_df is None and isinstance(self._table_function, PythonTableFunction):
            source_df = self._table_function._df
        return source_df is not None and not source_df.columns.is_unique

    def _execute_sql_segment(
        self,
        segment: "ExecutionSegment",
        df: pd.DataFrame,
        schema: Dict[str, str],
        profiler,
    ) -> pd.DataFrame:
        """
        Execute a SQL segment.

        For the first segment (from original data source), uses direct SQL execution.
        For subsequent segments, uses Python() table function to query the DataFrame.

        Args:
            segment: The SQL segment to execute
            df: Current DataFrame (used for subsequent segments)
            schema: Column schema
            profiler: Profiler for timing

        Returns:
            Result DataFrame
        """
        from .query_planner import ExecutionSegment

        # Ensure SQL source is available (creates PythonTableFunction on-demand for from_df())
        if segment.is_first_segment:
            self._ensure_sql_source()

        if segment.is_first_segment and (self._table_function or self.table_name):
            # First segment: execute from original data source
            groupby_agg = _pandas_groupby_agg(segment)
            if (
                isinstance(self._table_function, FileTableFunction)
                and not self._joins
                and groupby_agg is not None
            ):
                categorical_input = self._table_function.read_categorical_parquet(groupby_agg.groupby_cols)
                if categorical_input is not None:
                    self._logger.debug("  Categorical Parquet group key: executing segment with pandas")
                    return self._execute_pandas_segment(segment, categorical_input, profiler)

            if self._executor is None:
                with profiler.step("Connection"):
                    self._logger.debug("Connecting to data source...")
                    self.connect()

            # Build SQL from segment's plan
            plan = segment.plan
            if plan is None:
                # Fallback: create a plan from segment ops
                from .query_planner import QueryPlan

                plan = QueryPlan(has_sql_source=True)
                plan.sql_ops = segment.ops.copy()

            sql_engine = SQLExecutionEngine(self, row_labels=True)
            build_result = sql_engine.build_sql_from_plan(
                plan, schema, for_execution=True
            )
            sql = build_result.sql

            # Append format settings if present (e.g., input_format_parquet_preserve_order)
            if self._format_settings and not build_result.has_settings:
                settings_parts = []
                for key, value in self._format_settings.items():
                    if isinstance(value, str):
                        escaped = value.replace("\\", "\\\\").replace("'", "''")
                        settings_parts.append(f"{key}='{escaped}'")
                    else:
                        settings_parts.append(f"{key}={value}")
                sql = f"{sql} SETTINGS {', '.join(settings_parts)}"

            # Use a generous truncation limit so debug logs preserve the
            # full SQL of typical multi-clause queries (was 200 chars, which
            # truncated mid-clause for remote ``GROUP BY`` queries with
            # ``dropna`` IS NOT NULL filters - breaking log-based
            # assertions in ``tests/test_remote_lazy_chain_pushdown.py``).
            self._logger.debug(
                "  Executing SQL: %s",
                sql[:2000] + "..." if len(sql) > 2000 else sql,
            )

            # For PythonTableFunction, use query_df to ensure row order preservation
            # (chDB's parallel execution can cause non-deterministic row ordering)
            # EXCEPTION: If SQL already contains row order handling (e.g., __orig_row_num__
            # from nested subqueries), skip query_df's additional _row_id processing
            from .table_functions import PythonTableFunction

            sql_has_row_order_handling = (
                "__orig_row_num__" in sql or "ORDER BY _row_id" in sql
            )

            if (
                isinstance(self._table_function, PythonTableFunction)
                and not sql_has_row_order_handling
            ):
                with profiler.step("SQL Execution (query_df)"):
                    # Use executor.query_dataframe which calls connection.query_df
                    # with preserve_order for deterministic row ordering
                    # In performance mode, skip row-order preservation for throughput
                    from .executor import get_executor
                    from .config import is_performance_mode

                    executor = get_executor()
                    df = executor.query_dataframe(
                        sql,
                        self._table_function._df,
                        "__df__",
                        preserve_order=not is_performance_mode(),
                    )
                    df = self._postprocess_sql_result(df, plan)
            else:
                # For non-Python table functions (file, URL, etc.), or SQL that already
                # has row order handling, use direct execution
                with profiler.step("SQL Execution"):
                    result = self._executor.execute(sql)

                with profiler.step("Result to DataFrame"):
                    df = _label_source_rows(result.to_df(), build_result)
                    df = self._postprocess_sql_result(df, plan)

            self._logger.debug("  SQL returned DataFrame with shape: %s", df.shape)

        else:
            # Subsequent segment: execute on DataFrame via Python() table function
            # Nothing read yet (the first segment ran in pandas): load the source
            if df is None and (self._table_function or self.table_name):
                if self._executor is None:
                    self.connect()
                # Load raw data without any filters
                if self._table_function:
                    table_sql = self._source_read_sql()
                else:
                    table_sql = f"{self.quote_char}{self.table_name}{self.quote_char}"
                load_sql = f"SELECT * FROM {table_sql}"
                # Append format settings if present
                if self._format_settings:
                    settings_parts = []
                    for key, value in self._format_settings.items():
                        if isinstance(value, str):
                            escaped = value.replace("\\", "\\\\").replace("'", "''")
                            settings_parts.append(f"{key}='{escaped}'")
                        else:
                            settings_parts.append(f"{key}={value}")
                    load_sql = f"{load_sql} SETTINGS {', '.join(settings_parts)}"
                result = self._executor.execute(load_sql)
                df = result.to_df()
                self._logger.debug("  Loaded raw data from source: %s rows", len(df))
            elif df is None:
                df = pd.DataFrame()

            if self._use_pandas_for_categorical_groupby(segment, df):
                self._logger.debug("  Categorical group key: executing segment with pandas")
                return self._execute_pandas_segment(segment, df, profiler)

            plan = segment.plan
            if plan is None:
                from .query_planner import QueryPlan

                plan = QueryPlan(has_sql_source=True)
                plan.sql_ops = segment.ops.copy()

            sql_engine = SQLExecutionEngine(self)
            df = sql_engine.execute_sql_on_dataframe(df, plan, schema)

            self._logger.debug("  SQL on DataFrame returned shape: %s", df.shape)

        return df

    def _execute_pandas_segment(
        self,
        segment: "ExecutionSegment",
        df: pd.DataFrame,
        profiler,
    ) -> pd.DataFrame:
        """
        Execute a Pandas segment.

        Args:
            segment: The Pandas segment to execute
            df: Current DataFrame
            profiler: Profiler for timing

        Returns:
            Result DataFrame
        """
        # Nothing read yet and a SQL source: load its raw data
        if df is None and (self._table_function or self.table_name):
            if self._executor is None:
                self.connect()
            if self._joins:
                # The JOIN as a SQL step with no lazy ops reads it, with its
                # rows in pandas merge order
                from .query_planner import QueryPlan

                build_result = SQLExecutionEngine(self).build_sql_from_plan(
                    QueryPlan(has_sql_source=True), self.schema()
                )
                load_sql = build_result.sql
                if not build_result.has_settings:
                    load_sql = self._append_format_settings(load_sql)
            else:
                if self._table_function:
                    from_clause = self._source_read_sql()
                else:
                    from_clause = f"{self.quote_char}{self.table_name}{self.quote_char}"
                load_sql = f"SELECT * FROM {from_clause}"
                # Append format settings if present
                if self._format_settings:
                    settings_parts = []
                    for key, value in self._format_settings.items():
                        if isinstance(value, str):
                            escaped = value.replace("\\", "\\\\").replace("'", "''")
                            settings_parts.append(f"{key}='{escaped}'")
                        else:
                            settings_parts.append(f"{key}={value}")
                    load_sql = f"{load_sql} SETTINGS {', '.join(settings_parts)}"
            self._logger.debug("  Load SQL for Pandas: %s", load_sql)
            result = self._executor.execute(load_sql)
            df = self._match_outer_join_dtypes(result.to_df())
            self._logger.debug(
                "  Loaded raw data from source for Pandas: %s rows", len(df)
            )
        elif df is None:
            df = pd.DataFrame()

        for i, op in enumerate(segment.ops, 1):
            self._logger.debug(
                "  [%d/%d] Executing: %s", i, len(segment.ops), op.describe()
            )
            op_name = op.__class__.__name__
            with profiler.step(op_name):
                df = op.execute(df, self)

        return df

    def _source_read_sql(self) -> str:
        """
        SQL reading this DataStore's table function for a raw load: a file
        in file order (``TableFunction.ordered_source``), as pandas reads it.
        """
        from .config import is_performance_mode

        if getattr(self._table_function, "reads_files", False) and not is_performance_mode():
            return self._table_function.ordered_source()
        return self._table_function.to_sql()

    def _postprocess_sql_result(
        self, df: pd.DataFrame, plan: "QueryPlan"
    ) -> pd.DataFrame:
        """
        Post-process SQL result: groupby index, MultiIndex columns, etc.

        Args:
            df: Result DataFrame from SQL execution
            plan: QueryPlan with metadata

        Returns:
            Post-processed DataFrame
        """
        # For GroupBy SQL pushdown: set group keys as index
        from .config import is_performance_mode

        df = self._match_outer_join_dtypes(df)

        if plan.groupby_agg and not is_performance_mode():
            if isinstance(self._table_function, PythonTableFunction):
                df = plan.groupby_agg.restore_input_dtypes(
                    df,
                    self._table_function._df,
                    plan.columns_recomputed_around_aggregation(),
                )
            # In performance mode, skip set_index -- group keys stay as columns
            if plan.groupby_agg.groupby_cols:
                df = plan.groupby_agg.set_group_index(df)

            # Convert flat column names to MultiIndex for pandas compatibility
            # Skip for single_column_agg which should return flat column names
            # In performance mode, skip MultiIndex conversion -- keep flat column names
            if plan.groupby_agg.agg_dict and not is_performance_mode():
                is_single_col_agg = getattr(
                    plan.groupby_agg, "single_column_agg", False
                )
                if not is_single_col_agg:
                    col_rename_map = {}
                    for col, funcs in plan.groupby_agg.agg_dict.items():
                        if isinstance(funcs, str):
                            funcs = [funcs]
                        for func in funcs:
                            flat_name = f"{col}_{func}"
                            if flat_name in df.columns:
                                col_rename_map[flat_name] = (col, func)

                    if col_rename_map:
                        new_columns = []
                        for c in df.columns:
                            if c in col_rename_map:
                                new_columns.append(col_rename_map[c])
                            else:
                                new_columns.append((c, ""))
                        df.columns = pd.MultiIndex.from_tuples(new_columns)
                        self._logger.debug("  Converted flat columns to MultiIndex")

        return df

    def _match_outer_join_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Give the columns an outer JOIN filled with NULL the dtypes pandas merge
        gives them.

        chDB returns such integer and bool columns as nullable Int64 / boolean
        with <NA>; pandas merge turns them into float64 / object with NaN. A
        column that holds nulls in its own source already reads as Int64 /
        boolean there, and pandas merge keeps that dtype, so it is left as is.
        """
        from .config import is_performance_mode

        if not self._joins or is_performance_mode() or not df.columns.is_unique:
            return df
        candidates = [
            c
            for c in df.columns
            if (
                pd.api.types.is_integer_dtype(df[c].dtype)
                or pd.api.types.is_bool_dtype(df[c].dtype)
            )
            and df[c].isna().any()
        ]
        if not candidates:
            return df

        try:
            filled = self._outer_join_filled_columns()
            by_source = {}
            for col in candidates:
                if col in filled:
                    ds = filled[col]
                    by_source.setdefault(id(ds), (ds, []))[1].append(col)
            for ds, cols in by_source.values():
                own_nulls = self._columns_with_nulls(ds, cols)
                for col in cols:
                    if col in own_nulls:
                        continue
                    if pd.api.types.is_bool_dtype(df[col].dtype):
                        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
                    else:
                        df[col] = df[col].astype("float64")
        except Exception as e:
            self._logger.debug("  Outer join dtype matching skipped: %s", e)
        return df

    def _outer_join_filled_columns(self) -> Dict[str, "DataStore"]:
        """Map each column an outer JOIN can fill with NULL to its DataStore."""
        from .enums import JoinType

        owner = {col: self for col in self.schema()}
        filled = {}
        for other_ds, join_type, _ in self._joins:
            other_cols = list(other_ds.schema())
            if join_type in (JoinType.right, JoinType.right_outer, JoinType.full_outer):
                for col, ds in owner.items():
                    if col not in other_cols:
                        filled[col] = ds
            if join_type in (JoinType.left, JoinType.left_outer, JoinType.full_outer):
                for col in other_cols:
                    if col not in owner:
                        filled[col] = other_ds
            for col in other_cols:
                owner.setdefault(col, other_ds)
        return filled

    def _columns_with_nulls(self, ds: "DataStore", cols: List[str]) -> set:
        """Which of ``cols`` hold a NULL in the source ``ds`` is joined from."""
        if ds._is_subquery:
            source = ds.to_sql(quote_char=self.quote_char, as_subquery=True)
        elif ds._table_function:
            source = ds._table_function.to_sql()
        else:
            source = format_identifier(ds.table_name, self.quote_char)
        checks = ", ".join(
            f"max(isNull({format_identifier(col, self.quote_char)}))" for col in cols
        )
        sql = self._append_format_settings(f"SELECT {checks} FROM {source}")
        row = self._executor.execute(sql).rows[0]
        return {col for col, has_null in zip(cols, row) if has_null}

    @staticmethod
    def _use_pandas_for_categorical_groupby(segment, df: pd.DataFrame) -> bool:
        """Use pandas when grouping must retain category order and dtype."""
        groupby_agg = _pandas_groupby_agg(segment)
        return groupby_agg is not None and any(
            isinstance(df.dtypes.get(col), pd.CategoricalDtype)
            for col in groupby_agg.groupby_cols
        )

    def _build_execution_sql(self) -> Optional[str]:
        """Render SQL for a table or table-function source."""
        if not (self._table_function or self.table_name):
            return None
        result = self._plan_build_result()
        if result is None:
            return self._generate_select_sql(self.quote_char)
        return result.sql

    def _plan_build_result(self, quote_char: Optional[str] = None) -> Optional["SQLBuildResult"]:
        """
        SQL of the lazy-op plan's first step against the source, built as
        ``_execute()`` builds it (identifiers quoted with ``quote_char``,
        default this DataStore's). A DataFrame source is read as ``__df__``:
        the SQL step run on the frame, or ``SELECT * FROM __df__`` when
        pandas runs first. None without a SQL or DataFrame source, for a SQL
        source with neither lazy ops nor JOINs, or when a SQL source's first
        step runs in pandas.
        """
        from .lazy_ops import LazyDataFrameSource

        ops = self._lazy_ops
        has_sql_source = bool(self._table_function or self.table_name)
        frame_source = (
            not has_sql_source and bool(ops) and isinstance(ops[0], LazyDataFrameSource)
        )
        if not (frame_source or (has_sql_source and (ops or self._joins))):
            return None

        exec_plan, schema = self._plan_segments()
        segments = exec_plan.segments
        engine = SQLExecutionEngine(self, quote_char=quote_char)
        if frame_source:
            frame = ops[0]._df
            # Loading the frame is a source step, not a pandas transformation.
            if len(segments) > 1 and segments[0].ops == [ops[0]] and segments[1].is_sql():
                plan = segments[1].plan
                if plan is not None and not self._use_pandas_for_categorical_groupby(
                    segments[1], frame
                ):
                    return SQLBuildResult(engine.build_dataframe_sql(frame, plan, schema))
            return SQLBuildResult("SELECT * FROM __df__")

        # A SQL source's first segment:
        # - SQL: return that segment's SQL.
        # - Pandas (cost-aware planner, e.g. ORDER BY without LIMIT): the
        #   executor first materializes data via a plain
        #   ``SELECT * FROM source``, so return None and let the caller
        #   render that. Returning a later SQL-on-DataFrame segment would be
        #   misleading - its FROM is ``Python(__df__)``, not the original
        #   source.
        # - No segments: same fallback.
        if not segments or not segments[0].is_sql() or segments[0].plan is None:
            return None
        return engine.build_sql_from_plan(segments[0].plan, schema)

    def _plan_segments(self, ops: Optional[list] = None):
        """
        ``(execution plan, schema)``: the lazy ops (or ``ops``) split into
        SQL and pandas steps as ``_execute()`` splits them.

        When the source's schema can't be discovered (the source is
        unreachable), the plan is made with an unknown schema, as the planner
        supports: explicit projections still name their columns, and a ``*``
        is left unexpanded. SQL can then still be rendered; running it
        reports the source's error.
        """
        from .query_planner import QueryPlanner

        has_table = bool(self._table_function or self.table_name)
        try:
            schema = (self.schema() if has_table else self._schema) or {}
        except (ConnectionError, ExecutionError) as e:
            self._logger.debug("Planning with an unknown schema: %s", e)
            schema = {}
        local_source = self._source_df is not None or isinstance(
            self._table_function, PythonTableFunction
        )
        exec_plan = QueryPlanner().plan_segments(
            self._lazy_ops if ops is None else ops,
            has_sql_source=has_table or self._source_df is not None,
            schema=schema,
            local_source=local_source,
        )
        return exec_plan, schema

    def _columns_entering(self, ops: list, target) -> Tuple[bool, List[str], bool]:
        """
        ``(first, columns, known)`` for the op ``target`` of ``ops`` as
        ``_execute()`` runs them: ``columns`` the columns entering the step
        that runs it (the SQL layer it is in, or the op itself in a pandas
        step), which an earlier projection or drop may have left out;
        ``first`` when that step reads the source directly; ``known`` when
        the columns are known (the source's schema, or an explicit
        projection before the step).
        """
        from .expressions import is_star_item

        exec_plan = self._plan_segments(ops)[0]
        before = []
        found = False
        for segment in exec_plan.segments:
            units = (
                segment.plan.layers
                if segment.is_sql() and segment.plan is not None and segment.plan.layers
                else [[op] for op in segment.ops]
            )
            for unit in units:
                if any(op is target for op in unit):
                    found = True
                    break
                before.extend(unit)
            if found:
                break
        if not before:
            return True, [], False
        try:
            columns = (
                list(self._source_df.columns)
                if self._source_df is not None
                else list(self._get_all_column_names())
            )
        except Exception:
            columns = []
        known = bool(columns)
        for op in before:
            known = known or (
                isinstance(op, LazyRelationalOp)
                and op.op_type == "SELECT"
                and bool(op.fields)
                and not any(is_star_item(f) for f in op.fields)
            )
            columns = op.transform_columns(columns)
        return False, columns, known

    def _has_pending_write(self) -> bool:
        """
        Whether this DataStore is a write statement (INSERT, UPDATE or
        DELETE) that ``execute()`` runs. Shortcuts that read the pipeline's
        rows (labelled queries, Arrow, operands, probes) must not stand in
        for it.
        """
        return bool(self._delete_flag or self._update_fields or self._insert_columns)

    def _runs_as_one_query(self) -> bool:
        """
        Whether ``to_sql()`` is the whole pipeline: a write statement, no
        lazy ops, a pipeline the flat query-builder SQL renders, or one the
        planner runs as a single SQL step against this SQL source. Otherwise
        the pipeline reads a DataFrame or continues in pandas after its
        first SQL step.
        """
        if self._has_pending_write():
            return True
        if not self._lazy_ops:
            return True
        if not (self._table_function or self.table_name):
            return False
        if self._flat_sql_renders_pipeline():
            return True
        segments = self._plan_segments()[0].segments
        return (
            len(segments) == 1
            and segments[0].is_sql()
            and segments[0].plan is not None
        )

    # ========== Static Factory Methods for Data Sources ==========

    @classmethod
    def from_file(
        cls,
        path: str,
        format: str = None,
        structure: str = None,
        compression: str = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from local file.

        Args:
            path: File path (supports glob patterns)
            format: File format (optional, auto-detected from extension).
                    For CSV files, defaults to 'CSVWithNames' (first row is header),
                    matching pandas' default behavior.
            structure: Optional table structure
            compression: Optional compression method
            **kwargs: Additional connection parameters

        Example:
            >>> ds = DataStore.from_file("data.parquet")
            >>> ds = DataStore.from_file("data.csv")  # Uses CSVWithNames (header row)
            >>> ds = DataStore.from_file("data.csv", format="CSV")  # No header row
        """
        # Auto-infer format from file extension if not specified
        if format is None:
            from .uri_parser import _infer_format_from_path

            format = _infer_format_from_path(path)

        ds = cls(
            "file",
            path=path,
            format=format,
            structure=structure,
            compression=compression,
            **kwargs,
        )

        # Use UTC timezone to ensure datetime values match pandas (which uses naive UTC)
        # New versions of chDB may apply system timezone, causing value shifts
        from .config import is_performance_mode

        if not is_performance_mode():
            ds._format_settings["session_timezone"] = "UTC"

        # For Parquet files, enable row order preservation to match pandas behavior
        # chDB may read row groups in parallel which can reorder rows
        if format and format.lower() == "parquet":
            if not is_performance_mode():
                ds._format_settings["input_format_parquet_preserve_order"] = 1

        # For CSV/TSV files, infer exponent-notation numbers such as 3.2e-05 as
        # Float64 like pandas does; ClickHouse infers them as String by default
        if format and format.lower().startswith(("csv", "tsv", "tabseparated")):
            ds._format_settings["input_format_try_infer_exponent_floats"] = 1

        return ds

    @classmethod
    def from_s3(
        cls,
        url: str,
        access_key_id: str = None,
        secret_access_key: str = None,
        format: str = None,
        nosign: bool = False,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from S3.

        Args:
            url: S3 URL
            access_key_id: AWS access key (optional if nosign=True)
            secret_access_key: AWS secret key (optional if nosign=True)
            format: Data format (optional, auto-detected)
            nosign: Use anonymous access
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_s3("s3://bucket/data.parquet", nosign=True)
            >>> ds = DataStore.from_s3("s3://bucket/data.csv",
            ...                        access_key_id="KEY",
            ...                        secret_access_key="SECRET")
        """
        return cls(
            "s3",
            url=url,
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            format=format,
            nosign=nosign,
            **kwargs,
        )

    @classmethod
    def from_hdfs(
        cls, uri: str, format: str = None, structure: str = None, **kwargs
    ) -> "DataStore":
        """
        Create DataStore from HDFS.

        Args:
            uri: HDFS URI (e.g., 'hdfs://namenode:9000/path')
            format: Data format (optional, auto-detected)
            structure: Optional table structure
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_hdfs("hdfs://namenode:9000/data/*.parquet")
        """
        return cls("hdfs", uri=uri, format=format, structure=structure, **kwargs)

    @classmethod
    def from_mysql(
        cls,
        host: str,
        database: str = None,
        table: str = None,
        user: str = None,
        password: str = "",
        port: int = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from MySQL database.

        Args:
            host: MySQL server address (host or host:port)
            database: Database name (optional - can be set later with use())
            table: Table name (optional - can be set later with ds["db.table"])
            user: Username
            password: Password
            port: Server port (optional - can also be included in host as host:port)
            **kwargs: Additional parameters

        Examples:
            >>> # Connection level - browse metadata
            >>> ds = DataStore.from_mysql("localhost:3306", user="root", password="pass")
            >>> ds.databases()  # ['db1', 'db2', ...]
            >>> ds.tables("mydb")  # ['users', 'orders', ...]

            >>> # Table level - ready for queries
            >>> ds = DataStore.from_mysql("localhost:3306", "mydb", "users",
            ...                           user="root", password="pass")
        """
        if port is not None and ":" not in str(host):
            host = f"{host}:{port}"
        return cls(
            "mysql",
            host=host,
            database=database,
            table=table,
            user=user,
            password=password,
            **kwargs,
        )

    @classmethod
    def from_postgresql(
        cls,
        host: str,
        database: str = None,
        table: str = None,
        user: str = None,
        password: str = "",
        port: int = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from PostgreSQL database.

        Args:
            host: PostgreSQL server address (host or host:port)
            database: Database name (optional - can be set later with use())
            table: Table name (can include schema like 'schema.table', optional)
            user: Username
            password: Password
            port: Server port (optional - can also be included in host as host:port)
            **kwargs: Additional parameters

        Examples:
            >>> # Connection level - browse metadata
            >>> ds = DataStore.from_postgresql("localhost:5432", user="postgres", password="pass")
            >>> ds.databases()  # ['db1', 'db2', ...]
            >>> ds.tables("mydb")  # ['users', 'orders', ...]

            >>> # Table level - ready for queries
            >>> ds = DataStore.from_postgresql("localhost:5432", "mydb", "users",
            ...                                user="postgres", password="pass")
        """
        if port is not None and ":" not in str(host):
            host = f"{host}:{port}"
        return cls(
            "postgresql",
            host=host,
            database=database,
            table=table,
            user=user,
            password=password,
            **kwargs,
        )

    @classmethod
    def from_clickhouse(
        cls,
        host: str,
        database: str = None,
        table: str = None,
        user: str = "default",
        password: str = "",
        secure: bool = False,
        port: int = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from remote ClickHouse server.

        Auto-detects ClickHouse Cloud connections: hosts ending with
        ``.clickhouse.cloud`` automatically use ``remoteSecure()`` on port 9440.
        Port 9440 also auto-enables secure mode.

        Args:
            host: ClickHouse server address (host or host:port)
            database: Database name (optional - can be set later with use())
            table: Table name (optional - can be set later with ds["db.table"])
            user: Username (default: 'default')
            password: Password
            secure: Use secure connection (remoteSecure)
            port: Server port (optional - can also be included in host as host:port)
            **kwargs: Additional parameters

        Examples:
            >>> # Connection level - browse metadata
            >>> ds = DataStore.from_clickhouse("localhost:9000", user="default", password="")
            >>> ds.databases()  # ['default', 'system', ...]
            >>> ds.tables("default")  # ['events', 'users', ...]

            >>> # Table level - ready for queries
            >>> ds = DataStore.from_clickhouse("localhost:9000", "default", "events")
            >>> ds_secure = DataStore.from_clickhouse("server:9440", "default", "events",
            ...                                       secure=True)

            >>> # ClickHouse Cloud - auto-detected, no need for secure=True or port
            >>> ds = DataStore.from_clickhouse("xxx.clickhouse.cloud",
            ...     user="default", password="pass", database="default", table="events")
        """
        if port is not None and ":" not in str(host):
            host = f"{host}:{port}"
        return cls(
            "clickhouse",
            host=host,
            database=database,
            table=table,
            user=user,
            password=password,
            secure=secure,
            **kwargs,
        )

    @classmethod
    def from_mongodb(
        cls,
        host: str,
        database: str,
        collection: str,
        user: str,
        password: str = "",
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from MongoDB (read-only).

        Args:
            host: MongoDB server address (host:port)
            database: Database name
            collection: Collection name
            user: Username
            password: Password
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_mongodb("localhost:27017", "mydb", "users",
            ...                             user="admin", password="pass")
        """
        return cls(
            "mongodb",
            host=host,
            database=database,
            collection=collection,
            user=user,
            password=password,
            **kwargs,
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        format: str = None,
        structure: str = None,
        headers: List[str] = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from HTTP/HTTPS URL.

        Args:
            url: HTTP(S) URL to the data
            format: Data format (optional, auto-detected from URL if not provided)
            structure: Optional table structure
            headers: Optional HTTP headers
            **kwargs: Additional parameters

        Example:
            >>> # Auto-detect format from URL
            >>> ds = DataStore.from_url("https://example.com/data.json")
            >>>
            >>> # Explicit format
            >>> ds = DataStore.from_url("https://example.com/data.json",
            ...                         format="JSONEachRow")
        """
        return cls(
            "url",
            url=url,
            format=format,
            structure=structure,
            headers=headers,
            **kwargs,
        )

    @classmethod
    def from_sqlite(cls, database_path: str, table: str, **kwargs) -> "DataStore":
        """
        Create DataStore from SQLite database (read-only).

        Args:
            database_path: Path to SQLite database file
            table: Table name
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_sqlite("/path/to/database.db", "users")
        """
        return cls("sqlite", database_path=database_path, table=table, **kwargs)

    @classmethod
    def from_iceberg(
        cls,
        url: str,
        access_key_id: str = None,
        secret_access_key: str = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from Apache Iceberg table (read-only).

        Args:
            url: Path to Iceberg table
            access_key_id: Access key for cloud storage
            secret_access_key: Secret key for cloud storage
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_iceberg("s3://warehouse/my_table",
            ...                             access_key_id="KEY",
            ...                             secret_access_key="SECRET")
        """
        return cls(
            "iceberg",
            url=url,
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            **kwargs,
        )

    @classmethod
    def from_delta(
        cls,
        url: str,
        access_key_id: str = None,
        secret_access_key: str = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from Delta Lake table (read-only).

        Args:
            url: Path to Delta Lake table
            access_key_id: Access key for cloud storage
            secret_access_key: Secret key for cloud storage
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_delta("s3://bucket/delta_table",
            ...                           access_key_id="KEY",
            ...                           secret_access_key="SECRET")
        """
        return cls(
            "delta",
            url=url,
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            **kwargs,
        )

    @classmethod
    def from_numbers(
        cls, count: int, start: int = None, step: int = None, **kwargs
    ) -> "DataStore":
        """
        Create DataStore that generates number sequence.

        Args:
            count: Number of values to generate
            start: Start number (optional)
            step: Step size (optional)
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_numbers(100)  # 0 to 99
            >>> ds = DataStore.from_numbers(10, start=10)  # 10 to 19
            >>> ds = DataStore.from_numbers(10, start=0, step=2)  # Even numbers
        """
        return cls("numbers", count=count, start=start, step=step, **kwargs)

    @classmethod
    def from_azure(
        cls,
        connection_string: str,
        container: str,
        path: str = "",
        format: str = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from Azure Blob Storage.

        Args:
            connection_string: Azure connection string
            container: Container name
            path: Blob path (supports glob patterns)
            format: Data format (optional, auto-detected)
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_azure(
            ...     connection_string="DefaultEndpointsProtocol=https;...",
            ...     container="mycontainer",
            ...     path="data/*.parquet"
            ... )
        """
        return cls(
            "azure",
            connection_string=connection_string,
            container=container,
            path=path,
            format=format,
            **kwargs,
        )

    @classmethod
    def from_gcs(
        cls,
        url: str,
        hmac_key: str = None,
        hmac_secret: str = None,
        format: str = None,
        nosign: bool = False,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from Google Cloud Storage.

        Args:
            url: GCS URL (https://storage.googleapis.com/bucket/path)
            hmac_key: GCS HMAC key (optional if nosign)
            hmac_secret: GCS HMAC secret (optional if nosign)
            format: Data format (optional, auto-detected)
            nosign: Use anonymous access
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_gcs(
            ...     "gs://bucket/data.parquet",
            ...     hmac_key="KEY",
            ...     hmac_secret="SECRET"
            ... )
        """
        return cls(
            "gcs",
            url=url,
            hmac_key=hmac_key,
            hmac_secret=hmac_secret,
            format=format,
            nosign=nosign,
            **kwargs,
        )

    @classmethod
    def from_redis(
        cls,
        host: str,
        key: str,
        structure: str,
        password: str = None,
        db_index: int = 0,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from Redis key-value store.

        Args:
            host: Redis server address (host:port)
            key: Name of the primary-key column in structure
            structure: Table structure 'key Type, v1 Type, ...'
            password: Redis password (optional)
            db_index: Database index (default: 0)
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_redis(
            ...     host="localhost:6379",
            ...     key="key",
            ...     structure="key String, value String, score UInt32"
            ... )
        """
        return cls(
            "redis",
            host=host,
            key=key,
            structure=structure,
            password=password,
            db_index=db_index,
            **kwargs,
        )

    @classmethod
    def from_hudi(
        cls,
        url: str,
        access_key_id: str = None,
        secret_access_key: str = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore from Apache Hudi table (read-only).

        Args:
            url: Path to Hudi table in S3
            access_key_id: AWS access key
            secret_access_key: AWS secret key
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_hudi(
            ...     "s3://bucket/hudi_table",
            ...     access_key_id="KEY",
            ...     secret_access_key="SECRET"
            ... )
        """
        return cls(
            "hudi",
            url=url,
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            **kwargs,
        )

    @classmethod
    def from_random(
        cls,
        structure: str,
        random_seed: int = None,
        max_string_length: int = None,
        max_array_length: int = None,
        **kwargs,
    ) -> "DataStore":
        """
        Create DataStore that generates random data for testing.

        Args:
            structure: Table structure with column types
            random_seed: Random seed for reproducibility (optional)
            max_string_length: Max string length (optional)
            max_array_length: Max array length (optional)
            **kwargs: Additional parameters

        Example:
            >>> ds = DataStore.from_random(
            ...     structure="id UInt32, name String, value Float64",
            ...     random_seed=42
            ... )
        """
        return cls(
            "generaterandom",
            structure=structure,
            random_seed=random_seed,
            max_string_length=max_string_length,
            max_array_length=max_array_length,
            **kwargs,
        )

    @classmethod
    def from_df(cls, df, name: str = None) -> "DataStore":
        """
                Create DataStore from a pandas DataFrame.

                This allows you to use DataStore's query building and lazy execution
                features on an existing DataFrame.

                Args:
                    df: pandas DataFrame to wrap
                    name: Optional name for the data source (used in explain output)

                Returns:
                    DataStore wrapping the DataFrame

                Example:
                    >>> import pandas as pd
        import numpy as np
                    >>> df = pd.DataFrame({'name': ['Alice', 'Bob'], 'age': [25, 30]})
                    >>> ds = DataStore.from_df(df)
                    >>> ds.filter(ds.age > 26).to_df()
                       name  age
                    1   Bob   30

                    >>> # With SQL operations
                    >>> ds = DataStore.from_df(df, name='users')
                    >>> ds.sql("SELECT * FROM __df__ WHERE age > 26").to_df()
        """
        from .lazy_ops import LazyDataFrameSource

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

        from .lazy_ops import LazyDataFrameSource

        # Create a new DataStore with DataFrame source
        new_ds = cls()

        # Cache the DataFrame for later SQL access if needed
        # PythonTableFunction will be created on-demand when SQL functions are used
        new_ds._source_df = df
        new_ds._source_df_name = name

        # No table function yet - will be created on-demand
        new_ds._table_function = None
        new_ds.table_name = None

        # Clear other state
        new_ds._select_fields = []
        new_ds._select_star = False
        new_ds._where_condition = None
        new_ds._joins = []
        new_ds._groupby_fields = []
        new_ds._having_condition = None
        new_ds._orderby_fields = []
        new_ds._limit_value = None
        new_ds._offset_value = None
        new_ds._distinct = False
        new_ds._distinct_subset = None

        # Add the DataFrame as a lazy source for pandas-style operations
        new_ds._lazy_ops = [LazyDataFrameSource(df)]

        # Set source description for explain()
        shape_str = f"{df.shape[0]} rows x {df.shape[1]} cols"
        new_ds._original_source_desc = f"DataFrame({name or 'unnamed'}, {shape_str})"

        # Build schema from DataFrame dtypes
        new_ds._schema = {col: str(dtype) for col, dtype in df.dtypes.items()}

        return new_ds

    @classmethod
    def from_dataframe(cls, df, name: str = None) -> "DataStore":
        """
                Create DataStore from a pandas DataFrame.

                Alias for `from_df()`. See `from_df()` for full documentation.

                Args:
                    df: pandas DataFrame to wrap
                    name: Optional name for the data source (used in explain output)

                Returns:
                    DataStore wrapping the DataFrame

                Example:
                    >>> import pandas as pd
        import numpy as np
                    >>> df = pd.DataFrame({'name': ['Alice', 'Bob'], 'age': [25, 30]})
                    >>> ds = DataStore.from_dataframe(df)
                    >>> ds.filter(ds.age > 26).to_df()
        """
        return cls.from_df(df, name=name)

    @classmethod
    def from_arrow(cls, data, name: str = None) -> "DataStore":
        """
        Create a DataStore from any Arrow-compatible object.

        Accepts anything implementing the Arrow PyCapsule interface
        (``__arrow_c_stream__`` / ``__arrow_c_array__``) — a ``pyarrow.Table``,
        ``polars.DataFrame``, a pandas 3.x DataFrame, another DataStore, a DuckDB
        relation, etc. — as well as raw pyarrow ``Table`` / ``RecordBatch`` /
        ``RecordBatchReader`` objects, and a plain ``pandas.DataFrame`` (which on
        pandas 2.x has no PyCapsule interface, so it is handled directly).

        Like pandas 3.0's ``DataFrame.from_arrow``, ingest currently relies on
        pyarrow to materialize a pandas frame, so it is *not* zero-copy on import.
        The zero-copy, native-typed path is on export — see :meth:`to_arrow` and
        :meth:`__arrow_c_stream__`.

        Args:
            data: Arrow-compatible object.
            name: Optional source name (used in ``explain()`` output).

        Returns:
            DataStore wrapping the data.

        Example:
            >>> import pyarrow as pa
            >>> tbl = pa.table({"n": [1, 2, 3], "name": ["a", "b", "c"]})
            >>> ds = DataStore.from_arrow(tbl)
            >>> ds.filter(ds.n > 1).to_df()
               n name
            1  2    b
            2  3    c
        """
        import pyarrow as pa

        # A pandas DataFrame goes straight through from_df: its own dtypes are the
        # faithful representation, and pandas 2.x DataFrames don't implement the
        # PyCapsule interface (so the hasattr branch below would miss them).
        if isinstance(data, pd.DataFrame):
            return cls.from_df(data, name=name)

        if isinstance(data, pa.Table):
            table = data
        elif isinstance(data, pa.RecordBatch):
            table = pa.Table.from_batches([data])
        elif isinstance(data, pa.RecordBatchReader):
            table = data.read_all()
        elif hasattr(data, "__arrow_c_stream__") or hasattr(data, "__arrow_c_array__"):
            # pyarrow >= 14 consumes any PyCapsule producer (Polars, pandas 3.x,
            # DuckDB, another DataStore, ...).
            table = pa.table(data)
        else:
            raise TypeError(
                "from_arrow() expects an Arrow-compatible object implementing the "
                "Arrow PyCapsule interface (__arrow_c_stream__ / __arrow_c_array__); "
                f"got {type(data).__name__}"
            )

        # chDB's Python() table function rejects ``pd.ArrowDtype`` columns
        # outright (code 48, NOT_IMPLEMENTED), so materialize into dtypes it can
        # read. Integers and booleans use pandas' nullable extension dtypes, which
        # keep nullability without the int->float widening the default conversion
        # would apply; every other type takes the default NumPy-backed mapping.
        #
        # Floats deliberately stay NumPy-backed: pandas nullable Float64/Float32
        # built by pyarrow leave 0.0 under the validity mask and chDB reads it as
        # a real 0 (chdb-core#225). NumPy float64 + NaN round-trips correctly.
        def _pandas_dtype(arrow_type):
            if pa.types.is_unsigned_integer(arrow_type):
                return pd.UInt64Dtype()
            if pa.types.is_signed_integer(arrow_type):
                return pd.Int64Dtype()
            if pa.types.is_boolean(arrow_type):
                return pd.BooleanDtype()
            return None

        return cls.from_df(table.to_pandas(types_mapper=_pandas_dtype), name=name)

    @classmethod
    def uri(cls, uri: str, **kwargs) -> "DataStore":
        """
        Create DataStore from a URI string with automatic type inference.

        This is the simplest way to create a DataStore - just provide a URI
        and the source type and parameters will be automatically inferred.

        Args:
            uri: Connection URI string
            **kwargs: Additional parameters to override auto-detected values

        Supported URI formats:
            - Local files: "file:///path/to/data.csv" or "/path/to/data.csv"
            - S3: "s3://bucket/key?access_key_id=KEY&secret_access_key=SECRET"
            - Google Cloud Storage: "gs://bucket/path?hmac_key=KEY&hmac_secret=SECRET"
            - Azure Blob Storage: "az://container/blob?account_name=NAME&account_key=KEY"
            - HDFS: "hdfs://namenode:port/path"
            - HTTP/HTTPS: "https://example.com/data.json"
            - MySQL: "mysql://user:pass@host:port/database/table"
            - PostgreSQL: "postgresql://user:pass@host:port/database/table"
            - MongoDB: "mongodb://user:pass@host:port/database.collection"
            - SQLite: "sqlite:///path/to/db.db?table=tablename"
            - Redis: "redis://host:port/db?key=mykey&password=pass"
            - ClickHouse: "clickhouse://host:port/database/table?user=USER&password=PASS"
            - Iceberg: "iceberg://catalog/namespace/table"
            - Delta Lake: "deltalake:///path/to/table"
            - Hudi: "hudi:///path/to/table"

        Examples:
            >>> # Simple local file
            >>> ds = DataStore.uri("/path/to/data.csv")
            >>> ds.connect()
            >>> result = ds.select("*").execute()

            >>> # S3 with auto-detection
            >>> ds = DataStore.uri("s3://mybucket/data.parquet?nosign=true")
            >>> result = ds.select("*").execute()

            >>> # MySQL with full connection string
            >>> ds = DataStore.uri("mysql://root:pass@localhost:3306/mydb/users")
            >>> result = ds.select("name", "email").filter(ds.age > 18).execute()

            >>> # PostgreSQL
            >>> ds = DataStore.uri("postgresql://user:pass@localhost:5432/mydb/products")
            >>> result = ds.select("*").limit(10).execute()

            >>> # Override auto-detected parameters
            >>> ds = DataStore.uri("s3://bucket/data.csv", format="CSV")
        """
        # Parse the URI to get source_type and connection parameters
        source_type, parsed_kwargs = parse_uri(uri)

        # Merge parsed kwargs with user-provided kwargs (user kwargs take precedence)
        final_kwargs = {**parsed_kwargs, **kwargs}

        # Extract table name if present (for database sources)
        table = final_kwargs.pop("table", None)

        # Create and return DataStore
        return cls(source=source_type, table=table, **final_kwargs)

    # ========== Data Source Operations ==========

    def with_format_settings(self, **settings) -> "DataStore":
        """
        Add format-specific settings for table functions.

        Args:
            **settings: Format settings (e.g., format_csv_delimiter='|',
                       input_format_parquet_filter_push_down=1, etc.)

        Example:
            >>> ds = DataStore("file", path="data.csv", format="CSV")
            >>> ds.with_format_settings(
            ...     format_csv_delimiter='|',
            ...     input_format_csv_skip_first_lines=1,
            ...     input_format_csv_trim_whitespaces=1
            ... )

        Returns:
            New DataStore with settings applied (immutable)
        """
        from copy import copy, deepcopy

        # Create a copy (immutable pattern)
        new_ds = copy(self)
        new_ds._format_settings.update(settings)
        if new_ds._table_function:
            # Deep copy table_function to avoid modifying shared state
            new_ds._table_function = deepcopy(self._table_function)
            new_ds._table_function.with_settings(**settings)
        return new_ds

    def connect(self, test_connection: bool = True) -> "DataStore":
        """
        Connect to the data source using chdb.

        Args:
            test_connection: If True, verify data source accessibility by
                executing a test query (SELECT 1). Default is True.

        Returns:
            self for chaining

        Raises:
            ConnectionError: If connection fails or data source is not accessible
        """
        self._logger.debug("Connecting to data source (database=%s)...", self.database)

        origin = self._frozen_origin() if self._frozen_origin else None
        if origin is not None and self._connection is None:
            # A frozen view reads through its DataStore's connection.
            if origin._executor is None:
                origin.connect(test_connection)
            self._connection, self._executor = origin._connection, origin._executor
            return self

        if self._connection is None:
            # When using table functions, don't pass table function params to connection
            # Only pass database parameter
            if self._table_function is not None:
                self._connection = Connection(self.database)
                self._logger.debug("Created connection for table function")
            else:
                self._connection = Connection(self.database, **self.connection_params)
                self._logger.debug(
                    "Created connection with params: %s", self.connection_params
                )

        try:
            self._connection.connect()
            self._executor = Executor(self._connection)
            self._logger.debug("Connection established successfully")

            # Try to get schema if table exists (but not for table functions)
            # For table functions, schema is discovered via _discover_table_function_schema()
            if self._table_function is None and self.table_name:
                self._discover_schema()
                self._logger.debug("Schema discovered: %s", self._schema)

            # Test data source accessibility for table functions
            if self._table_function is not None and test_connection:
                self._test_data_source()

            return self
        except Exception as e:
            self._logger.error("Connection failed: %s", e)
            friendly_msg = translate_remote_error(e, self._remote_params)
            raise ConnectionError(f"Failed to connect: {friendly_msg}")

    def _test_data_source(self) -> None:
        """
        Test if the data source is accessible by executing a simple query.

        For table functions (file, S3, MySQL, etc.), this executes
        SELECT 1 FROM <table_function> LIMIT 1 to verify accessibility.

        Raises:
            ConnectionError: If data source is not accessible
        """
        if self._table_function is None or self._executor is None:
            return

        try:
            table_source = self._table_function.to_sql()
            test_sql = f"SELECT 1 FROM {table_source} LIMIT 1"
            self._logger.debug("Testing data source accessibility: %s", test_sql)
            self._executor.execute(test_sql)
            self._logger.debug("Data source is accessible")
        except Exception as e:
            self._logger.error("Data source not accessible: %s", e)
            friendly_msg = translate_remote_error(e, self._remote_params)
            raise ConnectionError(f"Data source not accessible: {friendly_msg}")

    def schema(self) -> dict:
        """
        Get the schema of the data source.

        For table functions, this executes DESCRIBE to discover column types.
        Requires connect() to be called first.

        Returns:
            Dict mapping column names to their types

        Example:
            >>> ds = DataStore.from_file('data.csv')
            >>> ds.connect()
            >>> ds.schema()
            {'id': 'Int64', 'name': 'String', 'age': 'Int64'}
        """
        if self._schema:
            return self._schema

        if self._executor is None:
            self.connect(test_connection=False)

        if self._table_function is not None:
            self._discover_table_function_schema()
        elif self.table_name:
            self._discover_schema()

        return self._schema

    def _discover_table_function_schema(self) -> None:
        """
        Discover schema for table functions and verify data source accessibility.

        For table functions (file, S3, MySQL, etc.), this executes
        DESCRIBE <table_function> to both verify accessibility and get schema.

        Raises:
            ConnectionError: If data source is not accessible
        """
        if self._table_function is None or self._executor is None:
            return

        try:
            # Use DESCRIBE to both test connectivity and get schema
            table_source = self._table_function.to_sql()
            describe_sql = f"DESCRIBE {table_source}"

            # Apply format settings if present (important for custom delimiters, etc.)
            if self._format_settings:
                settings_parts = []
                for key, value in self._format_settings.items():
                    if isinstance(value, str):
                        escaped = value.replace("\\", "\\\\").replace("'", "''")
                        settings_parts.append(f"{key}='{escaped}'")
                    else:
                        settings_parts.append(f"{key}={value}")
                if settings_parts:
                    describe_sql += " SETTINGS " + ", ".join(settings_parts)

            self._logger.debug(
                "Discovering schema for table function: %s", describe_sql
            )
            result = self._executor.execute(describe_sql)

            # Build schema dictionary from DESCRIBE result
            self._schema = {}
            for row in result.rows:
                # ClickHouse DESCRIBE returns: (name, type, default_type, default_expression, comment, ...)
                col_name = row[0]
                col_type = row[1]
                self._schema[col_name] = col_type

            self._logger.debug(
                "Data source is accessible, schema discovered: %s", self._schema
            )
        except Exception as e:
            self._logger.error("Data source not accessible: %s", e)
            friendly_msg = translate_remote_error(e, self._remote_params)
            raise ConnectionError(f"Data source not accessible: {friendly_msg}")

    def _get_table_alias(self) -> str:
        """
        Get a short alias for table functions.

        For file table functions, extracts filename without extension.
        For other table functions, uses table name or a generic name.
        """
        alias = getattr(self._table_function, "alias", None)
        if alias:
            return alias
        if self._table_function and hasattr(self._table_function, "params"):
            # Try to get a meaningful alias from path
            path = self._table_function.params.get("path")
            if path:
                import os

                # Extract filename without extension
                basename = os.path.basename(path)
                name_without_ext = os.path.splitext(basename)[0]
                return name_without_ext

            # For other table functions, try to use table name
            table = self._table_function.params.get("table")
            if table:
                return table

            # For numbers or other generators
            if hasattr(self._table_function, "__class__"):
                class_name = self._table_function.__class__.__name__.replace(
                    "TableFunction", ""
                ).lower()
                return class_name

        # Fallback to table name or generic
        return self.table_name if self.table_name else "tbl"

    def _join_table_name(self) -> Optional[str]:
        """The name a JOIN gives this DataStore's table, if it has one."""
        return self._get_table_alias() if self._table_function else self.table_name

    def _resolve_expr_dependencies(
        self, expr: "Expression", _visited: set = None
    ) -> "Expression":
        """
        Recursively resolve computed column references in an expression.

        When a computed column (created via assign()) is referenced in another
        expression, this method expands it to the original expression, so
        consumers that need source-relative expressions (``_computed_columns``)
        can use it. See :func:`resolve_computed_references`.
        """
        from .expressions import resolve_computed_references

        return resolve_computed_references(
            expr, getattr(self, "_computed_columns", None) or {}, _visited
        )

    def _ensure_sql_source(self) -> bool:
        """
        Ensure we have a SQL source (table function or table name) for SQL operations.

        If this DataStore was created from a DataFrame via from_df() and doesn't
        have a table function yet, creates a PythonTableFunction on-demand.

        Index preservation: If the source DataFrame has a custom index (from set_index()),
        the index is reset and stored as a regular column. The index info is tracked in
        _index_info so it can be restored after SQL execution.

        Returns:
            True if SQL source is available, False otherwise
        """
        # Already have SQL source
        if self._table_function or self.table_name:
            return True

        # Check if we have a cached DataFrame from from_df()
        if self._source_df is not None:
            from .table_functions import PythonTableFunction
            from .lazy_ops import (
                LazyDataFrameSource,
                LazyGroupByAgg,
                LazyJoin,
                LazyRelationalOp,
                LazyColumnSelection,
                LazyUnion,
            )

            # The table function stands for the DataFrame source and the ops
            # baked into it below; the pipeline keeps their lineage.
            lineage_identity, lineage_ops = self._lineage()

            # Columns before the first aggregation, join or union: ops after
            # it read the aggregated or combined rows, so only the ops before
            # it can be baked into the DataFrame below.
            first_agg = next(
                (
                    i
                    for i, op in enumerate(self._lazy_ops)
                    if isinstance(op, (LazyGroupByAgg, LazyJoin, LazyUnion))
                ),
                len(self._lazy_ops),
            )
            current_cols = list(self._source_df.columns)
            for op in self._lazy_ops[:first_agg]:
                current_cols = op.transform_columns(current_cols)
            source_cols = list(self._source_df.columns)

            # Check if columns have changed from the source
            df_to_use = self._source_df
            columns_changed = (
                set(current_cols) != set(source_cols) or current_cols != source_cols
            )

            if columns_changed and current_cols:
                # Apply column selection to the DataFrame
                existing_cols = [c for c in current_cols if c in df_to_use.columns]
                if existing_cols:
                    df_to_use = df_to_use[existing_cols]
                    self._source_df = df_to_use

            # The schema lists the columns of the DataFrame the table function
            # reads (an index reset below stays out, as it isn't a column).
            known_types = self._schema or {}
            self._schema = {
                col: known_types.get(col, str(dtype))
                for col, dtype in df_to_use.dtypes.items()
            }

            # Preserve index info if DataFrame has a custom index
            # A custom index is one with a name (from set_index()) or a MultiIndex
            has_custom_index = (
                df_to_use.index.name is not None
                or isinstance(df_to_use.index, pd.MultiIndex)
                or (
                    hasattr(df_to_use.index, "names")
                    and any(n is not None for n in df_to_use.index.names)
                )
            )

            # Also check for non-contiguous index (e.g., after dropna, filter, etc.)
            # chDB's Python() table function requires contiguous 0..n-1 index for correct data access
            has_noncontiguous_index = len(df_to_use) > 0 and not df_to_use.index.equals(
                pd.RangeIndex(len(df_to_use))
            )

            if has_custom_index:
                # Store index info for restoration after SQL execution
                if isinstance(df_to_use.index, pd.MultiIndex):
                    self._index_info = {
                        "names": list(df_to_use.index.names),
                        "is_multiindex": True,
                    }
                else:
                    self._index_info = {
                        "name": df_to_use.index.name,
                        "is_multiindex": False,
                    }
                # Reset index to include it as a column for SQL processing
                df_to_use = df_to_use.reset_index()
            elif has_noncontiguous_index:
                # Non-contiguous index without a name (e.g., from dropna/filter)
                # Store original index for potential restoration
                self._index_info = {
                    "original_index": df_to_use.index.copy(),
                    "is_noncontiguous": True,
                }
                # Reset index to contiguous 0..n-1 for chDB compatibility
                df_to_use = df_to_use.reset_index(drop=True)

            # Create PythonTableFunction on-demand with the (possibly filtered) DataFrame
            self._table_function = PythonTableFunction(
                df=df_to_use, name=self._source_df_name
            )

            # Remove lazy ops that have been "baked" into the DataFrame:
            # - LazyDataFrameSource (will use SQL instead)
            # - SELECT ops that we've already applied to the DataFrame
            # - LazyColumnSelection that we've already applied
            self._lazy_ops = [
                op
                for i, op in enumerate(self._lazy_ops)
                if not isinstance(op, LazyDataFrameSource)
                and not (
                    i < first_agg
                    and columns_changed
                    and (
                        isinstance(op, LazyColumnSelection)
                        or (isinstance(op, LazyRelationalOp) and op.op_type == "SELECT")
                    )
                )
            ]
            self._rewrite_lineage((lineage_identity, lineage_ops))
            return True

        return False

    def _discover_schema(self):
        """Discover table schema from chdb."""
        if not self._executor or not self.table_name:
            return

        try:
            # Query system tables for schema info
            sql = (
                f"DESCRIBE TABLE {format_identifier(self.table_name, self.quote_char)}"
            )
            result = self._executor.execute(sql)

            # Build schema dictionary
            self._schema = {}
            for row in result.rows:
                # ClickHouse DESCRIBE returns: (name, type, default_type, default_expression, comment, ...)
                col_name = row[0]
                col_type = row[1]
                self._schema[col_name] = col_type
        except Exception:
            # Table might not exist yet, that's ok
            self._schema = {}

    def _get_current_columns(self) -> List[str]:
        """
        Get the current column list after applying lazy operations.

        This method tracks how columns change through the lazy op chain
        WITHOUT executing the operations. Used by _ensure_sql_source() and
        other methods that need to know the current column state.

        Returns:
            List of column names after all lazy ops would be applied
        """
        # Start with source DataFrame columns
        if self._source_df is not None:
            columns = list(self._source_df.columns)
        else:
            columns = list(self._get_all_column_names())

        # Apply column transformations from lazy ops
        for op in self._lazy_ops:
            columns = op.transform_columns(columns)

        return columns

    def _known_current_columns(self) -> List[str]:
        """
        ``_get_current_columns()`` as far as it is known without reaching
        the source: when the source is unreachable, only the columns the
        lazy ops name (an explicit projection, assigned columns).
        """
        try:
            return self._get_current_columns()
        except (ConnectionError, ExecutionError) as e:
            self._logger.debug("Source columns unknown: %s", e)
            columns: List[str] = []
            for op in self._lazy_ops:
                columns = op.transform_columns(columns)
            return columns

    def _get_all_column_names(self) -> List[str]:
        """
        Get all column names for the current data source.

        Used for LazyWhere/LazyMask SQL pushdown (CASE WHEN generation).
        Tries multiple sources:
        1. Cached schema (_schema with real types)
        2. DESCRIBE query on table function
        3. LIMIT 0 query to get column names (without types)

        Returns:
            List of column names, or empty list if unavailable
        """
        # Try cached schema first (only if it has real types)
        if self._schema and not all(v == "Unknown" for v in self._schema.values()):
            return list(self._schema.keys())

        # Try to discover schema
        if self._executor is None:
            self.connect()

        # For table functions - use DESCRIBE to get types
        if self._table_function:
            try:
                table_source = self._table_function.to_sql()
                describe_sql = f"DESCRIBE {table_source}"
                result = self._executor.execute(describe_sql)
                # DESCRIBE returns: (name, type, default_type, default_expression, ...)
                self._schema = {}
                columns = []
                for row in result.rows:
                    col_name = row[0]
                    col_type = row[1] if len(row) > 1 else "Unknown"
                    columns.append(col_name)
                    self._schema[col_name] = col_type
                self._logger.debug("Schema discovered via DESCRIBE: %s", self._schema)
                return columns
            except Exception as e:
                self._logger.debug("DESCRIBE failed: %s, trying LIMIT 0", e)

        # For regular tables - use DESCRIBE TABLE
        elif self.table_name:
            try:
                describe_sql = f"DESCRIBE TABLE {format_identifier(self.table_name, self.quote_char)}"
                result = self._executor.execute(describe_sql)
                self._schema = {}
                columns = []
                for row in result.rows:
                    col_name = row[0]
                    col_type = row[1] if len(row) > 1 else "Unknown"
                    columns.append(col_name)
                    self._schema[col_name] = col_type
                return columns
            except Exception as e:
                self._logger.debug("DESCRIBE TABLE failed: %s", e)

        # Fallback: LIMIT 0 query (no type info)
        try:
            if self._table_function:
                table_source = self._table_function.to_sql()
            elif self.table_name:
                table_source = format_identifier(self.table_name, self.quote_char)
            else:
                return []

            sql = f"SELECT * FROM {table_source} LIMIT 0"
            result = self._executor.execute(sql)
            df = result.to_df()
            columns = list(df.columns)
            # Cache for future use (without type info)
            self._schema = {col: "Unknown" for col in columns}
            return columns
        except Exception as e:
            self._logger.debug("LIMIT 0 query failed: %s", e)
            return []

    def execute(self) -> QueryResult:
        """
        Execute the query and return results.

        A pipeline that runs as one SQL query runs ``to_sql()``. One that
        doesn't (it reads a DataFrame, or continues in pandas after its first
        SQL step, so ``to_sql()`` is only that step) runs as ``to_pandas()``
        runs it. Either way the result holds what ``to_pandas()`` returns.

        Returns:
            QueryResult object with data and metadata
        """
        self._logger.debug("=" * 70)
        self._logger.debug("DataStore.execute() called")
        self._logger.debug("=" * 70)

        if not self._runs_as_one_query():
            return QueryResult(data=self.to_pandas(), output_format="Dataframe")

        # Ensure we're connected
        if self._executor is None:
            self._logger.debug("Not connected, establishing connection...")
            self.connect()

        # Generate SQL
        sql = self.to_sql()
        self._logger.debug("Generated SQL for execution")

        try:
            # Rows read from a file keep their file positions, as in to_df();
            # a write runs its statement
            build_result = None if self._has_pending_write() else self._labelled_query()
            if build_result is not None:
                df = self._executor.execute(build_result.sql).to_df()
                return QueryResult(
                    data=_label_source_rows(df, build_result), output_format="Dataframe"
                )
            result = self._executor.execute(sql)
            self._logger.debug("Query executed successfully")
            return result
        except Exception as e:
            self._logger.error("Query execution failed: %s", e)
            friendly_msg = translate_remote_error(e, self._remote_params)
            raise ExecutionError(f"Query execution failed: {friendly_msg}")

    def exec(self) -> QueryResult:
        """
        Execute the query and return results. Alias for execute().

        Returns:
            QueryResult object with data and metadata
        """
        return self.execute()

    def to_df(self):
        """
        Execute all operations and return pandas DataFrame.

        This triggers execution of all lazy operations.

        If the DataStore has been executed (pandas operations applied), returns
        the cached DataFrame. Otherwise, executes the SQL query and lazy operations.

        Returns:
            pandas DataFrame

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> df = ds.select("*").filter(ds.age > 18).to_df()

            >>> # After lazy operations, uses cached result
            >>> ds["new_col"] = ds["age"] * 2
            >>> df2 = ds.to_df()  # Executes SQL + lazy ops
        """
        self._logger.debug("to_df() called - triggering execution")
        return self._execute()

    def to_pandas(self) -> pd.DataFrame:
        """
        Execute all operations and return pandas DataFrame.

        Alias for to_df() to provide API consistency with Polars, Dask, and other
        DataFrame libraries that use to_pandas() for conversion.

        Returns:
            pandas DataFrame

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> df = ds.select("*").filter(ds.age > 18).to_pandas()
        """
        return self.to_df()

    def to_arrow(self, types: str = "native"):
        """
        Execute all operations and return a ``pyarrow.Table``.

        Unlike :meth:`to_df`, this avoids a pandas round-trip whenever the whole
        pipeline pushes down to a single chDB SQL query: chDB emits Arrow
        directly, so the result keeps ClickHouse's *native* Arrow types
        (``UInt64`` -> ``uint64``, ``Decimal`` -> ``decimal128``,
        ``LowCardinality`` -> ``dictionary``, ``Array`` -> ``list``, ...) with no
        numpy materialization.

        Because ``pyarrow.Table`` implements the Arrow PyCapsule interface, the
        returned table (and this DataStore itself, via :meth:`__arrow_c_stream__`)
        can be consumed zero-copy by Polars, DuckDB, pyarrow and pandas 3.x
        (``pd.DataFrame.from_arrow(ds)``) with no per-library glue.

        Args:
            types: ``"native"`` (default) returns ClickHouse-native Arrow types
                for pushed-down queries, falling back to the pandas result for
                pipelines that need pandas-side ops. ``"pandas"`` always routes
                through :meth:`to_df`, so the Arrow dtypes line up exactly with
                ``to_df()`` (pandas-flavored, e.g. ``UInt64`` seen as ``int64``).

        Returns:
            pyarrow.Table

        Note:
            Arrow has no row index, so any index produced by ``to_df()`` (e.g.
            group keys from ``groupby(as_index=True)``) appears as regular
            columns here.

        Example:
            >>> ds = DataStore.from_file("data.parquet")
            >>> tbl = ds.filter(ds.age > 18).to_arrow()
            >>> import polars as pl
            >>> pl.DataFrame(ds)           # zero-copy, no glue code
        """
        import pyarrow as pa

        if types not in ("native", "pandas"):
            raise ValueError(
                f"to_arrow(types=...) must be 'native' or 'pandas', got {types!r}"
            )

        if types == "native":
            table = self._try_native_arrow()
            if table is not None:
                return table

        # Fallback: convert the pandas result. Arrow has no row index, so surface
        # a meaningful index (a named index, or group keys from
        # groupby(as_index=True), or a MultiIndex) as regular columns rather than
        # dropping it — matching the native path and the docstring Note. A plain
        # unnamed RangeIndex carries no data and is left out.
        df = self._execute()
        if df.index.names != [None]:
            df = df.reset_index()
        return pa.Table.from_pandas(df, preserve_index=False)

    def __arrow_c_stream__(self, requested_schema=None):
        """
        Arrow PyCapsule interface — the pandas 3.0 interchange standard.

        Exposes this DataStore as an Arrow C stream so any Arrow consumer
        (Polars, DuckDB, pyarrow, ``pd.DataFrame.from_arrow``) can pull the
        results directly, without depending on this library. Delegates to the
        ``pyarrow.Table`` produced by :meth:`to_arrow`.
        """
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def _try_native_arrow(self):
        """
        Return a ``pyarrow.Table`` produced by a single pushed-down chDB SQL
        query, or ``None`` when the result can't be produced natively (DataFrame
        source, pandas-side ops, or a non-SELECT/DML state) so the caller falls
        back to converting the pandas result.
        """
        # DataFrame-backed stores already hold pandas types; there is no
        # ClickHouse source to read natively, so let the pandas path handle them.
        if self._source_df is not None:
            return None
        if not (self._table_function or self.table_name):
            return None
        if isinstance(self._table_function, PythonTableFunction):
            return None
        # Only plain SELECT queries can be read as Arrow (not writeback/DML).
        if self._has_pending_write():
            return None

        try:
            build_result = self._single_sql_query(row_labels=True)
        except Exception as e:  # planning / SQL-build issue -> fall back to pandas
            self._logger.debug("to_arrow native path unavailable, using pandas: %s", e)
            return None
        if build_result is None:
            return None
        # The rows _execute() reads, in its order
        sql, settings = self._result_query(build_result)
        # Only the wrapping query needs them: the built query has them already
        if settings and build_result.row_label_column is not None:
            sql = f"{sql} SETTINGS {', '.join(settings)}"

        if self._executor is None:
            self.connect()
        self._logger.debug(
            "to_arrow native SQL: %s", sql[:2000] + "..." if len(sql) > 2000 else sql
        )
        # Arrow has no row index, so (unlike to_df) group keys stay as
        # regular columns.
        return self._executor.query_arrow(sql)

    def _single_sql_query(self, row_labels: bool = False) -> Optional[SQLBuildResult]:
        """
        Return the ``SQLBuildResult`` iff the entire pipeline collapses to ONE
        first-segment SQL query against the original source (so the query result
        is the *final* result); return ``None`` otherwise. Mirrors the segment
        planning done in :meth:`_execute`, except that the query result has no
        row labels, so it is not split to keep them. The SQL is a single SELECT
        with at most one SETTINGS clause, so it can also be embedded as a
        subquery. With ``row_labels`` it is the query ``_execute()`` runs, whose
        result rows ``_label_source_rows`` labels. A pending write (INSERT,
        UPDATE, DELETE) is not a SELECT: None.
        """
        from .query_planner import QueryPlanner

        if self._has_pending_write():
            return None

        if (
            row_labels
            and self._is_pristine_sql_source()
            and getattr(self._table_function, "reads_files", False)
        ):
            # A file in file order, as _execute() reads it
            sql = self._append_format_settings(f"SELECT * FROM {self._source_read_sql()}")
            return SQLBuildResult(
                sql=sql,
                has_settings=bool(self._format_settings),
            )
        if not self._lazy_ops and not self._joins:
            # Plain ``SELECT * FROM source`` — fully pushable, no aliases. The
            # flat SQL already carries the format settings.
            return SQLBuildResult(
                sql=self.to_sql(execution_format=True), has_settings=True
            )

        schema = self.schema()
        planner = QueryPlanner()
        exec_plan = planner.plan_segments(
            self._lazy_ops,
            has_sql_source=True,
            schema=schema,
            local_source=False,  # non-Python source (excluded in _try_native_arrow)
            keep_row_labels=False,
        )
        if len(exec_plan.segments) != 1:
            return None
        seg = exec_plan.segments[0]
        if not (seg.is_sql() and seg.is_first_segment and seg.plan is not None):
            return None

        build_result = SQLExecutionEngine(self, row_labels=row_labels).build_sql_from_plan(
            seg.plan, schema
        )
        if not build_result.has_settings:
            build_result.sql = self._append_format_settings(build_result.sql)
            build_result.has_settings = True
        return build_result

    def _labelled_query(self) -> Optional[SQLBuildResult]:
        """
        The query ``_execute()`` runs for this pipeline when it labels the
        rows it reads from a file by their positions there; None when the
        pipeline isn't one SQL query over a file or doesn't relabel its rows.
        """
        if (
            not getattr(self._table_function, "reads_files", False)
            or self._is_pristine_sql_source()
        ):
            return None
        build_result = self._single_sql_query(row_labels=True)
        if build_result is None or not (
            build_result.row_label_column or build_result.row_label_start
        ):
            return None
        return build_result

    def _source_row_labels(self) -> Optional[pd.Index]:
        """
        The row labels of this pipeline's result when they are file
        positions (see ``_labelled_query``), read without materializing the
        rows; None otherwise.
        """
        build_result = self._labelled_query()
        if build_result is None:
            return None
        if self._executor is None:
            self.connect()
        if build_result.row_label_column is None:
            start = build_result.row_label_start
            return pd.RangeIndex(start, start + self.count_rows())
        column = format_identifier(build_result.row_label_column, self.quote_char)
        sql = f"SELECT {column} FROM ({build_result.sql})"
        settings = self._table_function.row_position_query_settings()
        if settings:
            sql = f"{sql} SETTINGS {', '.join(settings)}"
        labels = self._executor.execute(sql).to_df()
        return _label_source_rows(labels, build_result).index

    def _pipeline_sql(self) -> Optional[str]:
        """
        SQL that yields this pipeline's final result, for internal queries
        that wrap it (row counts, schema probes, describe(), sample(), ...).

        It is the query ``_execute()`` runs, so every lazy op is applied in
        order. Return ``None`` when the pipeline does not run as one SQL query
        against a ClickHouse source, or when its result needs post-processing
        (group keys moved to the index); callers then fall back to execution.
        """
        memo = self._meta_memo()
        key = ("pipeline_sql", self._cache_version)
        if key not in memo:
            memo[key] = self._build_pipeline_sql()
        return memo[key]

    def _build_pipeline_sql(self) -> Optional[str]:
        if not (self._table_function or self.table_name):
            return None
        # DataFrame sources rely on query_df's row-order handling in _execute.
        if self._source_df is not None or isinstance(
            self._table_function, PythonTableFunction
        ):
            return None
        if self._is_subquery or self._has_pending_write():
            return None
        try:
            build_result = self._single_sql_query()
        except Exception as e:  # planning / SQL-build issue -> execution
            self._logger.debug("pipeline SQL unavailable: %s", e)
            return None
        if build_result is None or build_result.groupby_agg is not None:
            return None
        return build_result.sql

    def _append_format_settings(self, sql: Optional[str]) -> Optional[str]:
        """Append ``SETTINGS ...`` from ``self._format_settings`` (parity with
        the first SQL segment in :meth:`_execute`)."""
        if sql and self._format_settings:
            settings_parts = []
            for key, value in self._format_settings.items():
                if isinstance(value, str):
                    escaped = value.replace("\\", "\\\\").replace("'", "''")
                    settings_parts.append(f"{key}='{escaped}'")
                else:
                    settings_parts.append(f"{key}={value}")
            sql = f"{sql} SETTINGS {', '.join(settings_parts)}"
        return sql

    def to_dict(self, orient: str = "dict", *, into=dict, index: bool = True):
        """
        Convert the DataFrame to a dictionary.

        The type of the key-value pairs can be customized with the parameters.

        Parameters
        ----------
        orient : str {'dict', 'list', 'series', 'split', 'tight', 'records', 'index'}
            Determines the type of the values of the dictionary.

            - 'dict' (default) : dict like {column -> {index -> value}}
            - 'list' : dict like {column -> [values]}
            - 'series' : dict like {column -> Series(values)}
            - 'split' : dict like
              {'index' -> [index], 'columns' -> [columns], 'data' -> [values]}
            - 'tight' : dict like
              {'index' -> [index], 'columns' -> [columns], 'data' -> [values],
              'index_names' -> [index.names], 'column_names' -> [column.names]}
            - 'records' : list like
              [{column -> value}, ... , {column -> value}]
            - 'index' : dict like {index -> {column -> value}}

        into : class, default dict
            The collections.abc.MutableMapping subclass used for all Mappings
            in the return value.

        index : bool, default True
            Whether to include the index item (and index_names item if `orient`
            is 'tight') in the returned dictionary. Can only be ``False``
            when `orient` is 'split' or 'tight'.

        Returns
        -------
        dict, list or collections.abc.MutableMapping
            Return a collections.abc.MutableMapping object representing the
            DataFrame. The resulting transformation depends on the `orient`
            parameter.

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> records = ds.select("*").filter(ds.age > 18).to_dict(orient='records')
        """
        return self._execute().to_dict(orient=orient, into=into, index=index)

    def _wrap_result_fallback(self, result_df):
        """
        Fallback method to wrap a DataFrame result into a new DataStore.
        This is used when _wrap_result is not available (shouldn't happen normally).

        Args:
            result_df: pandas DataFrame to wrap

        Returns:
            DataStore with the result DataFrame
        """
        # Create a new DataStore and set up lazy op to return this DataFrame
        from .lazy_ops import LazyDataFrameSource

        new_ds = copy(self)
        # Clear SQL state and lazy ops, replace with DataFrame source
        new_ds._select_fields = []
        new_ds._where_condition = None
        new_ds._joins = []
        new_ds._groupby_fields = []
        new_ds._having_condition = None
        new_ds._orderby_fields = []
        new_ds._limit_value = None
        new_ds._offset_value = None
        new_ds._distinct = False
        new_ds._distinct_subset = None
        new_ds._lazy_ops = [LazyDataFrameSource(result_df)]

        # Reset cache state for the new DataStore
        new_ds._cached_result = None
        new_ds._cache_version = 0
        new_ds._cached_at_version = -1
        new_ds._cache_timestamp = None
        new_ds._table_function = None
        new_ds.table_name = None
        return new_ds

    def describe(self, *args, percentiles=None, include=None, exclude=None, **kwargs):
        """
        Describe data - works for both local statistics and remote table schema.

        **For local DataFrames (table mode):**
        Generate descriptive statistics (count, mean, std, min, max, percentiles).

        **For remote connections (connection/database mode):**
        Get remote table schema (columns and types) when database/table args provided.

        Args:
            For local stats:
                percentiles: List of percentiles to include (default: [.25, .5, .75])
                include: Data types to include ('all', None, or list of dtypes)
                exclude: Data types to exclude (None or list of dtypes)
            For remote schema:
                database (str): Database name
                table (str): Table name

        Returns:
            DataStore with descriptive statistics (local) or DataFrame with schema (remote)

        Example (local):
            >>> ds = DataStore.from_file("data.csv")
            >>> stats = ds.describe()

        Example (remote):
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", ...)
            >>> schema = ds.describe("mydb", "users")
        """
        # Check if called with database/table args for remote schema
        if (
            args
            and self._connection_mode in ("connection", "database")
            and self._remote_params
        ):
            database = args[0] if len(args) > 0 else kwargs.get("database")
            table = args[1] if len(args) > 1 else kwargs.get("table")
            return self._remote_describe(database, table)

        # SQL optimization: compute statistics via SQL aggregates (no full data load)
        if include is None and exclude is None and self._can_use_sql_no_load():
            try:
                result = self._sql_describe(percentiles=percentiles)
                if result is not None:
                    return result
            except Exception as e:
                self._logger.info(
                    "describe() SQL optimization failed, falling back to pandas: %s", e
                )

        # Local DataFrame statistics
        df = self._get_df()
        result_df = df.describe(
            percentiles=percentiles, include=include, exclude=exclude
        )

        return self._wrap_result(result_df, "describe()")

    def _sql_describe(self, percentiles=None):
        """Compute describe() statistics via SQL aggregates (no full data load).

        Returns ``None`` when the pipeline does not run as one SQL query.
        """
        subquery_sql = self._pipeline_sql()
        if subquery_sql is None:
            return None
        probe_df = self._probe_schema()
        dtypes = probe_df.dtypes

        # Find numeric columns
        numeric_cols = [
            col
            for col in dtypes.index
            if pd.api.types.is_numeric_dtype(dtypes[col])
        ]

        # Without numeric columns pandas describes the others (count, unique, top, freq), which the pandas path does.
        if not numeric_cols:
            return None

        # Default percentiles (matching pandas behavior)
        if percentiles is None:
            percentiles = [0.25, 0.5, 0.75]
        else:
            percentiles = sorted(set(list(percentiles) + [0.5]))

        # Build SQL with all statistics per numeric column
        select_parts = []
        for col in numeric_cols:
            qcol = format_identifier(col, self.quote_char)
            select_parts.append(f"toFloat64(COUNT({qcol}))")
            select_parts.append(f"toFloat64(avg({qcol}))")
            select_parts.append(f"toFloat64(stddevSamp({qcol}))")
            select_parts.append(f"toFloat64(min({qcol}))")
            for p in percentiles:
                select_parts.append(
                    f"toFloat64(quantileExactInclusive({p})({qcol}))"
                )
            select_parts.append(f"toFloat64(max({qcol}))")

        sql = f"SELECT {', '.join(select_parts)} FROM ({subquery_sql})"
        self._logger.debug("describe() SQL: %s", sql)
        result = self._executor.execute(sql)

        if not result.rows or not result.rows[0]:
            result_df = self._get_df().describe(percentiles=percentiles)
            return self._wrap_result(result_df, "describe()")

        # Build output DataFrame matching pandas describe() format
        row = result.rows[0]
        stat_names = ["count", "mean", "std", "min"]
        for p in percentiles:
            stat_names.append(f"{p * 100:g}%")
        stat_names.append("max")

        n_stats = len(stat_names)
        data = {}
        for col_idx, col in enumerate(numeric_cols):
            offset = col_idx * n_stats
            values = []
            for i in range(n_stats):
                val = row[offset + i]
                values.append(float(val) if val is not None else float("nan"))
            data[col] = values

        result_df = pd.DataFrame(data, index=stat_names)

        return self._wrap_result(result_df, "describe()")

    def desc(self, percentiles=None, include=None, exclude=None):
        """
        Shortcut for describe().
        Generate descriptive statistics of the data.

        Args:
            percentiles: List of percentiles to include (default: [.25, .5, .75])
            include: Data types to include ('all', None, or list of dtypes)
            exclude: Data types to exclude (None or list of dtypes)

        Returns:
            DataStore with descriptive statistics

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> stats = ds.select("*").desc()
        """
        return self.describe(percentiles=percentiles, include=include, exclude=exclude)

    def head(self, n: int = 5):
        """
        Return the first n rows of the query result.

        If n is positive, returns the first n rows using SQL LIMIT.
        If n is negative, returns all rows except the last |n| rows,
        matching pandas behavior.

        This method uses lazy execution - the operation is only executed
        when the result is accessed (e.g., via to_df() or print).

        Args:
            n: Number of rows to return (default: 5).
               If negative, returns all rows except the last |n| rows.

        Returns:
            DataStore with the selected rows (lazy - not yet executed)

        Example:
            >>> ds = DataStore({'a': [1, 2, 3, 4, 5]})
            >>> ds.head(3)   # Returns first 3 rows
            >>> ds.head(-2)  # Returns all except last 2 rows (first 3 rows)
        """
        if n >= 0:
            # Positive n: use SQL LIMIT (lazy)
            return self.limit(n)
        else:
            # Negative n: need to exclude last |n| rows
            result_df = self._get_df().head(n)
            return self._wrap_result(result_df, f"head({n})")

    def tail(self, n: int = 5):
        """
        Return the last n rows of the query result.

        If n is positive, returns the last n rows using SQL OFFSET/LIMIT
        when a SQL source is available (avoids full table download).
        If n is negative, returns all rows except the first |n| rows,
        matching pandas behavior.

        Args:
            n: Number of rows to return (default: 5).
               If negative, returns all rows except the first |n| rows.

        Returns:
            DataStore with the selected rows (lazy for positive n with SQL source)

        Example:
            >>> ds = DataStore({'a': [1, 2, 3, 4, 5]})
            >>> ds.tail(3)   # Returns last 3 rows
            >>> ds.tail(-2)  # Returns all except first 2 rows (last 3 rows)
        """
        if n >= 0 and self._can_use_sql_tail():
            # Positive n with SQL source: use OFFSET/LIMIT optimization
            # Get total count efficiently via SQL COUNT(*)
            total = self.count_rows()
            if total <= n:
                # Fewer rows than requested, return all
                return self.limit(total)
            # Use OFFSET to skip to the last n rows
            return self.offset(total - n).limit(n)

        # Negative n or no SQL source: fall back to pandas
        result_df = self._get_df().tail(n)
        return self._wrap_result(result_df, f"tail({n})")

    def _can_use_sql_tail(self) -> bool:
        """Check if SQL OFFSET/LIMIT optimization can be used for tail().

        Returns True when the DataStore has a SQL source and all pending
        lazy operations can be expressed in SQL (so count_rows() is accurate
        and OFFSET/LIMIT can be pushed to the query).
        """
        has_sql_source = bool(
            self._table_function or self.table_name or self._source_df is not None
        )
        return has_sql_source and self._all_lazy_ops_are_sql_compatible(
            allow_dataframe_source=True
        )

    def _can_use_sql_no_load(self) -> bool:
        """Check if SQL optimization can avoid full data loading.

        Stricter than _can_use_sql_tail: requires an actual SQL table/file
        source (table_function or table_name), NOT just _source_df (which
        means data is already in memory). Used by info/describe/sample to
        avoid downloading data from remote sources.
        """
        has_remote_source = self._table_function is not None or self.table_name is not None
        return has_remote_source and self._all_lazy_ops_are_sql_compatible(
            allow_dataframe_source=True
        )

    def sample(
        self,
        n: int = None,
        frac: float = None,
        replace: bool = False,
        weights=None,
        random_state: int = None,
        axis=None,
        ignore_index: bool = False,
    ):
        """
        Return a random sample of rows from the query result.

        Works correctly with both SQL queries and executed DataFrames.

        Args:
            n: Number of rows to return (mutually exclusive with frac)
            frac: Fraction of rows to return (mutually exclusive with n)
            replace: Allow or disallow sampling with replacement
            weights: Weight values for sampling probability
            random_state: Random seed for reproducibility
            axis: Axis to sample (0 or 'index')
            ignore_index: If True, reset index in result

        Returns:
            DataStore with sampled rows

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> sample_10 = ds.select("*").sample(n=10)
            >>> sample_20_percent = ds.select("*").sample(frac=0.2)
            >>> sample_replace = ds.sample(n=150, replace=True)
        """
        # SQL optimization: ORDER BY rand() LIMIT n (no full data load)
        # Only for simple cases without replace, weights, or random_state
        if (
            not replace
            and weights is None
            and random_state is None
            and self._can_use_sql_no_load()
        ):
            try:
                result = None
                if n is not None:
                    result = self._sql_sample(int(n))
                elif frac is not None and 0 < frac <= 1:
                    total = self.count_rows()
                    actual_n = int(round(total * frac))
                    if actual_n < 1:
                        actual_n = 1
                    result = self._sql_sample(actual_n)
                if result is not None:
                    return result
            except Exception as e:
                self._logger.info(
                    "sample() SQL optimization failed, falling back to pandas: %s", e
                )

        result_df = self._get_df().sample(
            n=n,
            frac=frac,
            replace=replace,
            weights=weights,
            random_state=random_state,
            axis=axis,
            ignore_index=ignore_index,
        )

        sample_desc = f"sample(n={n})" if n is not None else f"sample(frac={frac})"
        return self._wrap_result(result_df, sample_desc)

    def _sql_sample(self, n):
        """Sample n rows using SQL ORDER BY rand() LIMIT n (no full data load).

        Returns ``None`` when the pipeline does not run as one SQL query.
        """
        subquery_sql = self._pipeline_sql()
        if subquery_sql is None:
            return None
        if self._executor is None:
            self.connect()
        sample_sql = f"SELECT * FROM ({subquery_sql}) ORDER BY rand() LIMIT {n}"
        self._logger.debug("sample() SQL: %s", sample_sql)
        result = self._executor.execute(sample_sql)
        result_df = result.to_df()
        return self._wrap_result(result_df, f"sample(n={n})")

    @property
    def shape(self):
        """
        Return the shape (rows, columns).

        Optimized for pristine sources: uses source DataFrame directly or
        SQL COUNT(*) + DESCRIBE, avoiding full data loading.

        Returns:
            Tuple of (rows, columns)

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> rows, cols = ds.select("*").shape
        """
        src = self._get_source_df_if_pristine()
        if src is not None:
            return src.shape
        # SQL-pushdownable pipeline: rows via COUNT(*), columns via .columns
        # (itself probe-or-execute). Both self-correct, so this is valid for any
        # pushdownable pipeline -- a bare filter resolves with no materialization;
        # a column-altering op (projection/rename/...) makes .columns execute,
        # which is still correct. See chdb-lazy-metadata-optimizations.md.
        if self._can_sql_pushdown() and self._cached_result is None:
            return (self.count_rows(), len(self.columns))
        return self._get_df().shape

    @property
    def columns(self):
        """
        Return the column names.

        Optimized for pristine sources: reads from the source DataFrame
        or uses DESCRIBE (no data loading). For complex pipelines,
        falls back to full execution.

        Returns:
            pandas Index of column names

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> cols = ds.select("*").columns
        """
        self._require_table_context("columns")
        src = self._get_source_df_if_pristine()
        if src is not None:
            return src.columns
        if self._is_pristine_sql_source():
            schema = self.schema()
            if schema:
                return pd.Index(schema.keys())
        # When we have computed columns from assign() on a SQL source, derive
        # column names from the schema and the lazy ops without materialization.
        if (
            self._computed_columns
            and (self._table_function is not None or self.table_name is not None)
            and not self._joins
            and self._can_sql_pushdown()
            and self._cached_result is None
            and self._source_df is None
        ):
            try:
                return pd.Index(self._get_current_columns())
            except Exception:
                pass
        # SQL-pushdownable pipeline: probe the output schema with LIMIT 0 instead
        # of materializing the full result. The probe runs the pipeline's
        # execution SQL, so it has the columns execution returns.
        #
        # Remote sources are excluded: _probe_schema() wraps the pipeline in a
        # nested subquery (SELECT * FROM (...) LIMIT 0), which chDB HANGS on for
        # remote() sources -- the same reason count_rows()/count() avoid nested
        # subqueries for remote. Filtered-remote metadata falls back to execution.
        if (
            self._can_sql_pushdown()
            and self._cached_result is None
            and not self._is_remote_source()
        ):
            try:
                probe = self._probe_schema()
                if probe is not None:
                    return pd.Index(probe.columns)
            except Exception:
                pass
        return self._get_df().columns

    @columns.setter
    def columns(self, new_columns):
        """
        Rename all columns by providing a new list of column names.

        This is equivalent to pandas DataFrame.columns setter.
        Internally uses rename() to create a lazy rename operation.

        Args:
            new_columns: List of new column names (must match current column count)

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> ds.columns = ['new_col1', 'new_col2', 'new_col3']

        Raises:
            ValueError: If number of new columns doesn't match current columns
        """
        from .lazy_ops import LazyRenameColumns

        current_columns = list(self.columns)
        new_columns = list(new_columns)

        if len(new_columns) != len(current_columns):
            raise ValueError(
                f"Length mismatch: Expected {len(current_columns)} columns, "
                f"got {len(new_columns)}"
            )

        # Build rename mapping
        rename_mapping = {
            old: new
            for old, new in zip(current_columns, new_columns)
            if old != new  # Only rename if different
        }

        if rename_mapping:
            self._add_lazy_op(LazyRenameColumns(rename_mapping))
            # Invalidate cache since we've added a new operation
            self._cached_result = None
            self._cached_at_version = -1

    def _build_count_subquery(self) -> Optional[str]:
        """Build the SQL of this pipeline's rows for COUNT operations, or
        ``None`` when the pipeline does not run as one SQL query.

        Sorts are dropped (they don't change the row count and are expensive
        on remote servers) unless a LIMIT or OFFSET picks rows by them.
        """
        from copy import copy

        def is_op(op, *op_types):
            return isinstance(op, LazyRelationalOp) and op.op_type in op_types

        count_base = copy(self)
        if not any(is_op(op, "LIMIT", "OFFSET") for op in self._lazy_ops):
            count_base._lazy_ops = [
                op for op in self._lazy_ops if not is_op(op, "ORDER BY")
            ]
        return count_base._pipeline_sql()

    def _meta_memo(self) -> dict:
        """Per-pipeline memo for metadata probes/counts, keyed by _cache_version.

        Entries are pure functions of the pipeline definition, so they stay valid
        until an operation is added (which bumps _cache_version) and are dropped by
        __copy__ so a derived pipeline never inherits its parent's answers. This
        lets repeated and cross-accessor metadata reads on the same lazy frame --
        .shape (count + columns), then .dtypes / len() / .index / .size / .empty --
        reuse one schema probe and one COUNT(*) instead of re-querying the engine.
        """
        memo = self.__dict__.get("_metadata_memo")
        if memo is None:
            memo = {}
            self.__dict__["_metadata_memo"] = memo
        return memo

    def _probe_schema(self, limit: int = 0) -> Optional[pd.DataFrame]:
        """Return a (near-)empty DataFrame with the pipeline's columns and dtypes.

        Executes ``SELECT * FROM (subquery) LIMIT {limit}`` -- lightweight because
        at most ``limit`` rows are transferred.

        ``limit=0`` transfers no rows and is enough to discover column NAMES
        (used by .columns and the aggregate helpers nunique / value_counts /
        describe / memory_usage). ``limit=1`` transfers a single row, which chDB
        needs to materialize string columns as their real pandas dtype -- an
        empty (LIMIT 0) result degrades string columns to ``object`` -- so the
        ``.dtypes`` path uses ``limit=1``.

        The result is memoized per _cache_version. A probe that transferred >=1 row
        carries both correct column names and reliable dtypes, so it also satisfies
        any lower-limit (columns-only) request -- e.g. a prior ``.dtypes`` probe
        serves a later ``.columns`` with no extra query.

        Returns ``None`` when the pipeline does not run as one SQL query
        (see :meth:`_pipeline_sql`).
        """
        memo = self._meta_memo()
        ver = self._cache_version
        cached = memo.get("probe")
        if cached is not None and cached[0] == ver and cached[1] >= limit:
            return cached[2]
        subquery_sql = self._pipeline_sql()
        if subquery_sql is None:
            return None
        if self._executor is None:
            self.connect()
        probe_sql = f"SELECT * FROM ({subquery_sql}) LIMIT {int(limit)}"
        df = self._executor.execute(probe_sql).to_df()
        # Keep the probe with the most rows -- it subsumes smaller-limit requests.
        if cached is None or cached[0] != ver or limit >= cached[1]:
            memo["probe"] = (ver, limit, df)
        return df

    def count(self):
        """
        Count non-null values for each column in the query result.

        This method uses SQL COUNT(column) to efficiently count non-null values
        without executing the entire DataFrame, making it suitable for large
        datasets. The COUNT is pushed down to chDB for optimal performance.

        Returns:
            pandas Series with counts per column

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> counts = ds.select("*").count()
            >>> print(counts['name'])  # Non-null count for 'name' column

        Note:
            For total row count (like SQL COUNT(*)), use count_rows() instead.
            Falls back to DataFrame execution if non-SQL operations are pending.
        """
        if not self._can_sql_pushdown():
            self._logger.debug(
                "count() falling back to execution due to non-SQL operations"
            )
            return self._get_df().count()

        # If LIMIT or OFFSET is applied (e.g., via head() or ds[k:]), execute
        # and count the actual result: the flat COUNT below would over-count
        if self._limit_value is not None or self._offset_value is not None:
            self._logger.debug("count() executing due to LIMIT/OFFSET")
            return self._execute().count()

        # Ensure we're connected
        if self._executor is None:
            self.connect()

        try:
            # Capture SQL state BEFORE accessing self.columns, because the
            # columns property may trigger execution on non-pristine sources,
            # which clears _table_function, _where_condition, and _lazy_ops.
            is_simple = not (
                self._groupby_fields
                or self._having_condition
                or self._distinct
                or self._joins
                or self._distinct_subset
                or self._computed_columns
            )
            table_source = None
            where_sql = ""
            is_remote = self._is_remote_source()

            if is_simple:
                from .sql_executor import (
                    SQLExecutionEngine,
                    extract_clauses_from_ops,
                )

                sql_engine = SQLExecutionEngine(self)
                table_source = sql_engine.get_table_source()
                if table_source:
                    count_ops = [
                        op
                        for op in self._lazy_ops
                        if not (
                            isinstance(op, LazyRelationalOp)
                            and op.op_type == "ORDER BY"
                        )
                    ]
                    clauses = extract_clauses_from_ops(
                        count_ops, self.quote_char
                    )
                    if clauses.where_conditions:
                        combined = clauses.where_conditions[0]
                        for cond in clauses.where_conditions[1:]:
                            combined = combined & cond
                        where_sql = f" WHERE {combined.to_sql(quote_char=self.quote_char)}"
                    elif self._where_condition:
                        where_sql = f" WHERE {self._where_condition.to_sql(quote_char=self.quote_char)}"

            # For non-simple non-remote, capture subquery SQL before columns
            # access might clear state.
            subquery_sql = None
            if not is_simple and not is_remote:
                subquery_sql = self._build_count_subquery()
                if subquery_sql is None:
                    return self._execute().count()

            # Now get column names (may trigger execution on non-pristine
            # sources, clearing SQL state -- but we've already captured it).
            column_names = list(self.columns)
            if not column_names:
                return pd.Series(dtype="int64")

            # Simple case: build flat COUNT (no subquery nesting)
            if is_simple and table_source:
                count_exprs = []
                for col_name in column_names:
                    quoted_col = format_identifier(col_name, self.quote_char)
                    count_exprs.append(f"COUNT({quoted_col})")
                count_select = ", ".join(count_exprs)
                count_sql = (
                    f"SELECT {count_select} FROM {table_source}{where_sql}"
                )
                self._logger.debug("count() executing flat SQL: %s", count_sql)

                result = self._executor.execute(count_sql)
                if result.rows and result.rows[0]:
                    counts = {
                        col: int(val)
                        for col, val in zip(column_names, result.rows[0])
                    }
                    return pd.Series(counts)
                else:
                    return pd.Series(
                        {col: 0 for col in column_names}
                    )

            # Complex case: remote sources cannot use nested subqueries.
            if is_remote:
                self._logger.debug(
                    "count() falling back to _execute() for complex remote query"
                )
                return self._execute().count()

            # Non-remote complex case: subquery wrapping is safe
            if subquery_sql is None:
                subquery_sql = self._build_count_subquery()
            if subquery_sql is None:
                return self._execute().count()
            count_exprs = []
            for col_name in column_names:
                quoted_col = format_identifier(col_name, self.quote_char)
                count_exprs.append(f"COUNT({quoted_col}) AS {quoted_col}")
            count_select = ", ".join(count_exprs)
            count_sql = f"SELECT {count_select} FROM ({subquery_sql})"
            self._logger.debug("count() executing: %s", count_sql)

            result = self._executor.execute(count_sql)
            if result.rows and result.rows[0]:
                counts = {
                    col: int(val)
                    for col, val in zip(column_names, result.rows[0])
                }
                return pd.Series(counts)
            else:
                return pd.Series({col: 0 for col in column_names})

        except Exception as e:
            # Fall back to execution on any error
            self._logger.info(
                "count() falling back to execution due to error: %s", e
            )
            return self._get_df().count()

    def count_rows(self) -> int:
        """
        Count total number of rows using SQL COUNT(*).

        This method efficiently executes COUNT(*) without executing the DataFrame,
        making it suitable for large datasets. Unlike count() which returns per-column
        non-null counts, this returns the total row count.

        If LIMIT is applied (e.g., via head() or limit()), executes the query
        with LIMIT and returns the actual row count.

        Returns:
            int: Total number of rows

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> total = ds.select("*").filter(ds.age > 18).count_rows()
            >>> print(f"Found {total} rows")
            >>> limited = ds.head(10).count_rows()  # Executes with LIMIT, returns actual count

        Note:
            This is more efficient than len() for large datasets as it uses SQL COUNT(*)
            instead of executing the entire DataFrame.
        """
        memo = self._meta_memo()
        memo_key = ("count", self._cache_version)
        if memo_key in memo:
            return memo[memo_key]

        if not self._can_sql_pushdown():
            self._logger.debug(
                "count_rows() falling back to execution due to non-SQL operations"
            )
            return len(self._execute())

        # If LIMIT or OFFSET is applied, execute and return the actual count.
        # The flat and subquery COUNT paths below both drop LIMIT/OFFSET (see
        # _build_count_subquery, which clears _limit_value/_offset_value), so an
        # offset-only pipeline (e.g. ds[k:]) would over-count by the offset.
        # Fall back to execution for a correct post-offset count.
        if self._limit_value is not None or self._offset_value is not None:
            self._logger.debug("count_rows() executing due to LIMIT/OFFSET")
            return len(self._execute())

        # Ensure we're connected
        if self._executor is None:
            self.connect()

        # Simple case (no GROUP BY, HAVING, DISTINCT, JOINs, computed columns):
        # Build a flat SELECT count() query to avoid subquery nesting,
        # which hangs on remote() table functions in chDB.
        # Computed columns (from assign()) are excluded because WHERE may
        # reference them, but they don't exist in the raw source.
        is_simple = not (
            self._groupby_fields
            or self._having_condition
            or self._distinct
            or self._joins
            or self._distinct_subset
            or self._computed_columns
        )
        if is_simple:
            from .sql_executor import SQLExecutionEngine, extract_clauses_from_ops

            sql_engine = SQLExecutionEngine(self)
            table_source = sql_engine.get_table_source()
            if table_source:
                count_ops = [
                    op
                    for op in self._lazy_ops
                    if not (
                        isinstance(op, LazyRelationalOp)
                        and op.op_type == "ORDER BY"
                    )
                ]
                clauses = extract_clauses_from_ops(count_ops, self.quote_char)

                where_sql = ""
                if clauses.where_conditions:
                    combined = clauses.where_conditions[0]
                    for cond in clauses.where_conditions[1:]:
                        combined = combined & cond
                    where_sql = (
                        f" WHERE {combined.to_sql(quote_char=self.quote_char)}"
                    )
                elif self._where_condition:
                    where_sql = f" WHERE {self._where_condition.to_sql(quote_char=self.quote_char)}"

                count_sql = f"SELECT count() FROM {table_source}{where_sql}"
                self._logger.debug(
                    "count_rows() executing flat SQL: %s", count_sql
                )
                result = self._executor.execute(count_sql)
                total = int(result.rows[0][0]) if result.rows else 0
                memo[memo_key] = total
                return total

        # Complex case (GROUP BY / HAVING / DISTINCT / JOINs / computed columns):
        # Remote sources cannot use nested subqueries (hangs in chDB),
        # so fall back to full execution which generates flat SQL.
        if self._is_remote_source():
            self._logger.debug(
                "count_rows() falling back to _execute() for complex remote query"
            )
            return len(self._execute())

        # Non-remote complex case: subquery wrapping is safe
        subquery_sql = self._build_count_subquery()
        if subquery_sql is None:
            return len(self._execute())
        count_sql = f"SELECT COUNT(*) FROM ({subquery_sql})"
        self._logger.debug("count_rows() executing SQL: %s", count_sql)
        result = self._executor.execute(count_sql)

        total = int(result.rows[0][0]) if result.rows else 0
        memo[memo_key] = total
        return total

    def info(
        self, verbose=None, buf=None, max_cols=None, memory_usage=None, show_counts=None
    ):
        """
        Print concise summary of the query result.

        Works correctly with both SQL queries and executed DataFrames.
        Optimized for SQL sources: uses metadata queries (schema, COUNT)
        instead of loading all data.

        Args:
            verbose: Whether to print full summary
            buf: Buffer to write to
            max_cols: Maximum number of columns to show
            memory_usage: Whether to show memory usage
            show_counts: Whether to show non-null counts

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> ds.select("*").info()
        """
        # SQL optimization: avoid full data loading
        if self._can_use_sql_no_load():
            try:
                return self._sql_info(
                    verbose=verbose,
                    buf=buf,
                    max_cols=max_cols,
                    memory_usage=memory_usage,
                    show_counts=show_counts,
                )
            except Exception as e:
                self._logger.info(
                    "info() SQL optimization failed, falling back to pandas: %s", e
                )

        return self._get_df().info(
            verbose=verbose,
            buf=buf,
            max_cols=max_cols,
            memory_usage=memory_usage,
            show_counts=show_counts,
        )

    def _sql_info(
        self, verbose=None, buf=None, max_cols=None, memory_usage=None, show_counts=None
    ):
        """Generate info() output using SQL metadata queries (no full data load)."""
        import sys
        import io as _io

        if self._executor is None:
            self.connect()

        # Lightweight metadata queries
        row_count = self.count_rows()

        # Get dtypes and column names via optimized properties
        # (uses DESCRIBE or direct LIMIT 0 on the source, avoiding
        # nested subquery which can hang on remote tables)
        dtypes = self.dtypes
        col_names = list(self.columns)
        n_cols = len(col_names)

        # Get non-null counts via SQL COUNT(col)
        show_counts_flag = show_counts if show_counts is not None else True
        non_null_counts = {}
        if show_counts_flag:
            counts_series = self.count()
            non_null_counts = {
                col: int(counts_series.get(col, 0)) for col in col_names
            }

        # Build output matching pandas info() format
        lines = []
        lines.append("<class 'pandas.core.frame.DataFrame'>")
        if row_count > 0:
            lines.append(f"RangeIndex: {row_count} entries, 0 to {row_count - 1}")
        else:
            lines.append("RangeIndex: 0 entries")
        lines.append(f"Data columns (total {n_cols} columns):")

        show_verbose = verbose if verbose is not None else (
            n_cols <= (max_cols if max_cols else 100)
        )

        if show_verbose and n_cols > 0:
            # Calculate column widths for formatting
            idx_width = max(len(str(n_cols - 1)), 1)
            name_width = max((len(str(col)) for col in col_names), default=6)
            name_width = max(name_width, 6)
            count_width = max(
                len(f"{non_null_counts.get(col, row_count)} non-null")
                for col in col_names
            ) if non_null_counts else 14

            header = (
                f" {'#':>{idx_width}}   {'Column':<{name_width}}  "
                f"{'Non-Null Count':<{count_width}}  Dtype  "
            )
            lines.append(header)
            lines.append(
                f" {'-' * idx_width}  {'-' * name_width}  "
                f"{'-' * count_width}  -----  "
            )

            for i, col in enumerate(col_names):
                nn_count = non_null_counts.get(col, row_count)
                dtype_str = str(dtypes[col])
                count_str = f"{nn_count} non-null"
                lines.append(
                    f" {i:>{idx_width}}   {str(col):<{name_width}}  "
                    f"{count_str:<{count_width}}  {dtype_str}"
                )

        # Dtypes summary
        dtype_counts = dtypes.value_counts()
        dtype_parts = []
        for dtype_name in sorted(dtype_counts.index, key=str):
            dtype_parts.append(f"{dtype_name}({dtype_counts[dtype_name]})")
        lines.append(f"dtypes: {', '.join(dtype_parts)}")

        if memory_usage is not False:
            lines.append("memory usage: not available for SQL source")

        output_str = "\n".join(lines) + "\n"
        if buf is not None:
            buf.write(output_str)
        else:
            sys.stdout.write(output_str)

        return None

    def create_table(
        self,
        schema: Dict[str, str],
        engine: str = "Memory",
        drop_if_exists: bool = False,
    ) -> "DataStore":
        """
        Create a table in chdb.

        Args:
            schema: Dictionary of column_name -> column_type
            engine: ClickHouse table engine (default: Memory for in-memory)
            drop_if_exists: If True, drop the table first if it exists (useful for tests)

        Example:
            >>> ds = DataStore(table="users")
            >>> ds.connect()
            >>> ds.create_table({"id": "UInt64", "name": "String", "age": "UInt8"})

        Returns:
            self for chaining
        """
        if not self.table_name:
            raise ValueError("Table name required to create table")

        if self._executor is None:
            self.connect()

        # Drop table first if requested
        if drop_if_exists:
            drop_sql = f"DROP TABLE IF EXISTS {format_identifier(self.table_name, self.quote_char)}"
            self._executor.execute(drop_sql)

        # Build CREATE TABLE statement
        columns = ", ".join(
            [
                f"{format_identifier(name, self.quote_char)} {dtype}"
                for name, dtype in schema.items()
            ]
        )

        table_ident = format_identifier(self.table_name, self.quote_char)
        sql = f"CREATE TABLE IF NOT EXISTS {table_ident} ({columns}) ENGINE = {engine}"

        self._executor.execute(sql)
        self._schema = schema

        # The table's shape just changed under any cached metadata; invalidate so
        # count_rows()/columns/shape re-query rather than reuse a pre-create memo.
        self._invalidate_cache()

        return self

    def insert(
        self,
        loc_or_data=None,
        column=None,
        value=None,
        allow_duplicates=False,
        **columns,
    ) -> None:
        """
        Insert column or rows into the DataStore.

        This method supports two modes:

        1. Pandas-compatible mode (insert column at position):
           >>> ds.insert(loc, column, value, allow_duplicates=False)
           Args:
               loc: Insertion index for the new column
               column: Label of the inserted column
               value: Scalar, Series, or array-like
               allow_duplicates: Allow duplicate column names
           Returns: None (modifies DataStore in place, like pandas)

        2. SQL row insertion mode (insert rows into table):
           >>> ds.insert([{"id": 1, "name": "Alice"}])
           >>> ds.insert(id=1, name="Alice")
           Args:
               data: List of dictionaries with column_name -> value
               **columns: Alternative way to specify columns (for single row)
           Returns: self for chaining

        The mode is auto-detected based on the first argument type:
        - int -> pandas mode
        - list/dict/None with kwargs -> SQL mode
        """
        # Detect pandas mode: first arg is int (loc parameter)
        if isinstance(loc_or_data, int):
            # Pandas-compatible column insertion (inplace operation like pandas)
            loc = loc_or_data
            if column is None:
                raise TypeError("insert() missing required argument: 'column'")
            if value is None:
                raise TypeError("insert() missing required argument: 'value'")

            # Execute any pending lazy operations first
            df = self._get_df().copy()
            df.insert(loc, column, value, allow_duplicates=allow_duplicates)

            # Update internal state to reflect the new column (inplace modification)
            from .lazy_ops import LazyDataFrameSource

            self._source_df = df
            self._cached_result = df
            self._cache_valid = True
            # Add LazyDataFrameSource so count_rows() knows to use execution
            self._lazy_ops = [LazyDataFrameSource(df)]
            self._computed_columns = set()
            # Schema changed (a column was added) -- drop stale metadata probes.
            self._metadata_memo = {}
            # Handle duplicate column names - use iloc for unique column access
            self._schema = {}
            for i, col in enumerate(df.columns):
                col_data = df.iloc[:, i]
                self._schema[col] = str(col_data.dtype)

            # Return None to match pandas behavior
            return None

        # SQL row insertion mode
        data = loc_or_data
        if not self.table_name:
            raise ValueError("Table name required to insert data")

        # Handle single row via keyword arguments
        if columns and not data:
            data = [columns]

        if not data:
            return self

        if self._executor is None:
            self.connect()

        # Get column names from first row
        col_names = list(data[0].keys())
        columns_sql = ", ".join(
            [format_identifier(col, self.quote_char) for col in col_names]
        )

        # Build values
        values_list = []
        for row in data:
            values = [self._format_insert_value(row.get(col), self.quote_char) for col in col_names]
            values_list.append(f"({', '.join(values)})")

        values_sql = ", ".join(values_list)
        sql = f"INSERT INTO {format_identifier(self.table_name, self.quote_char)} ({columns_sql}) VALUES {values_sql}"

        self._executor.execute(sql)

        # Row count (and any materialized result) is now stale -- drop cached
        # metadata so a subsequent count_rows()/shape/len re-queries the engine.
        self._invalidate_cache()

        return self

    def close(self):
        """
        Close the connection and reset global state.

        This method closes:
        1. The DataStore's own executor and connection
        2. The global executor (to ensure clean state for next DataStore)
        """
        if self._executor:
            self._executor.close()
            self._executor = None
        if self._connection:
            self._connection.close()
            self._connection = None

        # Also reset the global executor to ensure clean state
        # This prevents state leakage between different DataStore instances
        from .executor import reset_executor

        reset_executor()

    # ========== INSERT/UPDATE/DELETE Query Building ==========

    @immutable
    def insert_into(self, *columns: str) -> "DataStore":
        """
        Start building an INSERT query (ClickHouse style).

        Args:
            *columns: Column names to insert into

        Example:
            >>> ds.insert_into('id', 'name', 'age').values(1, 'Alice', 25)
            >>> ds.insert_into('id', 'name').select_from(other_ds.select('id', 'name'))

        Returns:
            DataStore with INSERT query state
        """
        self._insert_columns = list(columns)

    @immutable
    def insert_values(self, *rows) -> "DataStore":
        """
        Add VALUES clause to INSERT query.

        Args:
            *rows: Each row can be a tuple/list or individual values

        Example:
            >>> ds.insert_into('id', 'name').insert_values((1, 'Alice'), (2, 'Bob'))
            >>> ds.insert_into('id', 'name').insert_values(1, 'Alice').insert_values(2, 'Bob')

        Returns:
            DataStore for chaining
        """
        if not self._insert_columns:
            raise QueryError("Must call insert_into() before insert_values()")

        # Handle different input formats
        if len(rows) == 1 and isinstance(rows[0], (list, tuple)):
            # Single row as tuple: values((1, 'Alice'))
            self._insert_values.append(list(rows[0]))
        elif len(rows) > 1 and all(isinstance(r, (list, tuple)) for r in rows):
            # Multiple rows: values((1, 'Alice'), (2, 'Bob'))
            for row in rows:
                self._insert_values.append(list(row))
        else:
            # Individual values: insert_values(1, 'Alice')
            self._insert_values.append(list(rows))

    @immutable
    def select_from(self, subquery: "DataStore") -> "DataStore":
        """
        Add SELECT subquery to INSERT query (INSERT INTO ... SELECT ...).

        Args:
            subquery: DataStore representing the SELECT query

        Example:
            >>> ds.insert_into('id', 'name').select_from(
            ...     other_ds.select('user_id', 'user_name').filter(other_ds.active == True)
            ... )

        Returns:
            DataStore for chaining
        """
        if not self._insert_columns:
            raise QueryError("Must call insert_into() before select_from()")

        self._insert_select = subquery

    @immutable
    def update_set(self, **fields) -> "DataStore":
        """
        Build an UPDATE query (ClickHouse style: ALTER TABLE ... UPDATE ...).

        Args:
            **fields: Field-value pairs to update

        Example:
            >>> ds.update_set(age=26, city='NYC').filter(ds.id == 1)
            >>> # Generates: ALTER TABLE table UPDATE age=26, city='NYC' WHERE id=1

        Returns:
            DataStore for chaining
        """
        for field_name, value in fields.items():
            self._update_fields.append((field_name, value))

    @immutable
    def delete_rows(self) -> "DataStore":
        """
        Build a DELETE query (ClickHouse style: ALTER TABLE ... DELETE).

        Example:
            >>> ds.delete_rows().filter(ds.age < 18)
            >>> # Generates: ALTER TABLE table DELETE WHERE age < 18

        Returns:
            DataStore for chaining
        """
        self._delete_flag = True

    # ========== Writeback Methods ==========

    def _run_chdb_query(self, sql: str, output_format: str = "DataFrame", df=None):
        """
        Run a one-shot chdb query, reusing the persistent chdb Connection if
        this DataStore has already established one (avoids the connect/close
        overhead chdb.query() incurs on every call).

        Falls back to chdb.query() when no Connection exists, to avoid
        triggering Connection.connect() (which would freeze global
        chdb_settings) just for a single remote DDL/metadata query.

        Returns the same object types as chdb.query() — for DataFrame format
        a pandas DataFrame, otherwise a chdb result object.

        Args:
            df: DataFrame referenced by a ``Python(df)`` table function in
                ``sql``. chDB resolves ``Python(df)`` by scanning the calling
                stack for a local named ``df``; accepting it here binds it in
                the very frame that calls ``query()`` so resolution is explicit
                and robust, rather than relying on ``df`` living several frames
                up the call chain (mirrors connection.py ``_execute_df_query``).
                Leave ``None`` when ``sql`` doesn't reference ``Python(df)``.
        """
        # `df` is deliberately a local of this frame: chDB's Python(df) table
        # function looks it up here, where query() is actually invoked.
        conn_obj = getattr(self._connection, "_conn", None) if self._connection else None
        if conn_obj is not None:
            return conn_obj.query(sql, output_format)
        import chdb

        return chdb.query(sql, output_format)

    def _execute_remote_ddl(self, sql: str) -> str:
        """
        Execute DDL/DML on the remote ClickHouse server via remote(query=...).

        Uses chdb's remote() table function with the query= parameter to send
        arbitrary SQL (including DDL) over the native TCP protocol.

        Args:
            sql: SQL statement to execute on the remote server

        Returns:
            Execution status from the server

        Raises:
            ExecutionError: If the DDL execution fails
        """
        self._require_connection_params()

        # Take host/user/password from the adapter (not raw _remote_params) so
        # ClickHouse-Cloud / port / secure normalization is applied consistently
        # with the rest of this file (e.g. _check_remote_table_exists). The
        # adapter's ClickHouse escaper escapes each interpolated value for safe
        # embedding inside a single-quoted literal (doubles ' and escapes \) —
        # the surrounding quotes are added below — so neither a quote nor a
        # backslash, in a connection param or in the embedded query, can break
        # out of its literal or inject SQL.
        adapter = self._get_adapter()
        esc = adapter._escape_sql_string
        func = adapter.get_table_function_name()
        host = esc(adapter.host)
        user = esc(adapter.user)
        password = esc(adapter.password)
        escaped_sql = esc(sql)

        remote_sql = (
            f"SELECT * FROM {func}('{host}', "
            f"query = '{escaped_sql}', "
            f"'{user}', '{password}')"
        )

        import chdb

        try:
            result = self._run_chdb_query(remote_sql, "TabSeparated")
            if hasattr(result, "has_error") and result.has_error():
                raise ExecutionError(
                    f"Remote DDL execution failed:\n{result.error_message()}\nSQL: {sql}"
                )
            return result.bytes().decode("utf-8") if result else ""
        except (RuntimeError, chdb.ChdbError) as e:
            # Normalize both the module-level chdb.query() path (raises
            # RuntimeError) and the persistent-connection path (raises
            # chdb.ChdbError, which is NOT a RuntimeError subclass) into a
            # consistent ExecutionError so callers / tests get one error type.
            raise ExecutionError(
                f"Remote DDL execution failed:\n{e}\nSQL: {sql}"
            ) from e

    def _get_remote_view_sql(self) -> str:
        """
        Generate SELECT SQL suitable for execution ON the remote server.

        Replaces remote()/remoteSecure() table function calls with direct
        database.table references for the primary table and all JOINed tables,
        so the SQL can be used in VIEW/MV definitions or
        CREATE TABLE ... AS SELECT on the remote server.

        Returns:
            SQL string with direct table references
        """
        q = self.quote_char
        # Pick the SELECT form that reproduces _execute() for this pipeline
        # (execution_format for lazy-op ordering / projections / LazyGroupByAgg,
        # flat SQL for LazySQLQuery agg) — see _canonical_writeback_sql.
        sql = self._canonical_writeback_sql()

        def _fold(sql: str, tf, alias: str) -> str:
            tf_sql = tf.to_sql(quote_char=q)
            database = tf.params.get("database", "default")
            table = tf.params.get("table")
            direct_ref = (
                f"{format_identifier(database, q)}.{format_identifier(table, q)}"
            )
            # Aliased form (flat SQL, and execution SQL when joins force an
            # alias): "remote(...) AS alias" → "db.tbl" (alias redundant once
            # folded to a real table reference).
            sql = sql.replace(
                f"{tf_sql} AS {format_identifier(alias, q)}", direct_ref
            )
            # Bare form: execution SQL renders the table function without an
            # alias when there are no joins (and inside subqueries), so also
            # fold any remaining bare "remote(...)" → "db.tbl".
            sql = sql.replace(tf_sql, direct_ref)
            return sql

        if self._table_function:
            sql = _fold(sql, self._table_function, self._get_table_alias())

        for other_ds, _, _ in self._joins:
            if isinstance(other_ds, DataStore) and other_ds._table_function:
                sql = _fold(sql, other_ds._table_function, other_ds._get_table_alias())

        return sql

    def _build_view_select_sql(self, kind: str = "VIEW") -> str:
        """Build the SELECT body for a (materialized) VIEW definition.

        A VIEW stores its SQL text on the target server, so the pipeline must
        run as one SQL query — pandas-only ops (apply/UDF/local file/
        Python(df)) and plans the executor splits into several stages cannot
        be persisted into a server-side definition.

        SELECT form mirrors the writeback path:
          - same_server (target == source server): fold ``remote(source,...)``
            into direct ``db.tbl`` references so the view reads its source
            tables locally on the same server.
          - cross-server: keep ``remote(source,...)`` so each query against
            the view pulls source data over the target server's own native
            connection.
        """
        if not self._is_fully_sql_pushable():
            raise QueryError(
                f"Cannot create {kind}: the pipeline does not run as a single "
                "SQL query (it contains pandas-only operations such as "
                "apply / UDF / local file, or steps that execute in separate "
                "stages, e.g. operations applied after ds.sql(...)), so it "
                "cannot be expressed as a server-side SQL definition. "
                "Materialize the data first via "
                "to_clickhouse(), then create a view on the resulting table."
            )
        target_host = self._remote_params["host"]
        same_server = self._is_all_same_remote_server(target_host)
        return self._writeback_select_sql(same_server)

    def _flat_sql_renders_pipeline(self) -> bool:
        """
        Whether the flat ``_generate_select_sql()`` renders the lazy ops, so
        ``to_sql()`` shows it: no lazy ops, or only ops the query builder
        records in the flat state (select, filter, sort, limit, offset,
        distinct), with at most one select, that the planner runs in one SQL
        layer, so the flat clauses are the plan's. Anything else is rendered
        from the plan: column assignments, a filter recorded only as an op
        (``loc[cond]``), a second select (the flat state adds its fields to
        the first select's, the plan selects from the first select's
        output), or an op the plan runs on an earlier op's result (a filter
        after a limit).
        """
        from .lazy_ops import LazyDistinct
        from .query_planner import QueryPlanner

        ops = self._lazy_ops
        if not ops:
            return True
        recorded = {
            "SELECT": bool(self._select_fields) or self._select_star,
            "WHERE": self._where_condition is not None,
            "ORDER BY": bool(self._orderby_fields),
            "LIMIT": self._limit_value is not None,
            "OFFSET": self._offset_value is not None,
        }
        conditions = []
        selects = 0
        for op in ops:
            if isinstance(op, LazyDistinct) and self._distinct:
                continue
            if not (isinstance(op, LazyRelationalOp) and recorded.get(op.op_type)):
                return False
            if op.op_type == "WHERE":
                conditions.append(op.condition)
            elif op.op_type == "SELECT":
                selects += 1
        if selects > 1:
            return False
        if conditions:
            folded = conditions[0]
            for condition in conditions[1:]:
                folded = folded & condition
            q = self.quote_char
            if folded.to_sql(quote_char=q) != self._where_condition.to_sql(quote_char=q):
                return False
        return len(QueryPlanner()._build_layers(list(ops))) <= 1

    def _canonical_writeback_sql(self) -> str:
        """``remote(source, ...)``-form SELECT that reproduces ``_execute()``,
        used as the cross-server writeback body, the base for
        ``_get_remote_view_sql`` (same-server, before folding to ``db.tbl``),
        and the ``DESCRIBE`` target for schema inference — so all writeback SQL
        derives from one place and can't drift on lazy-op handling.

        Only valid for pipelines ``_is_fully_sql_pushable`` accepts: the SQL is
        the single query ``_execute()`` would run, from the same plan that
        check inspected."""
        build_result = self._single_sql_query()
        if build_result is None:
            raise ExecutionError(
                "Internal error: server-side writeback SQL requested for a "
                "pipeline that does not run as a single SQL query."
            )
        return build_result.sql

    def _writeback_select_sql(self, same_server: bool) -> str:
        """The SELECT body used for every server-side writeback path
        (``CREATE ... AS SELECT``, ``INSERT ... SELECT``, VIEW / MV
        definitions). Centralized so the writeback callers can't drift apart
        on which SQL form they emit.

        - ``same_server``: fold ``remote(source, ...)`` into direct ``db.tbl``
          references so the SELECT reads its source tables locally on the
          target server.
        - cross-server: keep ``remote(source, ...)`` so the target server
          pulls source data over its own native connection.
        """
        return (
            self._get_remote_view_sql()
            if same_server
            else self._canonical_writeback_sql()
        )

    def _parse_target_name(self, name: str) -> tuple:
        """
        Parse a target name into (database, table).

        Supports "database.table" format. If no database is specified, falls
        back to the source table function's database, then to the DataStore's
        default database (set via ``from_clickhouse(..., database=...)`` or
        ``use(...)``). Raises ``QueryError`` if none of those resolve a
        database.

        Args:
            name: Target name, e.g. "mydb.mytable" or "mytable"

        Returns:
            (database, table) tuple

        Raises:
            QueryError: If ``name`` has no database and none can be inferred.
        """
        if "." in name:
            parts = name.split(".", 1)
            return parts[0], parts[1]
        tf_params = self._table_function.params if self._table_function else {}
        database = tf_params.get("database") or self._default_database
        if not database:
            raise QueryError(
                f"Cannot resolve database for target '{name}'. "
                f"Use 'database.table' format or ensure the DataStore "
                f"has a default database configured."
            )
        return database, name

    def _check_remote_table_exists(self, database: str, table: str) -> bool:
        """
        Check if a table exists on the remote ClickHouse server.

        Uses a ``remote('host', 'system', 'tables', ...)`` lookup rather than
        the native ``EXISTS TABLE`` statement, because chDB's
        ``remote(query=...)`` table function is DDL-style — it returns a
        per-replica status row (``<n>\\t<host>\\tOK``) regardless of what the
        wrapped query selects, so ``EXISTS TABLE``'s actual ``0/1`` answer
        is unreachable through that path.

        Args:
            database: Database name
            table: Table name

        Returns:
            True if the table (or view, materialized view, dictionary) exists
        """
        adapter = self._get_adapter()
        func = adapter.get_table_function_name()
        host = adapter._escape_sql_string(adapter.host)
        user = adapter._escape_sql_string(adapter.user)
        password = adapter._escape_sql_string(adapter.password)
        db = adapter._escape_sql_string(database)
        tbl = adapter._escape_sql_string(table)

        sql = (
            f"SELECT count() AS cnt FROM "
            f"{func}('{host}', 'system', 'tables', '{user}', '{password}') "
            f"WHERE database = '{db}' AND name = '{tbl}'"
        )
        result = self._run_chdb_query(sql, "DataFrame")
        return int(result.iloc[0, 0]) > 0

    def _get_remote_table_schema(self, database: str, table: str) -> Dict[str, str]:
        """
        Get the schema of a remote table as {column_name: column_type}.

        Args:
            database: Database name
            table: Table name

        Returns:
            Dict mapping column names to ClickHouse type strings
        """
        adapter = self._get_adapter()
        func = adapter.get_table_function_name()
        host = adapter._escape_sql_string(adapter.host)
        user = adapter._escape_sql_string(adapter.user)
        password = adapter._escape_sql_string(adapter.password)
        db = adapter._escape_sql_string(database)
        tbl = adapter._escape_sql_string(table)

        sql = (
            f"SELECT name, type FROM {func}('{host}', 'system', 'columns', "
            f"'{user}', '{password}') "
            f"WHERE database = '{db}' AND table = '{tbl}' ORDER BY position"
        )

        result = self._run_chdb_query(sql, "DataFrame")
        return dict(zip(result["name"], result["type"]))

    def _get_all_source_tables(self) -> set:
        """
        Recursively collect all (database, table) pairs this DataStore's SQL
        pipeline depends on.

        Includes the primary source table and any tables from SQL JOINs,
        traversing nested JOINs (e.g., A JOIN (B JOIN C)) to capture all levels.
        LazyJoin/LazyUnion tables (in _lazy_ops) are not collected here because
        their data is read inside _execute().
        """
        tables: set = set()
        if self._table_function:
            tables.update(getattr(self._table_function, "source_tables", ()))
            db = self._table_function.params.get("database", "default")
            tbl = self._table_function.params.get("table")
            if tbl:
                tables.add((db, tbl))
        for other_ds, _, _ in self._joins:
            if hasattr(other_ds, "_get_all_source_tables"):
                tables.update(other_ds._get_all_source_tables())
            elif hasattr(other_ds, "_table_function") and other_ds._table_function:
                db = other_ds._table_function.params.get("database", "default")
                tbl = other_ds._table_function.params.get("table")
                if tbl:
                    tables.add((db, tbl))
        return tables

    def _is_same_remote_table(self, database: str, table: str) -> bool:
        """
        Check if the target database.table overlaps with any of this DataStore's
        source tables. Used to detect write-back-to-source scenarios.
        """
        return (database, table) in self._get_all_source_tables()

    def _is_all_same_remote_server(self, target_host: str) -> bool:
        """
        Check if all source tables (primary + JOINs) reside on the same
        remote ClickHouse server as the target.

        When True + fully_sql, the entire pipeline can execute on the remote
        server without any data passing through local chDB.
        """
        if not target_host:
            return False

        if not self._table_function:
            return False
        src_host = self._table_function.params.get("host", "")
        if src_host != target_host:
            return False

        for other_ds, _, _ in self._joins:
            if hasattr(other_ds, "_table_function") and other_ds._table_function:
                join_host = other_ds._table_function.params.get("host", "")
                if join_host != target_host:
                    return False
            else:
                return False
        return True

    def _describe_query_schema(self, select_sql: str, df=None) -> Dict[str, str]:
        """
        Use DESCRIBE to get the exact ClickHouse types for a SELECT query.

        Unlike LIMIT 0 which relies on the database to implicitly infer types
        during CREATE TABLE ... AS SELECT, this uses DESCRIBE to get precise
        column names, types, and nullability from the query compiler without
        executing the query.

        Args:
            select_sql: A SELECT SQL string (may contain remote() table functions)
            df: DataFrame to keep in scope when ``select_sql`` references a
                ``Python(df)`` table function (passed through to
                ``_run_chdb_query``); ``None`` for remote()-based SELECTs.

        Returns:
            OrderedDict mapping column names to ClickHouse type strings
        """
        from collections import OrderedDict

        describe_sql = f"DESCRIBE ({select_sql})"
        result = self._run_chdb_query(describe_sql, "DataFrame", df=df)
        return OrderedDict(zip(result["name"], result["type"]))

    def _is_fully_sql_pushable(self) -> bool:
        """
        Check if this DataStore's entire pipeline can be executed as a single
        server-side SQL statement via INSERT INTO ... SELECT ... FROM remote().

        Decided by the same segmented plan ``_execute()`` runs (via
        ``_single_sql_query``): the pipeline is pushable only when it collapses
        to ONE SQL segment against the original source. Accepting each op on
        its own is not enough — ops after a ``ds.sql(...)`` run in a later
        segment on the intermediate result, and no single SELECT reproduces
        such a plan.

        Local sources (``from_df`` / ``Python(df)`` table functions) are never
        pushable: the target server cannot read this process's DataFrame.

        Returns:
            True if the pipeline can run as a single server-side SQL
        """
        if not (self._table_function or self.table_name):
            return False

        if self._source_df is not None or isinstance(
            self._table_function, PythonTableFunction
        ):
            return False

        if not self._lazy_ops:
            return True

        return self._single_sql_query() is not None

    def _materialize_for_writeback(
        self,
        index: bool,
        index_label: Optional[Union[str, List[str]]],
    ) -> "pd.DataFrame":
        """``_execute()`` then index-normalize in one shot. Centralized so
        every writeback caller treats the materialized DataFrame the same
        way (and the ``Optional[DataFrame]`` from ``_execute`` is unwrapped
        in exactly one place)."""
        df = self._execute()
        if df is None:
            # Not an assert: must hold under `python -O` too, where asserts
            # are stripped and this would otherwise surface as a cryptic
            # AttributeError deeper in the writeback path.
            raise ExecutionError(
                "_execute() returned no data during writeback materialization"
            )
        return self._normalize_index_for_insert(df, index, index_label)

    def _normalize_index_for_insert(
        self,
        df: "pd.DataFrame",
        index: bool,
        index_label: Optional[Union[str, List[str]]],
    ) -> "pd.DataFrame":
        """Apply ``index`` / ``index_label`` semantics to ``df`` once, so the
        same flattened DataFrame can drive schema inference (``DESCRIBE
        Python(df)`` in ``_create_target_table`` / ``_apply_schema_evolution``)
        and the actual ``INSERT ... FROM Python(df)`` later. If we only did
        this in ``_insert_dataframe_to_remote``, CREATE TABLE would see N
        columns and the INSERT would push N+1 → ``NUMBER_OF_COLUMNS_DOESNT_MATCH``.

        - ``index=False`` (default): drop the index entirely; mirrors the
          ``index=False`` behavior of ``DataFrame.to_sql`` / ``to_csv``.
        - ``index=True``: surface index levels as regular columns. Names
          follow pandas' own ``reset_index()`` defaults (``"index"`` for an
          unnamed single Index, ``"level_0"`` / ``"level_1"`` / ... for an
          unnamed MultiIndex), so ``index_label`` can rename them.

        MultiIndex columns (``agg({'v': ['sum', 'max']})``) are flattened to
        ``v_sum`` / ``v_max``, the names the aggregation has in SQL.
        """
        if index:
            original_index_names = list(df.index.names)
            df = df.reset_index()
            if index_label is not None:
                labels = (
                    [index_label] if isinstance(index_label, str)
                    else list(index_label)
                )
                # Match pandas' to_sql: index_label must name every index
                # level. zip() would otherwise silently truncate, leaving the
                # index columns partially renamed with no error.
                if len(labels) != len(original_index_names):
                    raise ValueError(
                        f"index_label has {len(labels)} name(s) but the index "
                        f"has {len(original_index_names)} level(s); they must match."
                    )
                # reset_index() inserts the index levels as the first columns
                columns = list(df.columns)
                for position, label in enumerate(labels):
                    columns[position] = (
                        (label,) + ("",) * (df.columns.nlevels - 1)
                        if isinstance(df.columns, pd.MultiIndex)
                        else label
                    )
                df.columns = (
                    pd.MultiIndex.from_tuples(columns)
                    if isinstance(df.columns, pd.MultiIndex)
                    else columns
                )
            df = self._flatten_column_index(df)
        else:
            # Drop a non-default index quietly — chDB's Python() adapter
            # ignores the index but downstream column counts must agree
            # with what DESCRIBE Python(df) reports above.
            df = self._flatten_column_index(df.reset_index(drop=True))
        return df

    @staticmethod
    def _flatten_column_index(df: "pd.DataFrame") -> "pd.DataFrame":
        """Join MultiIndex column levels with ``_``, skipping empty levels."""
        from .exceptions import DataStoreError

        if not isinstance(df.columns, pd.MultiIndex):
            return df
        names = ["_".join(str(level) for level in col if level != "") for col in df.columns]
        clashes = sorted({name for name in names if names.count(name) > 1})
        if clashes:
            raise DataStoreError(
                "Cannot write MultiIndex columns: their flattened names "
                f"(levels joined with '_') collide: {clashes}. Rename the "
                "columns before writing."
            )
        df = df.copy(deep=False)
        df.columns = names
        return df

    def _insert_dataframe_to_remote(
        self,
        df: "pd.DataFrame",
        database: str,
        table: str,
    ) -> None:
        """
        Insert a local pandas DataFrame into a remote ClickHouse table.

        Index handling must already have been applied by
        ``_normalize_index_for_insert`` so the DataFrame's columns match the
        target table 1:1.
        """
        target_tf = self._build_remote_table_function_sql(database, table)
        insert_sql = f"INSERT INTO TABLE FUNCTION {target_tf} SELECT * FROM Python(df)"
        # INSERT returns no rows — request a tabular format (like
        # _execute_remote_ddl) rather than the default DataFrame, which would
        # incur a pointless empty-DataFrame conversion. Pass df so chDB's
        # Python(df) resolves it in the query() frame.
        self._run_chdb_query(insert_sql, "TabSeparated", df=df)

    def _build_remote_table_function_sql(self, database: str, table: str) -> str:
        """
        Build a remote()/remoteSecure() table function call for a target table.

        Args:
            database: Target database name
            table: Target table name

        Returns:
            SQL string like remote('host', 'db', 'table', 'user', 'pass')
        """
        adapter = self._get_adapter()
        return adapter.build_table_function(database, table)

    def to_clickhouse(
        self,
        name: str,
        if_exists: str = "fail",
        index: bool = False,
        index_label: Optional[Union[str, List[str]]] = None,
        engine: str = "MergeTree()",
        order_by: Optional[Union[str, List[str]]] = None,
        partition_by: Optional[str] = None,
        enable_schema_evolution: bool = False,
        host: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        secure: bool = False,
    ) -> None:
        """
        Write DataStore data to a remote ClickHouse table.

        Execution paths (in priority order):
        1. **Pure remote** — fully SQL-pushable + all sources on the same
           server as the target → the SELECT references the source tables
           directly (db.tbl) and the whole statement runs on the target
           server; no data passes through local chDB.
        2. **Cross-server SQL** — fully SQL-pushable but sources live on a
           different server from the target → the CREATE/INSERT still runs on
           the target server (via _execute_remote_ddl), and its SELECT keeps
           remote(source, ...) so the target pulls source rows over its own
           native connection (source → target, one hop). chDB only ships the
           statement; rows do not round-trip through it.
        3. **DataFrame upload** — pipeline contains Pandas-only ops or does
           not run as a single SQL query, OR the DataStore wraps a pure
           in-memory DataFrame (``DataStore(df)`` or
           ``DataStore.from_df`` / ``from_dataframe``) → _execute() locally,
           then upload via the Python() table function. For a pure-DataFrame
           source an explicit ``host`` is required (there is no source server
           to default to); pass
           ``host``/``user``/``password`` (and ``secure=True`` for ClickHouse
           Cloud, or use a ``host:9440`` / ``*.clickhouse.cloud`` host which
           auto-enables TLS).

        For ``if_exists="replace"`` with the pure-remote path,
        ``CREATE OR REPLACE TABLE … AS SELECT`` is used for atomic
        replacement (no data-loss window). The DataFrame-upload path loads an
        existing target's replacement into a staging table and swaps it in
        with ``EXCHANGE TABLES``.

        Args:
            name: Target table name. Supports "database.table" format.
            if_exists: Behavior when table exists:
                - "fail": Raise error
                - "replace": For SQL-pushable pipelines (same- or
                  cross-server), atomic CREATE OR REPLACE TABLE ... AS SELECT
                  (no data-loss window). For Pandas-only pipelines (DataFrame
                  upload), an existing target is replaced atomically by
                  uploading into a staging table and running EXCHANGE TABLES,
                  which needs the target database to use the Atomic engine
                  (the ClickHouse default); a missing target is created and
                  then filled.
                - "append": INSERT into existing table
            index: Whether to write the DataFrame index as a column
            index_label: Column name(s) for the index
            engine: ClickHouse table engine (default: "MergeTree()")
            order_by: ORDER BY columns for MergeTree-family engines. Optional —
                when omitted it defaults to ``ORDER BY tuple()`` (no ordering
                key), so a key is recommended but not required.
            partition_by: PARTITION BY expression
            enable_schema_evolution: Auto-adapt column differences (append only)
            host: Target ClickHouse host:port. Defaults to source server.
                Required when this DataStore wraps a pure in-memory DataFrame
                (no source server to default to).
            user: Target server user. Defaults to source connection user.
            password: Target server password. Defaults to source connection password.
            secure: Use encrypted connection to target server.

        Raises:
            ValueError: If if_exists is not one of "fail"/"replace"/"append".
            DataStoreError: If this DataStore wraps a pure in-memory DataFrame
                and no explicit ``host`` is given.
            QueryError: For the DataFrame-upload path with if_exists="replace"
                when EXCHANGE TABLES fails on the existing target (for example
                in a non-Atomic database). The target is left unchanged.
            ExecutionError: If a remote DDL/INSERT fails — including the
                if_exists="fail" case, where the target already existing is
                surfaced by ClickHouse rejecting CREATE TABLE (no library-side
                pre-check), wrapped as ExecutionError.
        """
        if if_exists not in ("fail", "replace", "append"):
            raise ValueError(
                f"Invalid if_exists='{if_exists}'. "
                f"Must be one of: 'fail', 'replace', 'append'"
            )

        # A DataStore wrapping a pure in-memory DataFrame has no source server
        # of its own, so writeback must be told where to go via an explicit
        # target. Both ways of wrapping a frame qualify: the DataStore(df)
        # constructor (source_type == "dataframe") and the from_df /
        # from_dataframe factories (default source_type, frame stashed in
        # _source_df). A pandas-only op on a *ClickHouse-sourced* store also
        # caches its result into _source_df, but that store keeps its source
        # host — so gate on "has no source host" to tell "local frame, no
        # server" apart from "remote source, locally materialized" (the latter
        # must keep defaulting its target to the source server, not error for a
        # missing host). When a target is given we route through the normal
        # DataFrame-upload path (such a pipeline is never SQL-pushable, so
        # _to_clickhouse_impl materializes locally and uploads via the
        # Python(df) table function); the only server involved is the
        # ClickHouse target, so the source is treated as ClickHouse for
        # guard/adapter selection. This is scoped to to_clickhouse on purpose —
        # create_view / create_materialized_view / save() need a server-side
        # SQL source a local df cannot provide, and non-ClickHouse sources
        # (mysql/postgresql) remain rejected by _require_clickhouse_for_writeback.
        wraps_local_df = (
            (self.source_type or "").lower() == "dataframe"
            or getattr(self, "_source_df", None) is not None
        )
        writing_local_df = wraps_local_df and not self._remote_params.get("host")
        if writing_local_df and not host:
            # `not host` (rather than `is None`) so an empty/blank host string
            # gets the clear message here instead of a generic "no connection
            # info" failure deeper in the upload path.
            from .exceptions import DataStoreError

            raise DataStoreError(
                "Writing an in-memory DataFrame to ClickHouse needs an explicit "
                "target server: to_clickhouse(name, host=..., user=..., "
                "password=...). A pure DataFrame DataStore has no source server "
                "to default to."
            )

        with self._target_server_context(
            host, user, password, secure,
            as_clickhouse_target=writing_local_df,
        ):
            self._to_clickhouse_impl(
                name=name,
                if_exists=if_exists,
                index=index,
                index_label=index_label,
                engine=engine,
                order_by=order_by,
                partition_by=partition_by,
                enable_schema_evolution=enable_schema_evolution,
            )

    def _to_clickhouse_impl(
        self,
        name: str,
        if_exists: str,
        index: bool,
        index_label: Optional[Union[str, List[str]]],
        engine: str,
        order_by: Optional[Union[str, List[str]]],
        partition_by: Optional[str],
        enable_schema_evolution: bool,
    ) -> None:
        """Core implementation of to_clickhouse, assumes _remote_params
        already points to the target server."""

        self._require_connection_params()
        self._require_clickhouse_for_writeback()

        database, table_name = self._parse_target_name(name)

        q = self.quote_char
        target_ref = (
            f"{format_identifier(database, q)}.{format_identifier(table_name, q)}"
        )

        # ---- classify execution path ----
        fully_sql = self._is_fully_sql_pushable()
        target_host = self._remote_params["host"]
        same_server = fully_sql and self._is_all_same_remote_server(target_host)

        engine_clause = self._build_engine_clause(
            engine, order_by, partition_by, q,
        )

        # ==================================================================
        # REPLACE
        # ==================================================================
        if if_exists == "replace":
            if fully_sql:
                # Atomic CREATE OR REPLACE TABLE ... AS SELECT runs entirely
                # on the target server — no data-loss window, no local data
                # transit.
                # - same_server: SELECT references source tables directly
                #   (db.tbl), executed locally on that server.
                # - cross-server: SELECT keeps the remote(source, ...) table
                #   function, so the target server pulls source data itself
                #   over its own native connection; chDB only ships the DDL.
                select_sql = self._writeback_select_sql(same_server)
                ddl = (
                    f"CREATE OR REPLACE TABLE {target_ref} "
                    f"{engine_clause} AS {select_sql}"
                )
                self._execute_remote_ddl(ddl)
            else:
                # Pipeline that isn't one SQL query (always cross-server here,
                # since same_server implies fully_sql). Data must round-trip
                # through local chDB, so an existing target is replaced by
                # loading a staging table and swapping it in.
                table_exists = self._check_remote_table_exists(database, table_name)
                local_df = self._materialize_for_writeback(index, index_label)
                if table_exists:
                    self._replace_via_staging_table(
                        local_df, database, table_name, target_ref,
                        engine_clause, q,
                    )
                else:
                    self._create_target_table(
                        local_df, target_ref, engine_clause, q,
                    )
                    self._do_insert(
                        False, local_df, database, table_name,
                        target_ref, same_server,
                    )
            return

        # ==================================================================
        # APPEND
        # ==================================================================
        if if_exists == "append":
            table_exists = self._check_remote_table_exists(database, table_name)

            # Materialize once if the pipeline isn't fully SQL-pushable, then
            # share the same df with schema evolution, CREATE TABLE and INSERT.
            local_df = (
                self._materialize_for_writeback(index, index_label)
                if not fully_sql else None
            )

            if enable_schema_evolution and table_exists:
                self._apply_schema_evolution(
                    local_df, database, table_name, target_ref, q,
                )

            if not table_exists:
                self._create_target_table(
                    local_df, target_ref, engine_clause, q,
                )

            self._do_insert(
                fully_sql, local_df, database, table_name,
                target_ref, same_server,
            )
            return

        # ==================================================================
        # FAIL (default)
        # ==================================================================
        local_df = (
            self._materialize_for_writeback(index, index_label)
            if not fully_sql else None
        )
        self._create_target_table(
            local_df, target_ref, engine_clause, q,
        )
        self._do_insert(
            fully_sql, local_df, database, table_name,
            target_ref, same_server,
        )

    # ---- internal helpers for to_clickhouse ----

    def _replace_via_staging_table(
        self,
        local_df: "pd.DataFrame",
        database: str,
        table_name: str,
        target_ref: str,
        engine_clause: str,
        q: str,
    ) -> None:
        """Atomically replace an existing remote table with ``local_df``.

        The DataFrame upload cannot use CREATE OR REPLACE TABLE ... AS SELECT,
        so do what the server does for that statement: load the rows into a
        staging table in the target database, swap it with the target via
        ``EXCHANGE TABLES`` (needs the Atomic database engine, the ClickHouse
        default), then drop the staging table, which now holds the old rows.
        If anything fails before the swap, the target is left unchanged.
        """
        import uuid

        staging = f"_tmp_replace_{uuid.uuid4().hex}"
        staging_ref = (
            f"{format_identifier(database, q)}.{format_identifier(staging, q)}"
        )
        try:
            self._create_target_table(local_df, staging_ref, engine_clause, q)
            self._insert_dataframe_to_remote(local_df, database, staging)
            try:
                self._execute_remote_ddl(
                    f"EXCHANGE TABLES {target_ref} AND {staging_ref}"
                )
            except ExecutionError as e:
                raise QueryError(
                    f"Cannot atomically replace '{database}.{table_name}': "
                    f"EXCHANGE TABLES failed (it needs a database with the "
                    f"Atomic engine). Drop the target table manually first, "
                    f"or pick a different target name.\n{e}"
                ) from e
        finally:
            # Best effort: a failed cleanup must not mask the original error
            # or turn a completed swap into a failure.
            try:
                self._execute_remote_ddl(f"DROP TABLE IF EXISTS {staging_ref}")
            except ExecutionError as e:
                self._logger.warning(
                    "Could not drop staging table %s: %s", staging_ref, e,
                )

    def _create_target_table(
        self,
        df: Optional["pd.DataFrame"],
        target_ref: str,
        engine_clause: str,
        q: str,
    ) -> None:
        """CREATE TABLE on the remote server with schema inferred from the pipeline.

        Both branches delegate type inference to chDB's query analyzer so the
        resulting CREATE TABLE column types match exactly what the subsequent
        INSERT will produce — no manual pandas-dtype → ClickHouse-type mapping,
        no schema drift between CREATE and INSERT.

        - ``df is not None``: pipeline contained Pandas-only ops, the
          DataFrame has already been materialized. Use ``DESCRIBE Python(df)``
          — chDB resolves ``df`` via stack-frame lookup (see
          ``PythonTableCache::findQueryableObj``) and its PandasDataFrame
          adapter (the same one INSERT uses) dictates the schema.
        - ``df is None``: pipeline is fully SQL-pushable. Use
          ``DESCRIBE (<select_sql>)`` so the remote server reports the precise
          output types of the query (Decimal scale, LowCardinality, Nullable,
          Array, etc.) without executing it.
        """
        if df is not None:
            schema = self._describe_query_schema("SELECT * FROM Python(df)", df=df)
        else:
            schema = self._describe_query_schema(self._canonical_writeback_sql())

        col_defs = ", ".join(
            f"{format_identifier(c, q)} {t}" for c, t in schema.items()
        )

        create_ddl = f"CREATE TABLE {target_ref} ({col_defs}) {engine_clause}"
        self._execute_remote_ddl(create_ddl)

    def _do_insert(
        self,
        fully_sql: bool,
        local_df: Optional["pd.DataFrame"],
        database: str,
        table_name: str,
        target_ref: str,
        same_server: bool,
    ) -> None:
        """Insert data into the (already existing) target table.

        Mirrors the REPLACE branch: when the pipeline is SQL-pushable, the
        INSERT runs entirely on the target server via native TCP — chDB only
        ships the statement, data never round-trips through it.

        - same_server: SELECT references source tables directly (``db.tbl``);
          pure server-local INSERT...SELECT, zero network hops for the data.
        - cross-server: SELECT keeps ``remote(source, ...)`` so the target
          server pulls source data over its own native connection
          (source → target, one hop). This avoids the previous
          ``INSERT INTO TABLE FUNCTION remote(target) ... FROM remote(source)``
          form, which routed every row through local chDB (two hops).
        - non-SQL pipeline: pandas-only ops force local materialization, then
          upload via the Python() table function. ``local_df`` must already
          have its index normalized via ``_normalize_index_for_insert`` so it
          matches the schema CREATE TABLE / ALTER TABLE saw.
        """
        if fully_sql:
            select_sql = self._writeback_select_sql(same_server)
            self._execute_remote_ddl(f"INSERT INTO {target_ref} {select_sql}")
        else:
            if local_df is None:
                # Internal invariant: a non-SQL pipeline must have materialized
                # local_df before reaching the insert. Use a real exception, not
                # assert (stripped under `python -O`), to fail deterministically.
                raise ExecutionError(
                    "Internal error: DataFrame-upload writeback reached the "
                    "insert step without a materialized DataFrame."
                )
            self._insert_dataframe_to_remote(local_df, database, table_name)

    def _apply_schema_evolution(
        self,
        df: Optional["pd.DataFrame"],
        database: str,
        table_name: str,
        target_ref: str,
        q: str,
    ) -> None:
        """ALTER TABLE ADD COLUMN for columns the pipeline will write but the
        target table is missing.

        Compares the *pipeline output* schema (what INSERT will actually
        produce) against the target table — not the source table's schema.
        Projections, renames, joins, computed columns and aggregations are
        therefore all honored.

        Schema inference shares the exact same path as ``_create_target_table``
        so CREATE / ALTER / INSERT never disagree on types:
          - ``df is not None``: pipeline already materialized →
            ``DESCRIBE Python(df)`` (df name resolved via chDB stack-frame
            lookup, hence the parameter must be named ``df``).
          - ``df is None``: fully SQL-pushable → ``DESCRIBE (<select_sql>)``
            asks chDB's analyzer for the precise output types.

        New columns keep the pipeline's exact type. Rows already in the target
        get ClickHouse's per-type zero value (0 / "" / [] / 1970-01-01 / ...);
        no Nullable wrapping is added, so downstream queries don't have to
        unwrap Optional columns.
        """
        target_schema = self._get_remote_table_schema(database, table_name)
        if df is not None:
            output_schema = self._describe_query_schema("SELECT * FROM Python(df)", df=df)
        else:
            output_schema = self._describe_query_schema(self._canonical_writeback_sql())

        for col_name, col_type in output_schema.items():
            if col_name in target_schema:
                continue
            alter_sql = (
                f"ALTER TABLE {target_ref} "
                f"ADD COLUMN IF NOT EXISTS "
                f"{format_identifier(col_name, q)} {col_type}"
            )
            self._execute_remote_ddl(alter_sql)

    def create_view(
        self,
        name: str,
        replace: bool = True,
        host: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        secure: bool = False,
    ) -> None:
        """
        Create a VIEW on the remote ClickHouse server from this DataStore's query.

        The VIEW saves the query definition; data is computed on read.

        Security note: for a *cross-server* source, the stored view definition
        contains a ``remote('host', 'db', 'tbl', 'user', 'password')`` call, so
        the source credentials are persisted in the view's SQL text and are
        readable via ``SHOW CREATE``, ``system.tables`` and the query log. Use a
        least-privilege / read-only source user, or a named collection, when the
        view crosses servers. (Same-server views fold the source to ``db.tbl``
        and embed no credentials.)

        Args:
            name: View name. Supports "database.view_name" format.
            replace: If True, uses CREATE OR REPLACE VIEW
            host: Target ClickHouse host:port. Defaults to source server.
            user: Target server user.
            password: Target server password.
            secure: Use encrypted connection to target server.

        Raises:
            ExecutionError: If the DDL execution fails
        """
        with self._target_server_context(host, user, password, secure):
            self._require_connection_params()
            self._require_clickhouse_for_writeback()

            database, view_name = self._parse_target_name(name)
            q = self.quote_char
            view_ref = (
                f"{format_identifier(database, q)}.{format_identifier(view_name, q)}"
            )

            view_sql = self._build_view_select_sql()

            or_replace = "OR REPLACE " if replace else ""
            ddl = f"CREATE {or_replace}VIEW {view_ref} AS {view_sql}"

            self._execute_remote_ddl(ddl)

    def create_materialized_view(
        self,
        name: str,
        to: str,
        engine: str = "MergeTree()",
        order_by: Optional[Union[str, List[str]]] = None,
        partition_by: Optional[str] = None,
        populate: bool = False,
        if_target_exists: str = "fail",
        host: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        secure: bool = False,
    ) -> None:
        """
        Create a MATERIALIZED VIEW on the remote ClickHouse server, backed by
        a *separate* physical target table (``CREATE MV ... TO target``).

        Why TO form (and only TO form):
          - data and trigger are decoupled — DROPping the MV never destroys
            data;
          - target table can be ALTERed / TTLed / OPTIMIZEd independently;
          - multiple MVs can fan-in to the same target;
          - once ClickHouse ships ``CREATE OR REPLACE MATERIALIZED VIEW``
            (PR #100539, not yet released), the trigger swap will be atomic
            without touching ``target``.

        Replacing an existing MV is intentionally **not** supported here. As
        of current ClickHouse releases:
          - ``CREATE OR REPLACE MATERIALIZED VIEW`` is not yet implemented
            (and historically gets silently misparsed as a plain VIEW —
            dangerous);
          - emulating it with ``DROP VIEW + CREATE`` opens a window in which
            source INSERTs are dropped on the floor (no trigger active).
        Drop the old MV explicitly when you really want to swap it; we'll
        re-enable replace semantics once the upstream PR lands.

        The target table is auto-created on first use. Schema is inferred
        from the pipeline output via ``DESCRIBE (<select>)`` so types are
        guaranteed consistent with the SELECT — same machinery as
        ``to_clickhouse``.

        Args:
            name: Materialized view (trigger) name. Supports
                ``"database.mv_name"`` format. Must not already exist.
            to: Physical target table name. Supports ``"database.table"``
                format. Required — see ``if_target_exists`` for handling
                of an existing target.
            engine: Storage engine for the target table when auto-created.
                Defaults to ``"MergeTree()"`` to match ``to_clickhouse`` and
                avoid surprising the common case (filter / project / simple
                groupby). For pre-aggregated MVs use
                ``"AggregatingMergeTree()"`` together with ``-State``
                aggregate functions in the SELECT.
            order_by: ORDER BY columns for the target (MergeTree family).
            partition_by: PARTITION BY expression for the target.
            populate: If True, backfill existing source rows by issuing
                ``INSERT INTO target SELECT ...`` after the trigger is
                installed. Note: emulates ClickHouse's ``POPULATE`` keyword
                (which is incompatible with ``TO``); rows inserted into the
                source during the backfill window may be processed twice or
                missed — backfill large tables only when the source is
                quiescent, or backfill manually with a deterministic
                watermark.
            if_target_exists: How to handle a pre-existing target table:
                - ``"fail"`` (default): raise ``QueryError``;
                - ``"append"``: reuse the existing target (fan-in pattern,
                  multiple MVs writing into one table). The library does
                  not validate schema compatibility — that's on you.
            host: Target ClickHouse host:port. Defaults to source server.
            user, password, secure: Target server credentials.

        Raises:
            ValueError: If ``if_target_exists`` is invalid.
            QueryError: If pipeline isn't fully SQL-pushable, if ``fail``
                was requested for a pre-existing target, or if the MV
                already exists.
            ExecutionError: If a DDL execution fails on the remote server.
        """
        if if_target_exists not in ("fail", "append"):
            raise ValueError(
                f"if_target_exists must be 'fail' or 'append', "
                f"got '{if_target_exists}'"
            )

        with self._target_server_context(host, user, password, secure):
            self._require_connection_params()
            self._require_clickhouse_for_writeback()

            mv_db, mv_name = self._parse_target_name(name)
            target_db, target_table = self._parse_target_name(to)
            q = self.quote_char
            mv_ref = (
                f"{format_identifier(mv_db, q)}.{format_identifier(mv_name, q)}"
            )
            target_ref = (
                f"{format_identifier(target_db, q)}."
                f"{format_identifier(target_table, q)}"
            )

            select_sql = self._build_view_select_sql("MATERIALIZED VIEW")

            # ---- mv trigger: must not already exist ----
            # We deliberately don't offer a `replace` mode — see method
            # docstring for why. Check first so we fail before creating the
            # target table (otherwise a retry would hit the
            # `if_target_exists` check and require append).
            if self._check_remote_table_exists(mv_db, mv_name):
                raise QueryError(
                    f"Materialized view '{mv_db}.{mv_name}' already exists. "
                    f"Drop it explicitly before recreating — atomic replace "
                    f"is not yet supported by ClickHouse for materialized "
                    f"views (see PR ClickHouse/ClickHouse#100539)."
                )

            # ---- target table: create or reuse ----
            if self._check_remote_table_exists(target_db, target_table):
                if if_target_exists == "fail":
                    raise QueryError(
                        f"Target table '{target_db}.{target_table}' already "
                        f"exists. Use if_target_exists='append' to fan in to "
                        f"the existing table, or pick a different target."
                    )
            else:
                engine_clause = self._build_engine_clause(
                    engine, order_by, partition_by, q,
                )
                self._create_target_table(
                    None, target_ref, engine_clause, q,
                )

            ddl = (
                f"CREATE MATERIALIZED VIEW {mv_ref} TO {target_ref} "
                f"AS {select_sql}"
            )
            self._execute_remote_ddl(ddl)

            # ---- optional backfill (POPULATE-equivalent for TO form) ----
            if populate:
                # ClickHouse rejects POPULATE together with TO, so we emulate
                # it: trigger is already installed (catches new writes), now
                # push existing source rows into the target. Same caveat as
                # native POPULATE — concurrent writes during this window may
                # be double-counted or missed.
                self._execute_remote_ddl(
                    f"INSERT INTO {target_ref} {select_sql}"
                )

    def _build_engine_clause(
        self,
        engine: str,
        order_by: Optional[Union[str, List[str]]],
        partition_by: Optional[str],
        q: str,
    ) -> str:
        """Build the ``ENGINE = ... ORDER BY (...) PARTITION BY ... SETTINGS ...``
        clause used by both ``to_clickhouse`` and ``create_materialized_view``
        so the two stay in lock-step on engine semantics.

        For MergeTree-family engines we always emit ``SETTINGS
        allow_nullable_key = 1`` because schema inference goes through
        ``DESCRIBE`` (of either ``remote()`` or ``Python(df)``), which
        conservatively wraps column types in ``Nullable(...)``. Without this
        setting, any ORDER BY referencing such a column is rejected with
        ``ILLEGAL_COLUMN``. The setting is a no-op for non-nullable columns
        and never alters write semantics, so it's safe to enable
        unconditionally.
        """
        if order_by is None:
            order_by_clause = "tuple()"
        elif isinstance(order_by, list):
            order_by_clause = ", ".join(
                format_identifier(c, q) for c in order_by
            )
        else:
            order_by_clause = order_by

        is_mergetree = "MergeTree" in engine
        parts = [f"ENGINE = {engine}"]
        if is_mergetree:
            parts.append(f"ORDER BY ({order_by_clause})")
        if partition_by:
            parts.append(f"PARTITION BY ({partition_by})")
        if is_mergetree:
            parts.append("SETTINGS allow_nullable_key = 1")
        return " ".join(parts)

    def save(
        self,
        name: str,
        type: str = "table",
        if_exists: str = "fail",
        to: Optional[str] = None,
    ) -> None:
        """
        Unified writeback entry point (writes to the source server).

        Saves the DataStore's data or query definition to a remote ClickHouse
        target. Delegates to specialized methods based on the type parameter.

        To write to a *different* server, use ``to_clickhouse()``,
        ``create_view()``, or ``create_materialized_view()`` directly
        with explicit ``host``/``user``/``password`` arguments.

        Args:
            name: Target name. Supports "database.name" format. For
                ``type="materialized_view"`` this is the MV trigger name;
                the physical target table is given by ``to``.
            type: Target type:
                - "table": Permanent table (default)
                - "view": VIEW (saves query definition, computed on read)
                - "materialized_view": Materialized view in TO form;
                  ``to`` is required.
            if_exists: Behavior when target exists:
                - For "table": "fail" | "replace" | "append"
                - For "view": "fail" | "replace"
                - For "materialized_view": "fail" only — atomic MV replace
                  is not yet supported by ClickHouse (see
                  ``create_materialized_view``). The target table is reused if
                  present; for finer control over it, call
                  ``create_materialized_view`` directly.
            to: Required for ``type="materialized_view"`` — the physical
                target table backing the MV. Ignored for other types.

        Raises:
            ValueError: If type or if_exists is invalid, or if ``to`` is
                missing for materialized views.
            QueryError: For materialized-view validation (e.g. the MV already
                exists), and for the DataFrame-upload "replace" path when the
                target exists.
            ExecutionError: For the table/view paths, an existing target with
                if_exists="fail" surfaces as a remote CREATE failure wrapped as
                ExecutionError (not QueryError).
        """
        if type not in ("table", "view", "materialized_view"):
            raise ValueError(
                f"Invalid type='{type}'. Must be one of: 'table', 'view', 'materialized_view'"
            )

        if type == "table":
            self.to_clickhouse(
                name=name,
                if_exists=if_exists,
                enable_schema_evolution=(if_exists == "append"),
            )
        elif type == "view":
            if if_exists not in ("fail", "replace"):
                raise ValueError(
                    f"Views only support if_exists='fail' or 'replace', got '{if_exists}'"
                )
            self.create_view(name=name, replace=(if_exists == "replace"))
        elif type == "materialized_view":
            if if_exists != "fail":
                raise ValueError(
                    f"Materialized views currently only support "
                    f"if_exists='fail' (got '{if_exists}'). Atomic replace "
                    f"is not yet supported by ClickHouse for MVs — see "
                    f"create_materialized_view docstring for details. "
                    f"Drop the MV explicitly if you want to recreate it."
                )
            if to is None:
                raise ValueError(
                    "save(type='materialized_view', ...) requires `to=` "
                    "(the physical target table). Materialized views are "
                    "always created in TO form so data and trigger can be "
                    "managed independently."
                )
            # The target table is assumed to be either fresh (auto-create)
            # or shared (fan-in via append). For a stricter "fail if target
            # exists" check, call create_materialized_view directly.
            self.create_materialized_view(
                name=name,
                to=to,
                if_target_exists="append",
            )

    # ========== Query Building Methods ==========

    @immutable
    def select(self, *fields: Union[str, Expression]) -> "DataStore":
        """
        Select specific columns.

        If DataStore is executed (pandas operations applied), selects columns
        from cached DataFrame. Otherwise, builds SQL SELECT clause.

        Args:
            *fields: Column names (strings) or Expression objects

        Example:
            >>> ds.select("name", "age")
            >>> ds.select(ds.name, ds.age + 1)
            >>> ds.select("*", ds.name.str.upper().as_("name_upper"))  # All columns + computed
        """
        from .column_expr import ColumnExpr
        from .expressions import projection_name
        from .functions import Function

        # Check if any field is a SQL expression (Function, Expression, ColumnExpr with expression)
        has_sql_expr = any(
            isinstance(f, (Function, Expression))
            or (
                isinstance(f, ColumnExpr)
                and isinstance(f._expr, (Function, Expression))
            )
            for f in fields
            if not isinstance(f, str)
        )

        if has_sql_expr:
            # Ensure we have a SQL source (create PythonTableFunction if needed)
            self._ensure_sql_source()

        # Track operation
        field_names = ", ".join([str(f) for f in fields]) if fields else "*"

        # Build SQL SELECT (lazy)
        self._track_operation("sql", f"SELECT {field_names}", {"lazy": True})

        # Record in lazy ops for correct execution order in explain()
        # Store fields for DataFrame execution; SQL consumers read the
        # expression of a ColumnExpr field
        op_fields = [
            f._expr if isinstance(f, ColumnExpr) and f._expr is not None else f
            for f in fields
        ]
        hidden = self._hidden_select_aliases(op_fields)
        if hidden:
            # In one SELECT a column's name refers to the field aliased to it,
            # so a field that reads a column another field's alias replaces is
            # computed under a hidden name first and renamed in a second SELECT.
            first = [
                f.with_attrs(alias=hidden[i]) if i in hidden else f
                for i, f in enumerate(op_fields)
            ]
            second = [
                Field(hidden[i], alias=projection_name(f)) if i in hidden
                else projection_name(f)
                for i, f in enumerate(op_fields)
            ]
            for step in (first, second):
                self._add_lazy_op(
                    LazyRelationalOp(
                        "SELECT", ", ".join(str(f) for f in step), fields=step
                    )
                )
        else:
            self._add_lazy_op(
                LazyRelationalOp("SELECT", field_names, fields=op_fields)
            )

        named_here = set()
        for field in fields:
            if isinstance(field, str):
                # Special case: "*" means SELECT * (all existing columns)
                if field == "*":
                    self._select_star = True
                    # Clear existing fields - will render as * in SQL
                    self._select_fields = []
                    continue  # Continue processing other fields (e.g., computed columns)
                # Don't add table prefix for string fields - user's explicit choice
                field = Field(field)
            # Handle ColumnExpr - unwrap to get the underlying expression
            elif isinstance(field, ColumnExpr):
                field = field._expr

            # A field named like one an earlier select() call selected
            # replaces it in place; a name repeated within this call selects
            # the column again, as in SQL and df[['a', 'a']].
            name = projection_name(field)
            if name in named_here:
                self._select_fields.append(field)
            else:
                bind_projection_item(self._select_fields, field)
            named_here.add(name)

        return self

    @staticmethod
    def _hidden_select_aliases(fields) -> Dict[int, str]:
        """
        Hidden names, by position, for the fields of an explicit SELECT whose
        alias names a column another of its fields reads.
        """
        from .expressions import is_star_item, projection_name

        if any(is_star_item(f) for f in fields) or not all(
            isinstance(f, (str, Expression)) and projection_name(f) for f in fields
        ):
            return {}
        # A plain column reference keeps its name; computed fields read
        # their columns, or unknown ones (None)
        reads = [
            set()
            if isinstance(f, str) or (isinstance(f, Field) and not f.alias)
            else f.columns_read()
            for f in fields
        ]
        shadowing = [
            i
            for i, f in enumerate(fields)
            if isinstance(f, Expression)
            and f.alias
            and not (isinstance(f, Field) and f.name == f.alias)
            and any(
                r is None or f.alias in r for j, r in enumerate(reads) if j != i
            )
        ]
        taken = {projection_name(f) for f in fields}.union(*(r or () for r in reads))
        hidden = {}
        for i in shadowing:
            alias = fields[i].alias
            name, suffix = f"__{alias}__", 1
            while name in taken:
                name, suffix = f"__{alias}_{suffix}__", suffix + 1
            taken.add(name)
            hidden[i] = name
        return hidden

    @immutable
    def filter(
        self,
        condition: Union[Condition, str, "ColumnExpr", None] = None,
        items=None,
        like=None,
        regex=None,
        axis=None,
    ) -> "DataStore":
        """
        Filter rows or columns.

        This method supports two modes:
        1. SQL-style row filtering (when condition is provided)
        2. Pandas-style column selection (when items/like/regex is provided)

        Args:
            condition: Condition object, ColumnExpr (boolean expression), or SQL string
                       for row filtering
            items: List of column names to select (pandas-style)
            like: Keep columns where column name contains this string (pandas-style)
            regex: Keep columns where column name matches this regex (pandas-style)
            axis: Axis to filter on (0 for rows, 1 for columns). Default None.
                  For pandas compatibility, axis=1 uses items/like/regex.

        Example:
            >>> # SQL-style row filtering
            >>> ds.filter(ds.age > 18)
            >>> ds.filter((ds.age > 18) & (ds.city == 'NYC'))
            >>> ds.filter(ds['email'].isnull())

            >>> # Pandas-style column selection
            >>> ds.filter(items=['a', 'b'])
            >>> ds.filter(like='name')
            >>> ds.filter(regex='^col_')
        """
        import re
        from .column_expr import ColumnExpr
        from .conditions import BinaryCondition
        from .expressions import Literal

        # Check if pandas-style column filtering is requested
        if items is not None or like is not None or regex is not None:
            # Pandas-style: select columns by name
            df = self._execute()
            cols = df.columns.tolist()

            if items is not None:
                # Select specific columns
                selected = [c for c in items if c in cols]
            elif like is not None:
                # Select columns containing substring
                selected = [c for c in cols if like in c]
            elif regex is not None:
                # Select columns matching regex
                pattern = re.compile(regex)
                selected = [c for c in cols if pattern.search(c)]
            else:
                selected = cols

            # Return DataStore with selected columns
            return self[selected] if selected else self

        # SQL-style row filtering
        if condition is None:
            raise ValueError(
                "Must provide either 'condition' for row filtering or 'items'/'like'/'regex' for column selection"
            )

        # Translate ``pd.col(...)`` up front so the rest of filter()
        # only sees chdb-ds Condition / ColumnExpr objects. Storing a
        # pandas Expression in _where_condition would later trip the
        # ``__bool__`` check in _has_sql_state and break __repr__.
        from .pandas_col_compat import (
            PandasFallbackExpr,
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        if is_pandas_col_expression(condition):
            condition = translate_pandas_expression(condition)

        # Untranslatable pd.col expression (e.g. uses .astype / numpy ufunc):
        # route as a pandas-only filter op, same path as method-mode ColumnExpr.
        if isinstance(condition, PandasFallbackExpr):
            self._track_operation(
                "pandas", "filter(pd_col_fallback)", {"lazy": True}
            )
            self._add_lazy_op(
                LazyRelationalOp(
                    "PANDAS_FILTER", "pd_col_fallback", condition=condition
                )
            )
            return self

        # Handle LazyCondition (e.g., from isin(), between()) - extract underlying Condition
        from .lazy_result import LazyCondition

        if isinstance(condition, (ColumnExpr, LazyCondition)):
            # A boolean mask the frame can't evaluate on its own rows (a
            # method-mode value such as cumsum() > 6, or a mask taken from a
            # state whose values or rows the frame no longer has) is
            # evaluated on its own state and matched to the rows, see
            # _mask_alignment.
            alignment = self._mask_alignment(condition, where_clause=True)
            method_mode = isinstance(condition, ColumnExpr) and (
                condition._exec_mode == "method" or condition._expr is None
            )
            if method_mode or alignment is not None:
                self._track_operation("pandas", "filter(boolean_mask)", {"lazy": True})
                self._add_lazy_op(
                    LazyRelationalOp(
                        "PANDAS_FILTER",
                        "method_mode" if method_mode else "earlier_state",
                        condition=condition,
                        alignment=alignment or "position",
                    )
                )
                return self
            if isinstance(condition, LazyCondition):
                # Extract the underlying Condition for SQL generation
                condition = condition.condition

        # Unified handling: extract Condition from ColumnExpr._expr
        # Since comparison operators now return ColumnExpr wrapping Condition,
        # we just need to check if _expr is already a Condition.
        if isinstance(condition, ColumnExpr):
            if isinstance(condition._expr, Condition):
                # ColumnExpr wrapping Condition (e.g., ds['col'] > 5)
                condition = condition._expr
            else:
                # Check if this is a computed column that stores a Condition
                # e.g., ds.assign(is_high=ds['x'] > 100) then ds[ds['is_high']]
                if isinstance(condition._expr, Field):
                    col_name = condition._expr.name.strip("\"'")
                    if (
                        hasattr(self, "_computed_columns")
                        and col_name in self._computed_columns
                    ):
                        computed_expr = self._computed_columns[col_name]
                        if isinstance(computed_expr, Condition):
                            # Resolve any dependencies in the condition and use it directly
                            condition = self._resolve_expr_dependencies(computed_expr)
                        else:
                            # Non-condition computed column, convert to truthy check
                            resolved = self._resolve_expr_dependencies(computed_expr)
                            condition = BinaryCondition("=", resolved, Literal(1))
                    else:
                        # Regular column, convert to truthy check: expr = 1
                        condition = BinaryCondition("=", condition._expr, Literal(1))
                else:
                    # Non-condition ColumnExpr (e.g., boolean function result)
                    # Convert to truthy check: expr = 1
                    condition = BinaryCondition("=", condition._expr, Literal(1))

        # Convert condition to string for tracking
        if isinstance(condition, str):
            condition_str = condition
        else:
            condition_str = condition.to_sql(quote_char=self.quote_char)

        # Build SQL WHERE clause (lazy)
        self._track_operation("sql", f"WHERE {condition_str}", {"lazy": True})

        # Record in lazy ops for correct execution order in explain()
        # Store condition object for DataFrame execution
        self._add_lazy_op(LazyRelationalOp("WHERE", condition_str, condition=condition))

        if isinstance(condition, str):
            # TODO: Parse string conditions
            raise UnsupportedOperationError(
                operation="string condition",
                reason="string-based filter conditions are not yet implemented in SQL mode",
                suggestion="Use boolean expressions: ds[ds['col'] > 5] instead of ds['col > 5']",
            )

        if self._where_condition is None:
            self._where_condition = condition
        else:
            # Combine with existing condition using AND
            self._where_condition = self._where_condition & condition

        return self

    def where(
        self, condition: Union[Condition, str], other=_MISSING, **kwargs
    ) -> "DataStore":
        """
        Filter rows or replace values conditionally.

        This method handles both:
        1. SQL-style WHERE clause: When condition is a simple Condition/str AND no other args
        2. Pandas-style where: Conditional replacement (default behavior for ColumnExpr)

        Args:
            condition: Condition object, SQL string, or pandas condition
            other: Value to replace where condition is False (pandas-style)
                   Default is NaN (pandas behavior), use _MISSING sentinel to detect
            **kwargs: Additional pandas where() arguments

        Example:
            >>> # SQL-style (simple Condition, no other args)
            >>> ds.filter(ds.age > 18)  # Prefer explicit filter() for clarity
            >>>
            >>> # Pandas-style (value replacement)
            >>> ds.where(ds['age'] > 18, 0)  # Replace False values with 0
            >>> ds.where(ds['age'] > 18)     # Replace False values with NaN
        """
        from .column_expr import ColumnExpr
        from .pandas_col_compat import (
            PandasFallbackExpr,
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        # Translate ``pd.col(...)`` up front so both the SQL-style and
        # pandas-style branches see a real Condition / ColumnExpr.
        if is_pandas_col_expression(condition):
            condition = translate_pandas_expression(condition)

        if isinstance(condition, PandasFallbackExpr) and other is not _MISSING:
            condition = condition.original

        # Pandas-style where:
        # - ColumnExpr condition (always pandas-style)
        # - DataStore condition (boolean DataFrame, e.g., ds_df > 2)
        # - Explicit other value provided
        # - Any kwargs provided
        # Note: DataStore boolean condition must use pandas-style where (CASE WHEN semantics),
        # not SQL WHERE (row filtering)
        is_pandas_style = (
            isinstance(condition, ColumnExpr)
            or isinstance(condition, DataStore)
            or other is not _MISSING
            or kwargs
        )

        if is_pandas_style:
            # Convert _MISSING to None for pandas compatibility
            actual_other = None if other is _MISSING else other
            # Pandas-style where() - delegate to mixin
            if hasattr(super(), "where"):
                return super().where(condition, other=actual_other, **kwargs)
            # Fallback if no mixin
            raise UnsupportedOperationError(
                operation="where(condition)",
                reason="pandas-style where() with positional arguments requires pandas compatibility layer",
                suggestion="Use ds.where(cond, other) or ds[cond] for filtering",
            )

        # SQL-style filter (simple Condition or string, no other args)
        return self.filter(condition)

    def when(self, condition: Any, value: Any) -> "CaseWhenBuilder":
        """
        Start building a CASE WHEN expression.

        This method provides a fluent API for creating conditional expressions
        similar to SQL CASE WHEN:

            ds['grade'] = ds.when(ds['score'] >= 90, 'A') \\
                            .when(ds['score'] >= 80, 'B') \\
                            .when(ds['score'] >= 60, 'C') \\
                            .otherwise('F')

        This generates SQL:
            CASE WHEN score >= 90 THEN 'A'
                 WHEN score >= 80 THEN 'B'
                 WHEN score >= 60 THEN 'C'
                 ELSE 'F'
            END

        And can also execute via pandas using np.select().

        Args:
            condition: Boolean condition (e.g., ds['score'] >= 90)
            value: Value to use when condition is True

        Returns:
            CaseWhenBuilder for chaining .when() and .otherwise()

        Note:
            You MUST call .otherwise() to complete the expression.

        Example:
            >>> # Simple grade classification
            >>> ds['grade'] = ds.when(ds['score'] >= 90, 'A') \\
            ...                 .when(ds['score'] >= 80, 'B') \\
            ...                 .otherwise('C')

            >>> # Numeric transformation
            >>> ds['adjusted'] = ds.when(ds['value'] < 0, 0) \\
            ...                    .when(ds['value'] > 100, 100) \\
            ...                    .otherwise(ds['value'])

            >>> # Multiple conditions with expressions
            >>> ds['category'] = ds.when(ds['age'] < 18, 'minor') \\
            ...                    .when(ds['age'] < 65, 'adult') \\
            ...                    .otherwise('senior')
        """
        from .case_when import CaseWhenBuilder

        builder = CaseWhenBuilder(self)
        return builder.when(condition, value)

    @classmethod
    def run_sql(cls, query: str) -> "DataStore":
        """
        Execute a raw SQL query directly against chDB.

        This is a convenience class method for running SQL queries without
        needing an existing DataStore instance.

        Args:
            query: Full SQL query string

        Returns:
            DataStore with the query result

        Example:
            >>> result = DataStore.run_sql('''
            ...     SELECT city, AVG(salary) as avg_salary
            ...     FROM file('employees.csv', 'CSVWithNames')
            ...     GROUP BY city
            ...     ORDER BY avg_salary DESC
            ... ''')
            >>> print(result.to_df())
        """
        from .lazy_ops import LazySQLQuery

        new_ds = cls()
        # Add the SQL query as a lazy operation
        lazy_op = LazySQLQuery(query, df_alias=None, is_raw_query=True)
        new_ds._lazy_ops = [lazy_op]
        return new_ds

    def sql(self, query: str) -> "DataStore":
        """
        Execute a SQL query - works for both local DataFrames and remote databases.

        **For local DataFrames (table mode):**
        Executes SQL on the current DataFrame using chDB's SQL engine.
        Supports short form (auto-adds SELECT * FROM __df__) and full SQL form.

        **For remote connections (connection/database mode):**
        Executes SQL against the remote database. Table names in FROM/JOIN
        clauses are automatically resolved to table functions.

        Args:
            query: SQL query or condition. Examples:
                   Local: "value > 100", "SELECT * FROM __df__ WHERE age > 20"
                   Remote: "SELECT * FROM users WHERE age > 25"

        Returns:
            A new DataStore with the SQL query result.

        Example (local):
            >>> ds = DataStore.from_file('users.csv')
            >>> ds = ds.sql("age > 20 ORDER BY name")

        Example (remote):
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", ...)
            >>> ds.use("mydb")
            >>> result = ds.sql("SELECT * FROM users WHERE age > 25")
        """
        # Check if this is a remote connection without bound data
        if self._connection_mode in ("connection", "database") and self._remote_params:
            return self._remote_sql(query)

        # Local DataFrame SQL execution
        from copy import copy

        from .lazy_ops import LazySQLQuery

        # Create a copy of this DataStore (immutable pattern)
        new_ds = copy(self)

        # Record the SQL query operation on the copy
        lazy_op = LazySQLQuery(query, df_alias="__df__")
        new_ds._add_lazy_op(lazy_op)

        return new_ds

    @immutable
    def join(
        self,
        other: "DataStore",
        on=None,
        how: str = "inner",
        left_on: str = None,
        right_on: str = None,
    ) -> "DataStore":
        """
        Join with another DataStore or a pandas DataFrame.

        Args:
            other: Another DataStore or a pandas DataFrame to join with
            on: Join condition - can be:
                - Condition object (e.g., ds1.id == ds2.user_id) -> generates ON clause
                - str (e.g., "user_id") -> generates USING (user_id) clause
                - list of str (e.g., ["user_id", "country"]) -> generates USING (user_id, country)
            how: Join type, a JoinType or a spelling ``JoinType.parse()``
                accepts ('inner', 'left', 'right', 'outer' or 'full', 'cross',
                'left_anti', 'right_anti'); a cross join takes no keys
            left_on: Column name from left table (alternative to on)
            right_on: Column name from right table (alternative to on)

        Example:
            >>> ds1.join(ds2, on=ds1.id == ds2.user_id)  # ON clause
            >>> ds1.join(ds2, on="user_id")              # USING clause (simpler!)
            >>> ds1.join(ds2, on=["user_id", "country"]) # USING with multiple columns
            >>> ds1.join(ds2, left_on='id', right_on='user_id', how='left')
        """
        from .enums import JoinType
        from .lazy_ops import LazyJoin, _operand_state

        if isinstance(other, pd.DataFrame):
            other = DataStore.from_df(_operand_state(other))

        join_type = JoinType.parse(how)

        # Determine join column(s) for pandas merge
        pandas_on = None
        pandas_left_on = left_on
        pandas_right_on = right_on

        # Build join condition
        if join_type is JoinType.cross:
            if on is not None or left_on is not None or right_on is not None:
                raise QueryError("A cross join takes no join keys")
            join_condition = None
        elif on is not None:
            if isinstance(on, str):
                # String -> USING (column) syntax for SQL, on= for pandas
                join_condition = ("USING", [on])
                pandas_on = on
            elif isinstance(on, (list, tuple)) and all(isinstance(c, str) for c in on):
                # List of strings -> USING (col1, col2, ...) syntax
                join_condition = ("USING", list(on))
                pandas_on = list(on)
            else:
                # Condition object -> ON clause (SQL only, need to extract columns for pandas)
                join_condition = on
                # For Condition objects, we can't easily extract columns, so use SQL path
        elif left_on and right_on:
            # Create condition from column names, one equality per key pair
            left_keys = list(left_on) if isinstance(left_on, (list, tuple)) else [left_on]
            right_keys = list(right_on) if isinstance(right_on, (list, tuple)) else [right_on]
            if len(left_keys) != len(right_keys):
                raise QueryError("left_on and right_on must have the same number of columns")
            join_condition = Condition.all(
                [
                    Field(lk, table=self._join_table_name())
                    == Field(rk, table=other._join_table_name())
                    for lk, rk in zip(left_keys, right_keys)
                ]
            )
        else:
            raise QueryError(
                "Either 'on' or both 'left_on' and 'right_on' must be specified"
            )

        # Determine execution path based on source type
        has_sql_source = bool(self._table_function or self.table_name)
        other_has_sql_source = bool(other._table_function or other.table_name)
        # The right side joins with all its lazy ops, as they are now
        both_sql = has_sql_source and other_has_sql_source and join_type.runs_in_sql
        right = other._join_operand() if both_sql else None

        if right is not None and self._lazy_ops and not self._read_pipeline_as_source():
            # The left side's pipeline needs pandas: the join runs in pandas
            right = None

        if right is not None:
            # Both sides run as SQL: one JOIN of the left side's result (its
            # ops so far applied first, as pandas merges the frame they
            # produce) and the right side's
            if not isinstance(join_condition, tuple):
                join_condition = self._qualify_join_condition(join_condition, right)
            self._joins.append((right, join_type, join_condition))
        elif join_condition is not None and not (
            pandas_on or (pandas_left_on and pandas_right_on)
        ):
            raise QueryError(
                "join() on a condition needs both DataStores to run as one SQL "
                f"query with a {join_type.pandas_how} join; join on column names "
                "instead"
            )
        else:
            # pandas merge, with the right side as it is now
            self._add_lazy_op(
                LazyJoin(
                    right=other,
                    on=pandas_on,
                    how=join_type,
                    left_on=pandas_left_on,
                    right_on=pandas_right_on,
                )
            )
        # Note: Don't return self - @immutable decorator will return the copy

    def _qualify_join_condition(self, condition, other: "DataStore"):
        """
        Qualify the columns of a JOIN ... ON condition that were taken from
        the joined DataStores (``ds.col``, ``ds['col']``) with their table's
        name, so ``l.id == r.id`` compares the two tables' columns.
        """
        from .column_expr import ColumnExpr

        expr = condition._expr if isinstance(condition, ColumnExpr) else condition
        if not isinstance(expr, Expression):
            return condition
        joined = [ds for ds, _, _ in self._joins] + [other]
        names = [self._join_table_name()] + [
            ds._join_table_name()
            for ds in joined
            if isinstance(ds, DataStore) and not ds._is_subquery
        ]
        # A name two tables share can't tell them apart
        tables = {name for name in names if name and names.count(name) == 1}
        qualified = qualify_columns(expr, tables)
        return condition if qualified is expr else qualified

    @immutable
    def union(self, other: "DataStore", all: bool = False) -> "DataStore":
        """
        Union with another DataStore (vertical concatenation).

        This is equivalent to SQL UNION (or UNION ALL if all=True), with the
        result of ``pd.concat([self, other], ignore_index=True)``: rows of
        ``self`` come first, then rows of ``other``, each in their own order.
        Without ``all``, ``drop_duplicates()`` is applied to that result, so
        the first occurrence of each duplicate row is kept along with its
        position in the concatenated index.

        Args:
            other: Another DataStore to union with
            all: If True, keep all rows (UNION ALL). If False, remove duplicates (UNION).

        Example:
            >>> ds1.union(ds2)  # Removes duplicates (like SQL UNION)
            >>> ds1.union(ds2, all=True)  # Keeps all rows (like SQL UNION ALL)
        """
        from .lazy_ops import LazyUnion

        # UNION ALL of two sides whose complete pipelines are single SQL queries
        # runs in SQL. This avoids materializing both sides into Python DataFrames.
        # Without ``all`` the result keeps concat index positions, which only
        # the pandas path reproduces.
        union = self._build_union_all_sql(other) if all else None
        if union is not None:
            from .table_functions import SubqueryTableFunction

            # Both pipelines are inside union_sql; the copy starts over from it.
            union_sql, settings = union
            self._start_from(SubqueryTableFunction(union_sql, query_settings=settings))
            return  # @immutable returns the copy

        # Add LazyUnion operation with the other side as it is now
        # Execution is deferred until needed
        self._add_lazy_op(LazyUnion(other=other, all=all))
        # Note: Don't return self - @immutable decorator will return the copy

    def _build_union_all_sql(self, other) -> Optional[Tuple[str, List[str]]]:
        """
        Build ``(sql, settings)`` for ``self.union(other, all=True)``, or
        return ``None`` when either side cannot be expressed as a single SQL
        query, or when the column names or types differ (pandas then decides
        the result columns and dtypes). Rows come out in
        ``pd.concat([self, other])`` order; ``settings`` are needed at the top
        level of a query reading ``sql``.
        """
        if not isinstance(other, DataStore):
            return None
        left = self._union_operand_sql()
        if left is None:
            return None
        right = other._union_operand_sql()
        if right is None:
            return None

        left_sql, left_cols, left_settings = left
        right_sql, right_cols, right_settings = right
        names = [name for name, _ in left_cols]
        if len(set(names)) != len(names):
            return None
        left_types = dict(left_cols)
        right_types = dict(right_cols)
        if len(right_types) != len(right_cols) or left_types != right_types:
            return None

        q = self.quote_char
        out_fields = ", ".join(format_identifier(name, q) for name in names)
        # The helper aliases share each operand's SELECT scope with the
        # columns it reads and the names it outputs, so they must not equal
        # any of them.
        taken = set(names)

        def helper_alias(base):
            alias, suffix = f"__{base}__", 1
            while alias in taken:
                alias = f"__{base}_{suffix}__"
                suffix += 1
            taken.add(alias)
            return format_identifier(alias, q)

        side_alias = helper_alias("union_side")
        row_alias = helper_alias("union_row")

        # An operand's result has no position column: its rows are
        # numbered in the order the operand returns them
        with row_position_scope(DEFAULT_ROW_POSITION):
            position = RowPosition().to_sql(quote_char=q)

        def operand(sql, side):
            return (
                f"SELECT {out_fields}, {side} AS {side_alias}, "
                f"{position} AS {row_alias} FROM ({sql})"
            )

        union_sql = (
            f"SELECT {out_fields} FROM ({operand(left_sql, 0)} "
            f"UNION ALL {operand(right_sql, 1)}) "
            f"ORDER BY {side_alias}, {row_alias}"
        )
        # The numbering must see each operand's rows as it returns them
        settings = list(dict.fromkeys(left_settings + right_settings))
        if settings or any(
            getattr(ds._table_function, "reads_files", False) for ds in (self, other)
        ):
            settings = list(
                dict.fromkeys(settings + ["query_plan_enable_optimizations=0"])
            )
        return union_sql, settings

    def _operand_sql(self) -> Optional[Tuple[str, List[str]]]:
        """
        ``(sql, settings)`` for reading this DataStore's complete result as a
        subquery operand of a union or a join (see ``_result_query``).
        Return ``None`` when the result needs pandas execution or
        post-processing.
        """
        if not (self._table_function or self.table_name):
            return None
        # DataFrame sources rely on query_df's row-order handling in _execute.
        if self._source_df is not None or isinstance(
            self._table_function, PythonTableFunction
        ):
            return None
        if self._has_pending_write():
            return None

        try:
            build_result = self._single_sql_query(row_labels=True)
        except Exception as e:  # planning / SQL-build issue -> pandas path
            self._logger.debug("SQL operand unavailable: %s", e)
            return None
        # GroupBy results carry their keys in the index after post-processing.
        if build_result is None or build_result.groupby_agg is not None:
            return None
        return self._result_query(build_result)

    def _result_query(self, build_result: SQLBuildResult) -> Tuple[str, List[str]]:
        """
        ``(sql, settings)`` for the result rows of ``build_result``, an
        execution build (a file's rows in file order, as ``_execute()``
        reads them), without the column holding their source positions.
        ``settings`` are the settings a query reading ``sql`` as a subquery
        needs at its top level for the rows to keep their order.
        """
        sql = build_result.sql
        settings = []
        if build_result.position_column is not None:
            settings = self._table_function.row_position_query_settings()
        if build_result.row_label_column is not None:
            column = format_identifier(build_result.row_label_column, self.quote_char)
            sql = f"SELECT * EXCEPT ({column}) FROM ({sql})"
        return sql, settings

    def _union_operand_sql(self):
        """
        Return ``(sql, columns)`` for using this DataStore as a union operand,
        where ``sql`` yields its complete result and ``columns`` lists
        ``(column name, type)`` in order; the type ignores ``Nullable``, which
        UNION ALL reconciles without a type change. Return ``None`` when the
        result needs pandas execution or post-processing.
        """
        operand = self._operand_sql()
        if operand is None:
            return None
        sql, settings = operand

        try:
            if self._executor is None:
                self.connect()
            rows = self._executor.execute(f"DESCRIBE ({sql})").rows
        except Exception as e:  # invalid side SQL -> LazyUnion raises at execution
            self._logger.debug("union SQL operand schema unavailable: %s", e)
            return None
        columns = []
        for name, col_type, *_ in rows:
            if col_type.startswith("Nullable(") and col_type.endswith(")"):
                col_type = col_type[len("Nullable("):-1]
            columns.append((name, col_type))
        return sql, columns, settings

    def _join_operand(self) -> Optional["DataStore"]:
        """
        This DataStore as it is now, for the right side of a SQL JOIN: a
        DataStore reading its complete pipeline as a subquery under the same
        table alias, or its frozen view (``_frozen``) when it reads its
        source unchanged; later in-place changes to it don't reach the join.
        Return ``None`` when the pipeline needs pandas execution; the join
        then runs in pandas.
        """
        if self._is_pristine_sql_source():
            return self._frozen()
        result = self._operand_sql()
        if result is None:
            return None
        sql, settings = result
        from .table_functions import SubqueryTableFunction

        # A copy: the frozen view is shared with values taken from this state
        operand = copy(self)
        operand._start_from(
            SubqueryTableFunction(
                sql,
                # An explicit subquery alias (as_()) names it in conditions
                alias=(self._alias if self._is_subquery and self._alias else None)
                or self._get_table_alias(),
                source_tables=self._get_all_source_tables(),
                query_settings=settings,
            )
        )
        # The subquery source carries the alias; the operand is not wrapped again
        operand._is_subquery = False
        operand._alias = None
        return operand

    def _start_from(self, table_function) -> None:
        """
        Make ``table_function`` this DataStore's source, with no lazy ops or
        SQL state on top of it (it already holds the pipeline's result).
        """
        self._table_function = table_function
        self._lazy_ops = []
        self._computed_columns = {}
        self._schema = None
        self._index_info = None
        self._metadata_memo = {}
        self._cached_result = None
        self._cached_at_version = -1
        self._select_fields = []
        self._where_condition = None
        self._joins = []
        self._groupby_fields = []
        self._having_condition = None
        self._orderby_fields = []
        self._limit_value = None
        self._offset_value = None
        self._distinct = False
        self._distinct_subset = None
        self._select_star = False

    def _read_pipeline_as_source(self) -> bool:
        """
        Make this DataStore read its complete pipeline's result (see
        ``_operand_sql``) as a subquery under the same table alias, so clauses
        added later (a JOIN) apply to that result. Return False and leave it
        unchanged when the pipeline does not run as one SQL query.
        """
        result = self._operand_sql()
        if result is None:
            return False
        sql, settings = result
        from .table_functions import SubqueryTableFunction

        self._start_from(
            SubqueryTableFunction(
                sql,
                alias=self._get_table_alias(),
                source_tables=self._get_all_source_tables(),
                query_settings=settings,
            )
        )
        return True

    @immutable
    def with_column(self, name: str, expr: Union[Expression, Any]) -> "DataStore":
        """
        Add a new column with the given name and expression.

        This is similar to polars' with_column() and pandas' assign().

        Args:
            name: Name of the new column
            expr: Expression for computing the column values

        Example:
            >>> ds.with_column('total', ds['price'] * ds['quantity'])
            >>> ds.with_column('doubled', ds['value'] * 2)
        """
        from .lazy_ops import LazyColumnAssignment
        from .pandas_col_compat import (
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        if is_pandas_col_expression(expr):
            expr = translate_pandas_expression(expr)

        self._add_lazy_op(
            LazyColumnAssignment(
                name,
                expr,
                reads_frame=self._reads_frame(expr),
            )
        )
        # Note: Don't return self - @immutable decorator will return the copy

    def groupby(
        self,
        *fields: Union[str, Expression, List],
        sort: bool = True,
        as_index: bool = True,
        dropna: bool = True,
        observed: Optional[bool] = None,
        **kwargs,
    ) -> "LazyGroupBy":
        """
        Group by columns.

        Returns a LazyGroupBy object that references the ORIGINAL DataStore.
        This matches pandas semantics where groupby() returns a GroupBy object,
        not a copy of the DataFrame.

        When aggregation methods are called on the GroupBy object, they execute
        and checkpoint the ORIGINAL DataStore. This ensures that subsequent calls
        to df.to_df() use the cached result without re-execution.

        Args:
            *fields: Column names (strings), Expression objects, or a list of column names.
                     Supports both pandas-style `groupby(["a", "b"])` and
                     `groupby("a", "b")` syntax.
            sort: Sort group keys (default: True, matching pandas behavior).
                  When True, the result is sorted by group keys in ascending order.
            as_index: If True (default), group keys become the index of the result.
                      If False, group keys are returned as columns in the result.
            dropna: If True (default), exclude NA/null values in keys.
                    If False, NA values are also grouped.
            observed: For categorical keys, only show observed categories.
                      None (default) uses the pandas default.
            **kwargs: Additional arguments (for pandas compatibility, currently ignored).

        Returns:
            LazyGroupBy: GroupBy wrapper referencing this DataStore

        Example:
            >>> ds.groupby("category")  # Returns LazyGroupBy, sorted by category
            >>> ds.groupby("category", sort=False)  # Unsorted (order not guaranteed)
            >>> ds.groupby("category", as_index=False)  # Group key as column
            >>> ds.groupby(["a", "b"])  # pandas-style list argument
            >>> ds.groupby("a", "b")    # Also supported
            >>> ds.groupby("category")["sales"].mean()  # Executes ds, returns Series
            >>> ds.to_df()  # Uses cached result (no re-computation!)
        """
        from .groupby import LazyGroupBy
        from .column_expr import ColumnExpr
        from .lazy_result import LazySeries
        from .lazy_ops import LazyColumnAssignment
        from .pandas_col_compat import is_pandas_col_expression
        from copy import copy
        import uuid

        # Track the datastore to use - may need to create a copy if we have derived columns
        target_ds = self
        groupby_fields = []
        temp_column_counter = 0

        def process_field(f) -> Field:
            """Process a single field, handling ColumnExpr/LazySeries specially."""
            nonlocal target_ds, temp_column_counter

            if isinstance(f, str):
                return Field(f)
            elif is_pandas_col_expression(f):
                # pandas rejects df.groupby(pd.col(...)) the same way
                raise TypeError("boolean value of an expression is ambiguous")
            elif isinstance(f, ColumnExpr):
                # ColumnExpr like ds['date'].dt.year
                # Check if it's a simple Field reference - use directly
                if isinstance(f._expr, Field):
                    return f._expr
                # Complex expression - assign to temp column
                temp_name = (
                    f"__groupby_temp_{temp_column_counter}_{uuid.uuid4().hex[:8]}"
                )
                temp_column_counter += 1
                # Create a copy if we haven't already
                if target_ds is self:
                    target_ds = copy(self)
                target_ds._add_lazy_op(LazyColumnAssignment(temp_name, f._expr))
                return Field(temp_name)
            elif isinstance(f, LazySeries):
                # LazySeries - similar handling
                temp_name = (
                    f"__groupby_temp_{temp_column_counter}_{uuid.uuid4().hex[:8]}"
                )
                temp_column_counter += 1
                # Create a copy if we haven't already
                if target_ds is self:
                    target_ds = copy(self)
                target_ds._add_lazy_op(LazyColumnAssignment(temp_name, f))
                return Field(temp_name)
            else:
                return f

        for field in fields:
            # Handle list argument (pandas-style): groupby(["a", "b"])
            if isinstance(field, (list, tuple)):
                for f in field:
                    groupby_fields.append(process_field(f))
            else:
                groupby_fields.append(process_field(field))

        # The aggregation reads the columns target_ds has after its lazy ops
        # (a projection, assignments); only groupby(...)[cols] selects some.
        return LazyGroupBy(
            target_ds,
            groupby_fields,
            sort=sort,
            as_index=as_index,
            dropna=dropna,
            observed=observed,
        )

    @immutable
    def agg(self, func=None, axis=0, *args, **kwargs) -> "DataStore":
        """
        Aggregate using one or more operations.

        Supports two modes:
        1. SQL-style aggregation with keyword arguments (typically used with groupby):
           >>> ds.groupby("region").agg(
           ...     total_revenue=col("revenue").sum(),
           ...     avg_quantity=col("quantity").mean(),
           ...     order_count=col("order_id").count()
           ... )

        2. Pandas-style aggregation with dict (executes DataFrame first):
           >>> ds.agg({'amount': 'sum', 'count': 'count'})
           >>> ds.agg({'amount': ['sum', 'mean', 'max']})

        When using SQL-style aggregation:
        - Keyword argument names become output column aliases
        - Values should be aggregate expressions (e.g., col("x").sum())
        - Groupby columns are automatically included in SELECT

        Args:
            func: For pandas-style, aggregation function(s)
            axis: For pandas-style, axis to aggregate (default: 0)
            **kwargs: For SQL-style, alias=aggregate_expression pairs

        Returns:
            DataStore with aggregation applied
        """
        from .column_expr import ColumnExpr
        from .functions import AggregateFunction
        from .lazy_ops import LazyGroupByAgg
        from .pandas_col_compat import (
            PandasFallbackExpr,
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        # Translate ``pd.col(...).agg_fn()`` values into chdb-ds
        # AggregateFunction nodes. Duplicated in LazyGroupBy.agg so direct
        # calls into DataStore.agg (without a LazyGroupBy hop) also work.
        if kwargs:
            kwargs = {
                alias: (
                    translate_pandas_expression(value)
                    if is_pandas_col_expression(value)
                    else value
                )
                for alias, value in kwargs.items()
            }

        for alias, value in kwargs.items():
            if isinstance(value, PandasFallbackExpr):
                raise QueryError(
                    f"Invalid aggregate expression for '{alias}': "
                    f"{value.original!r} contains operations that cannot be "
                    f"pushed to SQL (e.g. .astype, numpy ufunc, .apply). "
                    f"SQL aggregations require pushable expressions; rewrite "
                    f"using col(...) arithmetic / accessors only, or "
                    f"precompute the column via assign() first."
                )

        # Check if we have SQL-style keyword arguments with expressions
        has_sql_agg = any(
            isinstance(v, (Expression, ColumnExpr, AggregateFunction))
            for v in kwargs.values()
        )

        if has_sql_agg or (func is None and kwargs and not args):
            # SQL-style aggregation: agg(alias=col("x").sum(), ...)
            keys = [
                gf.name if isinstance(gf, Field) else str(gf)
                for gf in self._groupby_fields
            ]
            self._groupby_fields = []
            self._add_lazy_op(
                LazyGroupByAgg(
                    groupby_cols=keys, expr_agg=self._sql_aggregate_exprs(kwargs)
                )
            )
            return self
        else:
            # Pandas-style aggregation: agg({'col': 'func'}) or agg('sum')
            # Delegate to parent class (PandasCompatMixin)
            return super().agg(func, axis, *args, **kwargs)

    @staticmethod
    def _sql_aggregate_exprs(kwargs: dict) -> Dict[str, Expression]:
        """``{alias: aggregate expression}`` of a SQL-style ``agg(alias=...)``."""
        from .column_expr import ColumnExpr

        exprs = {}
        for alias, expr in kwargs.items():
            if isinstance(expr, ColumnExpr):
                # Unwrap ColumnExpr to get underlying expression
                expr = expr._expr
            if isinstance(expr, Expression):
                exprs[alias] = expr
                continue
            # Provide helpful error message for common mistakes
            import numpy as np

            if isinstance(expr, (int, float, np.integer, np.floating)):
                raise QueryError(
                    f"Invalid aggregate expression for '{alias}': got scalar value {type(expr).__name__}. "
                    f"Did you mean to use col('{alias}').mean() or col('{alias}').sum() instead of ds['{alias}'].mean()? "
                    f"Use col() from datastore.expressions for SQL aggregations in agg()."
                )
            elif isinstance(expr, pd.Series):
                raise QueryError(
                    f"Invalid aggregate expression for '{alias}': got pandas Series. "
                    f"Did you mean to use col('{alias}').mean() instead of ds.groupby(...)['col'].mean()? "
                    f"Use col() from datastore.expressions for SQL aggregations in agg()."
                )
            else:
                raise QueryError(
                    f"Invalid aggregate expression for '{alias}': "
                    f"expected Expression, got {type(expr).__name__}. "
                    f"Use col() from datastore.expressions for SQL aggregations."
                )
        return exprs

    @immutable
    def assign(self, **kwargs) -> "DataStore":
        """
        Assign new columns to a DataStore.

        Supports three modes:
        1. SQL-style aggregation when used with groupby (aggregate expressions):
           >>> ds.groupby("region").assign(
           ...     total_revenue=col("revenue").sum(),
           ...     avg_quantity=col("quantity").mean(),
           ...     order_count=col("order_id").count()
           ... )

        2. SQL expressions (Function, Expression, ColumnExpr):
           >>> ds.assign(domain=ds['url'].url.domain())
           >>> ds.assign(upper_name=ds['name'].str.upper())

        3. Standard pandas-style assignment (non-aggregate expressions or no groupby):
           >>> ds.assign(new_col=lambda x: x['old_col'] * 2)
           >>> ds.assign(doubled=ds['amount'] * 2)

        4. Mixed mode (SQL expressions + lambda/scalar values):
           >>> ds.assign(D=ds['A'] + ds['B'], E=lambda x: x['C'] * 2)

        When used with groupby and aggregate expressions:
        - Acts like agg(): keyword argument names become output column aliases
        - Values should be aggregate expressions (e.g., col("x").sum())
        - Groupby columns are automatically included in SELECT

        Args:
            **kwargs: alias=expression pairs

        Returns:
            DataStore with new columns assigned
        """
        from .column_expr import ColumnExpr
        from .functions import AggregateFunction, Function
        from .pandas_col_compat import (
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        # Translate ``pd.col(...)`` values so assign treats them like any
        # other chdb-ds expression (and they push down to SQL).
        if kwargs:
            kwargs = {
                alias: (
                    translate_pandas_expression(value)
                    if is_pandas_col_expression(value)
                    else value
                )
                for alias, value in kwargs.items()
            }

        # Check if we have groupby and aggregate expressions
        has_groupby = len(self._groupby_fields) > 0
        has_agg_expr = any(
            isinstance(v, (AggregateFunction,))
            or (isinstance(v, (Expression, ColumnExpr)) and self._is_aggregate_expr(v))
            for v in kwargs.values()
        )

        if has_groupby and has_agg_expr:
            # Delegate to agg() for groupby + aggregate expressions
            return self.agg(**kwargs)

        from .case_when import CaseWhenExpr
        from .lazy_ops import LazyAssignCallable, LazyColumnAssignment

        def is_sql_value(alias, value, frame):
            if isinstance(value, ColumnExpr):
                if value.is_pandas_only():
                    return False
                # A column of a derived or unrelated DataStore (e.g.
                # ``d.assign(z=...)['z']`` or ``d[d.a > 1]['a']``) doesn't
                # exist on these rows, and an ancestor's column may have been
                # overwritten since; SQL can only reference what the frame
                # still holds.
                if not frame._reads_frame(value):
                    return False
            elif not isinstance(value, Expression):
                return False
            return LazyColumnAssignment(
                alias, value, null_as_nan=frame._null_as_nan_inputs(value)
            ).can_push_to_sql()

        result = self

        # Ensure _computed_columns is a fresh copy (not shared due to shallow copy from @immutable)
        if not hasattr(result, "_computed_columns") or result._computed_columns is None:
            result._computed_columns = {}
        else:
            result._computed_columns = result._computed_columns.copy()

        # Consecutive SQL expressions become one SELECT; other values are
        # evaluated on the DataFrame at execution time.
        sql_kwargs = {}
        for alias, value in kwargs.items():
            func = deferred_func = None
            frame = result
            if callable(value):
                # pandas calls each callable once, on the frame with all
                # earlier assignments applied. Calling it on the lazy
                # DataStore yields an expression when the result can be
                # computed in SQL. A concrete result (array, Series, scalar)
                # or a column of another DataStore is assigned like a value
                # passed directly; a lazy result over this frame that SQL
                # can't compute is evaluated by calling the function with
                # the DataFrame at execution time, so pandas operators decide
                # its semantics.
                if sql_kwargs:
                    # Preview: the pending expressions still become one SELECT.
                    frame = copy(result)
                    frame._computed_columns = frame._computed_columns.copy()
                    frame = frame._assign_sql_columns(sql_kwargs)
                    # In one SELECT, ClickHouse resolves an overwritten
                    # column's name to its new alias, so the callable can't
                    # share a SELECT with a pending overwrite.
                    if set(sql_kwargs) & set(result._known_current_columns()):
                        result, sql_kwargs = frame, {}
                func = value
                try:
                    value = func(frame)
                except Exception:
                    # The callable needs a real DataFrame; it is called with
                    # one at execution time.
                    deferred_func = func
                else:
                    if is_pandas_col_expression(value):
                        value = translate_pandas_expression(value)

            if deferred_func is None and is_sql_value(alias, value, frame):
                sql_kwargs[alias] = value
                continue
            if (
                func is not None
                and deferred_func is None
                and _is_lazy_value(value)
                and frame._reads_frame(value)
            ):
                deferred_func = func

            if sql_kwargs:
                # A callable's result reads the previewed frame.
                result = (
                    frame
                    if frame is not result
                    else result._assign_sql_columns(sql_kwargs)
                )
                sql_kwargs = {}
            if deferred_func is not None:
                op = LazyAssignCallable(alias, deferred_func)
            else:
                if isinstance(value, CaseWhenExpr):
                    # The planner segments a ColumnExpr through
                    # ExpressionEvaluator; a bare CaseWhenExpr would be
                    # serialized to SQL.
                    value = ColumnExpr(expr=value, datastore=result)
                op = LazyColumnAssignment(
                    alias, value, reads_frame=result._reads_frame(value)
                )
            # Later SQL runs on the materialized DataFrame, where computed
            # columns are real columns and must not be expanded again.
            result._computed_columns = {}
            result._add_lazy_op(op)

        if sql_kwargs:
            result = result._assign_sql_columns(sql_kwargs)

        return result

    def _assign_sql_columns(self, sql_kwargs) -> "DataStore":
        """Assign SQL-compatible expressions, all reading the current frame."""
        from .column_expr import ColumnExpr
        from .lazy_ops import LazyColumnAssignment, numpy_result_dtype

        result = self
        exprs = {
            alias: expr._expr if isinstance(expr, ColumnExpr) else expr
            for alias, expr in sql_kwargs.items()
        }
        input_dtypes = (
            result._column_numpy_dtypes()
            if any(isinstance(expr, ArithmeticExpression) for expr in exprs.values())
            else None
        )
        # Ensure we have a SQL source (create PythonTableFunction if needed)
        result._ensure_sql_source()

        # Columns after the pending lazy ops (selection, drop, rename,
        # earlier assigns), not the source's columns. Of an unreachable
        # source only the named ones are known: the others are kept by *.
        existing_columns = result._known_current_columns()
        existing_columns_set = set(existing_columns)
        columns_to_overwrite = set(sql_kwargs) & existing_columns_set

        # The SELECT reads the current columns, like any later lazy op; the
        # planner keeps it from sharing a SQL layer with an op whose column it
        # overwrites. _computed_columns keeps the fully resolved form for
        # consumers that expand computed columns in place (GROUP BY).
        expr_map = {}
        for alias, expr in exprs.items():
            if isinstance(expr, Expression):
                result._computed_columns[alias] = result._resolve_expr_dependencies(expr)
                expr_map[alias] = LazyColumnAssignment(
                    alias, expr, input_dtypes=input_dtypes
                ).get_sql_expression()
                if input_dtypes is not None and alias not in existing_columns_set:
                    # A later callable's value can read the new column
                    dtype = numpy_result_dtype(expr, input_dtypes)
                    if dtype is not None:
                        input_dtypes = {**input_dtypes, alias: dtype}

        # All values are evaluated against the frame before this step, so new
        # columns are selected before any column is overwritten. In one SELECT
        # a column's name refers to the expression that overwrites it, so an
        # overwrite that reads another overwritten column is computed under a
        # hidden name first, with the new columns.
        added = [alias for alias in sql_kwargs if alias not in existing_columns_set]
        hidden = {}
        def reads_other_overwrite(col):
            return _may_read(expr_map[col].columns_read(), columns_to_overwrite - {col})

        if any(reads_other_overwrite(col) for col in columns_to_overwrite):
            taken = existing_columns_set | set(added)
            for col in columns_to_overwrite:
                name, suffix = f"__{col}__", 1
                while name in taken:
                    name, suffix = f"__{col}_{suffix}__", suffix + 1
                taken.add(name)
                hidden[col] = name
        first = [expr_map[alias] for alias in added] + [
            expr_map[col].with_attrs(alias=name) for col, name in hidden.items()
        ]
        if first:
            result = result.select("*", *first)
        if columns_to_overwrite:
            # Expand '*' and replace columns in-place to preserve order
            result = result.select(
                *[
                    (Field(hidden[col], alias=col) if col in hidden else expr_map[col])
                    if col in columns_to_overwrite
                    else col
                    for col in existing_columns + added
                ]
            )
        return result

    def _is_aggregate_expr(self, expr) -> bool:
        """Check if an expression is an aggregate expression."""
        from .column_expr import ColumnExpr
        from .functions import AggregateFunction

        if isinstance(expr, ColumnExpr):
            expr = expr._expr

        if isinstance(expr, AggregateFunction):
            return True

        # Check if expression has aggregate function in its tree
        if hasattr(expr, "_func_name"):
            # Check registry for aggregate function
            from .function_registry import get_function_registry

            registry = get_function_registry()
            func_def = registry.get(expr._func_name)
            if func_def and func_def.func_type.name == "AGGREGATE":
                return True

        return False

    @immutable
    def sort(
        self,
        *fields: Union[str, Expression],
        ascending: Union[bool, List[bool]] = True,
        kind: str = "quicksort",
    ) -> "DataStore":
        """
        Sort results (ORDER BY clause).

        Args:
            *fields: Column names (strings) or Expression objects.
                     Also accepts a single list/tuple of field names for pandas compatibility.
            ascending: Sort direction (default: True). Can be a single bool for all columns,
                      or a list of bools matching the number of fields.
            kind: Sort algorithm - 'quicksort' (default, unstable), 'stable', or 'mergesort' (stable)
                  Matches pandas sort_values kind parameter behavior.

        Example:
            >>> ds.sort("name")
            >>> ds.sort("price", ascending=False)
            >>> ds.sort("name", kind='stable')  # Stable sort
            >>> ds.sort(ds.date, ds.amount, ascending=False)
            >>> ds.sort("category", "price", ascending=[True, False])  # Multi-column different directions
            >>> ds.sort(['name', 'age'])  # Also accepts list (pandas-style)
        """
        from .column_expr import ColumnExpr

        # Handle case where a single list/tuple is passed (pandas-style sort(['a', 'b']))
        if len(fields) == 1 and isinstance(fields[0], (list, tuple)):
            fields = tuple(fields[0])

        # Helper to get SQL-safe field representation
        def field_to_sql(f):
            if isinstance(f, str):
                return f
            if isinstance(f, ColumnExpr):
                return f._expr.to_sql() if hasattr(f._expr, "to_sql") else str(f._expr)
            if hasattr(f, "to_sql"):
                return f.to_sql()
            return str(f)

        # Normalize ascending to a list
        if isinstance(ascending, bool):
            ascending_list = [ascending] * len(fields)
        else:
            ascending_list = list(ascending)
            if len(ascending_list) != len(fields):
                raise ValueError(
                    f"Length of ascending ({len(ascending_list)}) != length of fields ({len(fields)})"
                )

        # Build description for explain()
        parts = []
        for f, asc in zip(fields, ascending_list):
            direction = "ASC" if asc else "DESC"
            parts.append(f"{field_to_sql(f)} {direction}")
        description = ", ".join(parts)

        # Record in lazy ops for correct execution order in explain()
        # Store fields, ascending (as list), and kind for DataFrame execution
        self._add_lazy_op(
            LazyRelationalOp(
                "ORDER BY",
                description,
                fields=list(fields),
                ascending=ascending_list,
                kind=kind,
            )
        )

        orderby_fields = []
        for field, asc in zip(fields, ascending_list):
            if isinstance(field, str):
                # Don't add table prefix for string fields
                field = Field(field)
            elif isinstance(field, ColumnExpr):
                # Extract underlying expression from ColumnExpr
                field = field._expr
            elif not isinstance(field, Expression):
                # Convert other types to Field
                field = Field(str(field))
            orderby_fields.append((field, asc))
        # Keys of an earlier sort break this sort's ties
        self._orderby_fields = merge_orderby_fields(self._orderby_fields, orderby_fields)

        # Store kind for SQL building
        self._orderby_kind = kind

        return self

    @immutable
    def orderby(
        self,
        *fields: Union[str, Expression],
        ascending: bool = True,
        kind: str = "quicksort",
    ) -> "DataStore":
        """
        Sort results (ORDER BY clause). Alias for sort().

        Args:
            *fields: Column names (strings) or Expression objects
            ascending: Sort direction (default: True)
            kind: Sort algorithm - 'quicksort' (default, unstable), 'stable', or 'mergesort' (stable)

        Example:
            >>> ds.orderby("name")
            >>> ds.orderby("price", ascending=False)
            >>> ds.orderby("name", kind='stable')  # Stable sort
            >>> ds.orderby(ds.date, ds.amount, ascending=False)
        """
        return self.sort(*fields, ascending=ascending, kind=kind)

    # Alias: order_by -> orderby
    order_by = orderby

    @immutable
    def limit(self, n: int) -> "DataStore":
        """Limit number of results."""
        # Record in lazy ops for correct execution order in explain()
        # Store limit_value for DataFrame execution
        self._add_lazy_op(LazyRelationalOp("LIMIT", str(n), limit_value=n))
        self._take_slice("LIMIT", n)
        return self

    @immutable
    def offset(self, n: int) -> "DataStore":
        """Skip first n results."""
        # Record in lazy ops for correct execution order in explain()
        # Store offset_value for DataFrame execution
        self._add_lazy_op(LazyRelationalOp("OFFSET", str(n), offset_value=n))
        self._take_slice("OFFSET", n)

    def _take_slice(self, op_type: str, n: int) -> None:
        """
        Record an ``op_type`` (LIMIT or OFFSET) of ``n`` rows in the flat
        state, applied to the rows the state selects (``compose_slice``).
        """
        self._offset_value, self._limit_value = compose_slice(
            self._offset_value, self._limit_value, op_type, n
        )

    @immutable
    def distinct(self, subset=None, keep="first") -> "DataStore":
        """
        Remove duplicate rows from the DataStore.

        For SQL sources, this adds DISTINCT to the query.
        For DataFrame sources, this uses drop_duplicates().

        Args:
            subset: Column label or sequence of labels to consider for duplicates.
                    If None, use all columns.
            keep: Which duplicates to keep ('first', 'last', False to drop all).

        Example:
            >>> ds.select("city").distinct()
            >>> ds.distinct(subset=['name', 'age'])
        """
        from .lazy_ops import LazyDistinct

        # Set SQL flag for SQL execution path
        if subset is not None:
            # Use LIMIT 1 BY for subset-based deduplication
            self._distinct_subset = list(subset) if pd.api.types.is_list_like(subset) else [subset]
        else:
            # Use SELECT DISTINCT for full-row deduplication
            self._distinct = True
        # Add lazy op for DataFrame execution path
        self._add_lazy_op(LazyDistinct(subset=subset, keep=keep))

    @immutable
    def having(self, condition: Union[Condition, str]) -> "DataStore":
        """
        Add HAVING clause for filtering aggregated results.

        Args:
            condition: Condition object or SQL string

        Example:
            >>> ds.groupby("city").having(Count("*") > 10)
        """
        if isinstance(condition, str):
            raise UnsupportedOperationError(
                operation="string condition",
                reason="string-based filter conditions are not yet implemented in SQL mode",
                suggestion="Use boolean expressions: ds[ds['col'] > 5] instead of ds['col > 5']",
            )

        if self._having_condition is None:
            self._having_condition = condition
        else:
            # Combine with existing condition using AND
            self._having_condition = self._having_condition & condition

    @immutable
    def as_(self, alias: str) -> "DataStore":
        """
        Set an alias for this DataStore (for use as subquery).

        Args:
            alias: Alias name

        Example:
            >>> subquery = ds.select('id', 'name').as_('sub')
            >>> main_ds.select('*').from_subquery(subquery)

        Returns:
            DataStore for chaining
        """
        self._alias = alias
        self._is_subquery = True

    def _bind_table_context(self, database: str, table: str) -> None:
        """
        Bind a table to this DataStore, setting up table_name and _table_function.

        Called by use() when a table argument is provided, so that
        _connection_mode='table' is consistent with the actual SQL source state.

        Args:
            database: Database name for the table.
            table: Table name to bind.
        """
        self.table_name = table

        # For remote sources, create table function so SQL generation works
        if self._remote_params and self.source_type:
            try:
                tf_kwargs = dict(self._remote_params)
                tf_kwargs["table"] = table
                if database and database != ":memory:":
                    tf_kwargs["database"] = database
                self._table_function = create_table_function(
                    self.source_type, **tf_kwargs
                )
            except Exception as e:
                self._logger.debug(
                    "_bind_table_context: table function creation failed: %s", e
                )

    def use(self, *args) -> "DataStore":
        """
        Set default schema, database, and/or table context.

        This sets defaults for subsequent operations like query() and ds["table"].
        Mutates the current DataStore and returns self for chaining.

        When called with a table argument (2 or 3 args), this also binds the
        table so that operations like head(), columns, etc. work immediately.

        Args:
            With 1 arg: use(database) - set default database
            With 2 args: use(database, table) - set database and table
            With 3 args: use(schema, database, table) - set all three

        Returns:
            self for method chaining

        Examples:
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", user="default", password="")
            >>> ds.use("production")
            >>> ds.query("SELECT * FROM users")  # uses production.users

            >>> ds.use("production", "users")  # set both and bind table
            >>> ds.columns  # now works

        Raises:
            ValueError: If wrong number of arguments provided
        """
        if len(args) == 0:
            raise ValueError("use() requires at least 1 argument")
        elif len(args) == 1:
            self._default_database = args[0]
            # Update connection mode: we now have a database
            if self._connection_mode == "connection":
                self._connection_mode = "database"
        elif len(args) == 2:
            self._default_database = args[0]
            self._default_table = args[1]
            # Update connection mode if we now have table
            if self._connection_mode == "connection":
                self._connection_mode = "database"
            if args[1]:
                self._connection_mode = "table"
                self._bind_table_context(args[0], args[1])
        elif len(args) == 3:
            self._default_schema = args[0]
            self._default_database = args[1]
            self._default_table = args[2]
            if args[2]:
                self._connection_mode = "table"
                self._bind_table_context(args[1], args[2])
        else:
            raise ValueError(
                "use() takes 1, 2, or 3 arguments (database), (database, table), or (schema, database, table)"
            )

        return self

    def use_database(self, database: str) -> "DataStore":
        """
        Set the default database context.

        This is a more explicit alternative to use(database). Sets the default
        database for subsequent operations like tables(), query(), and table selection.
        Mutates the current DataStore and returns self for chaining.

        Args:
            database: The database name to use as default

        Returns:
            self for method chaining

        Examples:
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", user="default", password="")
            >>> ds.use_database("production")
            >>> ds.tables()  # lists tables in production database
            ['users', 'orders', ...]

            >>> ds.use_database("staging").table("users")  # chaining
            <DataStore table=staging.users>

        Raises:
            ValueError: If database is None or empty string
        """
        if not database:
            raise ValueError("database cannot be None or empty")

        self._default_database = database

        # Update connection mode if we're in pure connection mode
        if self._connection_mode == "connection":
            self._connection_mode = "database"

        return self

    def databases(self) -> List[str]:
        """
        List all databases on the remote server.

        Returns:
            List of database names

        Raises:
            DataStoreError: If connection info is missing or source doesn't support metadata

        Example:
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", user="default", password="")
            >>> ds.databases()
            ['default', 'system', 'test_db']
        """
        adapter = self._get_adapter()
        sql = adapter.list_databases_sql()
        self._logger.debug(f"Listing databases: {sql}")
        result = self._execute_metadata_query(sql)
        return result["name"].tolist()

    def tables(self, database: str = None) -> List[str]:
        """
        List all tables in the specified database.

        Args:
            database: Database name. Uses default database if not specified.

        Returns:
            List of table names

        Raises:
            DataStoreError: If database is not specified and no default is set

        Example:
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", user="default", password="")
            >>> ds.tables("system")
            ['tables', 'databases', 'columns', ...]

            >>> ds.use("test_db")
            >>> ds.tables()  # uses default database
            ['users', 'orders']
        """
        adapter = self._get_adapter()

        # Use provided database or default
        database = database or self._default_database
        if database is None:
            from .exceptions import DataStoreError

            raise DataStoreError(
                "No database specified.\n"
                'Hint: Provide database argument: ds.tables("mydb"), '
                'or set default: ds.use("mydb")'
            )

        sql = adapter.list_tables_sql(database)
        self._logger.debug(f"Listing tables in {database}: {sql}")
        result = self._execute_metadata_query(sql)
        return result["name"].tolist()

    def _remote_describe(self, database: str = None, table: str = None) -> pd.DataFrame:
        """
        Get a remote table's schema (internal method).
        """
        adapter = self._get_adapter()

        database = database or self._default_database
        table = table or self._default_table

        if database is None:
            from .exceptions import DataStoreError

            raise DataStoreError(
                "No database specified.\n"
                'Hint: ds.describe("mydb", "mytable") or set default with ds.use("mydb")'
            )
        if table is None:
            from .exceptions import DataStoreError

            raise DataStoreError(
                "No table specified.\n"
                'Hint: ds.describe("mydb", "mytable") or set default with ds.use("mydb", "mytable")'
            )

        sql = adapter.describe_table_sql(database, table)
        self._logger.debug(f"Getting schema for {database}.{table}: {sql}")
        return self._execute_metadata_query(sql)

    def _remote_sql(self, query: str) -> "DataStore":
        """
        Execute SQL query against the remote database (internal method).

        Table names in FROM/JOIN clauses are automatically resolved to table functions.
        """
        import time

        self._require_connection_params()

        rewritten_sql = self._rewrite_table_references(query)
        self._logger.debug(f"Original SQL: {query}")
        self._logger.debug(f"Rewritten SQL: {rewritten_sql}")

        profiler = get_profiler()
        sql_preview = rewritten_sql[:80] + "..." if len(rewritten_sql) > 80 else rewritten_sql

        start = time.perf_counter()
        result_df = self._run_chdb_query(rewritten_sql, "DataFrame")
        elapsed_ms = (time.perf_counter() - start) * 1000

        with profiler.step(
            "Remote SQL Query", sql=sql_preview, duration_ms=elapsed_ms
        ):
            pass

        if is_profiling_enabled():
            profiler.log_report()

        return DataStore(result_df)

    # SQL keywords that must not be captured as table aliases.
    _SQL_ALIAS_KEYWORDS = (
        "WHERE|GROUP|ORDER|HAVING|LIMIT|UNION|INTERSECT|EXCEPT|ON|SET|INTO"
        "|VALUES|JOIN|LEFT|RIGHT|INNER|OUTER|CROSS|FULL|NATURAL|LATERAL"
        "|WINDOW|RETURNING|FOR|USING|WHEN|THEN|ELSE|END|CASE|SELECT|FROM"
        "|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|WITH|OFFSET|FETCH|AND|OR"
        "|NOT|IN|IS|LIKE|BETWEEN|EXISTS|ALL|ANY|SOME|PARTITION|OVER|ROWS"
        "|RANGE|UNBOUNDED|PRECEDING|FOLLOWING|CURRENT|ROW|SEMI|ANTI|GLOBAL"
        "|ARRAY|PREWHERE|FINAL|SAMPLE|FORMAT|SETTINGS"
    )

    def _rewrite_table_references(self, sql: str) -> str:
        """
        Rewrite table references in SQL to use table functions.

        Uses regex to find FROM/JOIN table references and replaces them
        with appropriate table function calls.

        Handles:
            - Simple names: FROM users
            - Qualified names: FROM db.users, FROM schema.db.users
            - Backtick-quoted names: FROM `my-table`, FROM `db`.`table`
            - Aliases: FROM users AS u, FROM users u
            - JOINs (all types): JOIN, LEFT JOIN, INNER JOIN, etc.
            - Subqueries: FROM (...) - preserved, inner tables rewritten
            - CTEs: WITH cte AS (...) SELECT FROM cte - cte not rewritten
            - UNION/INTERSECT/EXCEPT: both sides rewritten
            - Function calls: FROM numbers(10) - preserved

        Args:
            sql: Original SQL query

        Returns:
            SQL with table references replaced by table functions
        """
        import re

        adapter = self._get_adapter()

        # Extract CTE names so we don't rewrite references to them.
        cte_names = set()
        if re.search(r"\bWITH\b", sql, re.IGNORECASE):
            for m in re.finditer(r"(\w+)\s+AS\s*\(", sql, re.IGNORECASE):
                cte_names.add(m.group(1).lower())

        # Build the regex pattern.
        _BARE = r"[a-zA-Z_][\w]*"
        _DOTTED = rf"{_BARE}(?:\.{_BARE}){{0,2}}"
        _BACKTICK = r"`[^`]+`(?:\.`[^`]+`){0,2}"
        _KW = self._SQL_ALIAS_KEYWORDS

        pattern = (
            rf"\b(FROM|JOIN)\s+"
            rf"(?!{_BARE}\s*\()"  # not a function call
            rf"(?!\()"  # not a subquery
            rf'(?!")'  # not double-quoted identifier
            rf"({_BACKTICK}|{_DOTTED})"  # table reference
            rf"(\s+(?:AS\s+)?(?!(?:{_KW})\b)({_BARE}))?"  # optional alias
        )

        def replace_table_ref(match):
            keyword = match.group(1)  # FROM or JOIN
            table_ref = match.group(2)  # table reference (may include backticks)
            alias_part = match.group(3) or ""  # optional alias

            # Strip backticks
            clean_ref = table_ref.replace("`", "")

            # Skip CTE references
            if clean_ref.lower() in cte_names:
                return match.group(0)

            parts = clean_ref.split(".")

            if len(parts) == 1:
                # Just table name - use default database
                table = parts[0]
                database = self._default_database
                if database is None:
                    from .exceptions import DataStoreError

                    raise DataStoreError(
                        f"No database specified for table '{table}' in query.\n"
                        f'Hint: Use fully qualified name (db.table) or call ds.use("mydb") first.'
                    )
            elif len(parts) == 2:
                database, table = parts
            elif len(parts) == 3:
                # schema.db.table - combine schema.table for some DBs
                schema, database, table = parts
                table = f"{schema}.{table}"
            else:
                # Don't rewrite if we can't parse
                return match.group(0)

            table_func = adapter.build_table_function(database, table)
            return f"{keyword} {table_func}{alias_part}"

        return re.sub(pattern, replace_table_ref, sql, flags=re.IGNORECASE)

    def __getitem__(
        self, key: Union[int, slice, str, List[str]]
    ) -> Union["DataStore", "ColumnExpr", Any]:
        """
        Support various indexing operations for lazy evaluation.

        - str: Return ColumnExpr that shows actual values when displayed
        - list: Record column selection operation (lazy, returns copy to avoid modifying original)
        - slice: LIMIT/OFFSET (lazy SQL operation, modifies self)
        - Condition/ColumnExpr: Boolean indexing (filter rows, returns copy)

        Examples:
            >>> ds[:10]          # LIMIT 10
            >>> ds[10:]          # OFFSET 10
            >>> ds[10:20]        # LIMIT 10 OFFSET 10
            >>> ds['column']     # Returns ColumnExpr (displays like pandas Series)
            >>> ds['column'] - 1 # Returns ColumnExpr with computed values
            >>> ds[['col1', 'col2']]  # Select multiple columns (lazy, returns copy)
            >>> ds[ds['age'] > 18]    # Boolean indexing (filter, returns copy)
            >>> ds[(ds['a'] > 0) & (ds['b'] > 0)]  # Compound condition

        For remote connections in connection/database mode:
            >>> ds['mydb.users']  # Returns new DataStore bound to mydb.users table
            >>> ds['users']       # Returns new DataStore bound to users table (uses default db)
        """
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .pandas_col_compat import is_pandas_col_expression, translate_pandas_expression
        from copy import copy

        # Translate ``pd.col(...)`` keys to a chdb-ds expression node and
        # re-dispatch so the rest of __getitem__ handles ``ds[pd.col("x") > 5]``
        # exactly like ``ds[ds["x"] > 5]``.
        if is_pandas_col_expression(key):
            from .pandas_col_compat import PandasFallbackExpr

            translated = translate_pandas_expression(key)
            if isinstance(translated, PandasFallbackExpr):
                # Untranslatable pd.col chain (e.g. .astype, np.log) — route
                # as a pandas-only filter, same path as filter(PandasFallbackExpr).
                return self.filter(translated)
            if isinstance(translated, Condition):
                return self[translated]
            if isinstance(translated, Expression):
                # Bare ``pd.col("x")``: behave like ``ds["x"]``.
                if isinstance(translated, Field):
                    return self[translated.name]
                # ArithmeticExpression / Function with no column-selection
                # semantics in pandas; fall through and let the user wrap it
                # explicitly (e.g. inside .assign(...)).
                raise TypeError(
                    "DataStore.__getitem__ with a non-boolean pd.col expression is "
                    f"ambiguous: {key!r}. Use ds.assign(name=expr) or wrap as a "
                    "boolean condition."
                )

        # Handle table selection in connection/database mode
        if isinstance(key, str) and self._connection_mode in ("connection", "database"):
            # In connection/database mode, any string key is a table reference.
            # Dot notation ("db.table") and bare names ("table") both route here.
            # _select_table handles missing database by raising DataStoreError.
            return self._select_table(key)

        if isinstance(key, str):
            # Check if column is accessible (respects select() restrictions)
            # This matches pandas behavior: after select(['col1', 'col2']),
            # only col1 and col2 can be accessed.
            if not self._is_column_accessible(key):
                accessible = self._get_accessible_columns()
                raise KeyError(
                    f"Column '{key}' is not accessible. "
                    f"After select(), only these columns are available: {sorted(accessible) if accessible else '(none)'}. "
                    f"Either include '{key}' in your select() or access it before calling select()."
                )

            # Return ColumnExpr that wraps a Field and can execute
            # This allows pandas-like behavior: ds['col'] shows actual values
            # but ds['col'] > 18 still returns Condition for filtering
            #
            # NOTE: We always return Field(key) here, NOT the computed expression.
            # The computed expression is only resolved when:
            # 1. Building new expressions that reference this column (in _resolve_expr_dependencies)
            # 2. When generating SQL (in extract_clauses_from_ops)
            #
            # If we returned the computed expression here, it would break cases like:
            #   result = ds.assign(name_upper=ds['name'].str.upper())
            #   result['name_upper'].tolist()  # Would try to evaluate upper("name") on result
            #   # But result's DataFrame only has 'name_upper', not 'name'!
            return ColumnExpr(Field(key, source_table=self._join_table_name()), self)

        elif isinstance(key, tuple):
            # Tuple indexing: support for MultiIndex columns
            # In pandas, df[('level1', 'level2')] accesses a column with MultiIndex name
            # For DataStore, we delegate to pandas for MultiIndex column access
            df = self._execute()
            if key in df.columns:
                # Return the column as a Series wrapped in ColumnExpr-like behavior
                return df[key]
            else:
                raise KeyError(f"Column {key} not found in DataFrame")

        elif isinstance(key, (list, pd.Index)):
            # Multi-column selection or boolean mask indexing
            # Convert pandas Index to list if needed
            if isinstance(key, pd.Index):
                key = key.tolist()

            # Check if this is a boolean list (for row filtering, not column selection)
            if key and all(isinstance(x, (bool, np.bool_)) for x in key):
                # Boolean mask indexing: df[[True, False, True, ...]]
                from .lazy_ops import LazyBooleanMask

                result = copy(self) if getattr(self, "is_immutable", True) else self
                if result is not self:
                    result._cached_result = None
                    result._cache_version = 0
                    result._cached_at_version = -1
                    result._cache_timestamp = None
                result._add_lazy_op(LazyBooleanMask(key))
                return result

            # Check for empty list - return DataFrame with no columns
            if len(key) == 0:
                result = copy(self) if getattr(self, "is_immutable", True) else self
                if result is not self:
                    result._cached_result = None
                    result._cache_version = 0
                    result._cached_at_version = -1
                    result._cache_timestamp = None
                result._select_star = False
                result._add_lazy_op(
                    LazyRelationalOp(
                        op_type="SELECT", description="Select no columns", fields=[]
                    )
                )
                return result

            # Multi-column selection: use LazyRelationalOp(SELECT) for SQL pushdown
            # Create a copy to avoid modifying the original DataStore's _lazy_ops
            # This fixes the bug where df[['col1', 'col2']].head() would modify df
            result = copy(self) if getattr(self, "is_immutable", True) else self
            if result is not self:
                # Reset cache state for the new copy
                result._cached_result = None
                result._cache_version = 0
                result._cached_at_version = -1
                result._cache_timestamp = None
            # When explicitly selecting columns, reset _select_star since we no longer want all columns
            result._select_star = False
            # Use LazyRelationalOp(SELECT) so column selection can be pushed to SQL
            # This allows ds[['col1', 'col2']].sort_values('col1').head(10) to be
            # fully executed as SQL: SELECT col1, col2 FROM ... ORDER BY col1 LIMIT 10
            # Convert column names to strings for Field creation (handles int column names)
            fields = [Field(str(col) if isinstance(col, int) else col) for col in key]
            col_names = [str(col) if isinstance(col, int) else col for col in key]
            result._add_lazy_op(
                LazyRelationalOp(
                    op_type="SELECT",
                    description=f"Select columns: {', '.join(col_names)}",
                    fields=fields,
                )
            )
            return result

        elif isinstance(key, slice):
            # LIMIT/OFFSET - this is a SQL operation
            # Create a copy to avoid modifying the original DataStore (pandas-like behavior)
            start, stop, step = key.start, key.stop, key.step

            result = copy(self) if getattr(self, "is_immutable", True) else self
            if result is not self:
                # Reset cache state for the new copy
                result._cached_result = None
                result._cache_version = 0
                result._cached_at_version = -1
                result._cache_timestamp = None

            # Handle step slicing (e.g., ds[::2], ds[1::2], ds[::-1])
            if step is not None:
                from .lazy_ops import LazySliceStep

                result._add_lazy_op(LazySliceStep(start=start, stop=stop, step=step))
                return result

            # Handle negative indices - need to use pandas fallback as we don't know row count
            if (start is not None and start < 0) or (stop is not None and stop < 0):
                from .lazy_ops import LazySliceStep

                result._add_lazy_op(LazySliceStep(start=start, stop=stop, step=None))
                return result

            if stop is not None:
                if start is not None:
                    # ds[start:stop] -> LIMIT (stop-start) OFFSET start
                    limit_val = max(stop - start, 0)
                    result._take_slice("OFFSET", start)
                    result._take_slice("LIMIT", limit_val)
                    result._add_lazy_op(
                        LazyRelationalOp(
                            "OFFSET", f"OFFSET {start}", offset_value=start
                        )
                    )
                    result._add_lazy_op(
                        LazyRelationalOp(
                            "LIMIT", f"LIMIT {limit_val}", limit_value=limit_val
                        )
                    )
                else:
                    # ds[:stop] -> LIMIT stop
                    result._take_slice("LIMIT", stop)
                    result._add_lazy_op(
                        LazyRelationalOp("LIMIT", f"LIMIT {stop}", limit_value=stop)
                    )
            elif start is not None:
                # ds[start:] -> OFFSET start
                result._take_slice("OFFSET", start)
                result._add_lazy_op(
                    LazyRelationalOp("OFFSET", f"OFFSET {start}", offset_value=start)
                )
            return result

        elif isinstance(key, (Condition, ColumnExpr)):
            # Boolean indexing: filter rows like pandas df[condition]
            # Create a copy to avoid modifying the original DataStore
            result = copy(self) if getattr(self, "is_immutable", True) else self
            if result is not self:
                # Reset cache state for the new copy
                result._cached_result = None
                result._cache_version = 0
                result._cached_at_version = -1
                result._cache_timestamp = None
            return result.filter(key)

        elif isinstance(key, pd.Series):
            # Boolean Series indexing: df[pd.Series([True, False, True])]
            if key.dtype == bool or key.dtype == "boolean":
                from .lazy_ops import LazyBooleanMask

                result = copy(self) if getattr(self, "is_immutable", True) else self
                if result is not self:
                    result._cached_result = None
                    result._cache_version = 0
                    result._cached_at_version = -1
                    result._cache_timestamp = None
                result._add_lazy_op(LazyBooleanMask(key.tolist()))
                return result
            else:
                raise TypeError(
                    f"Boolean Series indexing requires boolean dtype, got {key.dtype}"
                )

        elif isinstance(key, np.ndarray):
            # Boolean ndarray indexing: df[np.array([True, False, True])]
            if key.dtype == bool or key.dtype == np.bool_:
                from .lazy_ops import LazyBooleanMask

                result = copy(self) if getattr(self, "is_immutable", True) else self
                if result is not self:
                    result._cached_result = None
                    result._cache_version = 0
                    result._cached_at_version = -1
                    result._cache_timestamp = None
                result._add_lazy_op(LazyBooleanMask(key.tolist()))
                return result
            else:
                raise TypeError(
                    f"Boolean ndarray indexing requires boolean dtype, got {key.dtype}"
                )

        elif isinstance(key, int):
            # Integer column name access: df[0] when column name is 0
            return ColumnExpr(
                Field(str(key), source_table=self._join_table_name()), self
            )

        elif callable(key):
            # Callable indexing: df[lambda x: x['a'] > 2]
            # Call the callable with self, then apply the result as indexing
            condition = key(self)
            # Recursively handle the result (could be Condition, ColumnExpr, list, etc.)
            return self[condition]

        else:
            # Check for LazyCondition (from isin/between) - needs late import
            from .lazy_result import LazyCondition

            if isinstance(key, LazyCondition):
                # Boolean indexing with LazyCondition
                result = copy(self) if getattr(self, "is_immutable", True) else self
                if result is not self:
                    result._cached_result = None
                    result._cache_version = 0
                    result._cached_at_version = -1
                    result._cache_timestamp = None
                return result.filter(key)

            raise TypeError(
                f"DataStore indices must be slices, strings, lists, or conditions, not {type(key).__name__}"
            )

    def table(self, *args) -> "DataStore":
        """
        Select a database/table and return a NEW DataStore (immutable operation).

        This method provides an unambiguous way to select tables, avoiding confusion
        with pandas-style column selection (ds["col"]) and row filtering (ds[condition]).

        Args:
            Single argument:
                table("db.table") - database and table in dot notation
                table("table") - just table name (uses default database from use())
            Two arguments:
                table("database", "table") - database and table separately
            Three arguments:
                table("schema", "database", "table") - full qualified name

        Returns:
            New DataStore bound to the specified table

        Raises:
            DataStoreError: If database cannot be determined

        Example:
            >>> ds = DataStore.from_clickhouse(host="localhost:9000", user="default", password="")
            >>> users = ds.table("production", "users")
            >>> # Or with dot notation:
            >>> users = ds.table("production.users")
            >>> # After use():
            >>> ds.use("production")
            >>> users = ds.table("users")
        """
        if len(args) == 1:
            # Single string: "table", "db.table", or "schema.db.table"
            return self._select_table(args[0])
        elif len(args) == 2:
            # database, table
            database, table = args
            return self._select_table(f"{database}.{table}")
        elif len(args) == 3:
            # schema, database, table
            schema, database, table = args
            return self._select_table(f"{schema}.{database}.{table}")
        else:
            raise ValueError(
                "table() takes 1, 2, or 3 arguments: "
                'table("db.table"), table("db", "table"), or table("schema", "db", "table")'
            )

    def _select_table(self, key: str) -> "DataStore":
        """
        Select a database/table and return a NEW DataStore (immutable operation).

        Internal method - use table() for the public API.

        Args:
            key: Table reference in format "table", "db.table", or "schema.db.table"

        Returns:
            New DataStore bound to the specified table

        Raises:
            DataStoreError: If database cannot be determined
        """
        from .exceptions import DataStoreError

        parts = key.split(".")

        schema = None
        database = None
        table = None

        if len(parts) == 1:
            # Just table name - need default database
            table = parts[0]
            database = self._default_database
            schema = self._default_schema
            if database is None:
                raise DataStoreError(
                    f"No database specified for table '{table}'.\n"
                    f'Hint: Use ds.table("{table}") after ds.use("mydb"), or use ds.table("mydb", "{table}") format.'
                )
        elif len(parts) == 2:
            database, table = parts
            schema = self._default_schema
        elif len(parts) == 3:
            schema, database, table = parts
        else:
            raise DataStoreError(
                f"Invalid table reference: '{key}'. Expected 'table', 'db.table', or 'schema.db.table'."
            )

        # Create new DataStore with table bound
        # Copy remote params and set database/table
        new_ds = DataStore(
            source=self.source_type,
            table=table,
            database=database,
            host=self._remote_params.get("host"),
            user=self._remote_params.get("user"),
            password=self._remote_params.get("password", ""),
            secure=self._remote_params.get("secure", False),
        )

        # Copy schema if present
        if schema:
            new_ds._default_schema = schema

        return new_ds

    @contextmanager
    def _target_server_context(
        self,
        host: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        secure: bool = False,
        as_clickhouse_target: bool = False,
    ):
        """Temporarily override ``_remote_params`` so downstream helpers
        (``_execute_remote_ddl``, ``_get_adapter``, etc.) operate against
        the specified target server instead of the source server.

        When nothing is overridden the context is a genuine no-op. *host*
        defaults to the source server, so an explicit *user*/*password* still
        applies against it even when *host* is omitted. Omitted *user*/
        *password* fall back to the *source* connection's credentials (a target
        on the same cluster usually shares them) — as the to_clickhouse /
        create_view / create_materialized_view docstrings promise; falling back
        to "default"/"" would silently break writeback whenever the source uses
        non-default credentials.

        ``as_clickhouse_target`` additionally overrides ``source_type`` to
        "clickhouse" for the duration. The writeback guard and adapter machinery
        are keyed on the *source* type; this makes them treat the explicitly
        given target as a ClickHouse server. Used by ``to_clickhouse`` when
        uploading a pure in-memory DataFrame (``source_type == "dataframe"``),
        whose only server in play is the target.
        """
        original = self._remote_params.copy()
        original_source_type = self.source_type
        # Omitted creds inherit the source connection's values. Use `or` (not a
        # dict default) so a source connection that stored user/password as
        # None — key present, value None — still resolves to valid auth
        # ("default"/"") instead of flowing a None through to the adapter as an
        # empty username.
        eff_user = user if user is not None else (original.get("user") or "default")
        eff_password = (
            password if password is not None else (original.get("password") or "")
        )

        if host is None:
            # No target host → stay on the source server. Always apply the
            # effective creds: eff_user/eff_password turn a source connection
            # that stored user/password as None into "default"/"" so
            # _get_adapter() can't emit an empty username, and an explicit
            # user/password override takes effect here too. When nothing
            # actually changes this remains a no-op (new_params == original).
            new_params = {**original, "user": eff_user, "password": eff_password}
            # Honor an explicit secure=True (switch the source connection to
            # TLS / remoteSecure) too. secure defaults to False and a bool can't
            # distinguish "omitted" from "explicit False", so only upgrade —
            # never silently downgrade a secure source connection.
            if secure:
                new_params["secure"] = True
        else:
            from .adapters import normalize_clickhouse_connection

            norm_host, norm_secure = normalize_clickhouse_connection(host, secure)
            new_params = {
                "host": norm_host,
                "user": eff_user,
                "password": eff_password,
                "secure": norm_secure,
            }

        self._remote_params = new_params
        if as_clickhouse_target:
            self.source_type = "clickhouse"
        try:
            yield
        finally:
            self._remote_params = original
            self.source_type = original_source_type

    def _require_connection_params(self):
        """
        Raise error if connection parameters are missing.

        Raises:
            DataStoreError: If host is not specified
        """
        if not self._remote_params.get("host"):
            from .exceptions import DataStoreError

            raise DataStoreError(
                "Cannot perform metadata operation - no connection info.\n"
                'Hint: DataStore(source="clickhouse", host="...", user="...", password="...")'
            )

    def _require_clickhouse_for_writeback(self) -> None:
        """Guard writeback to a ClickHouse connection.

        Writeback drives the remote server through ClickHouse-specific table
        functions (``remote(..., query=...)`` for DDL, ``Python(df)`` for
        uploads). For a non-ClickHouse source the adapter would emit
        ``mysql()`` / ``postgresql()`` / ... which don't accept the ``query=``
        form, surfacing as a confusing runtime error. Fail early and clearly
        instead.

        Pure-DataFrame stores (source_type == "dataframe") still reach this
        guard via create_view / create_materialized_view and are rejected here
        (a local df has no server-side SQL source for a view/MV definition).
        to_clickhouse handles them separately: it uploads the df to the
        explicit target and runs this guard with source_type overridden to
        "clickhouse" (see _target_server_context's as_clickhouse_target).
        """
        if (self.source_type or "").lower() not in _CLICKHOUSE_SOURCE_TYPES:
            raise QueryError(
                f"Writeback (to_clickhouse / create_view / "
                f"create_materialized_view) requires a ClickHouse connection, "
                f"but this DataStore's source is '{self.source_type}'. "
                f"Non-ClickHouse sources are not supported for writeback."
            )

    def _get_adapter(self) -> "SourceAdapter":
        """
        Get the appropriate adapter for the current source type.

        Returns:
            SourceAdapter instance for metadata operations

        Raises:
            DataStoreError: If source type doesn't support metadata operations
        """
        self._require_connection_params()
        return get_adapter(
            self.source_type,
            host=self._remote_params.get("host"),
            user=self._remote_params.get("user"),
            password=self._remote_params.get("password", ""),
            secure=self._remote_params.get("secure", False),
        )

    def _execute_metadata_query(self, sql: str) -> pd.DataFrame:
        """
        Execute a metadata query and return DataFrame.

        Uses chdb to execute the query with table functions.

        Args:
            sql: SQL query string (typically using table functions)

        Returns:
            pandas DataFrame with query results
        """
        import time

        profiler = get_profiler()
        sql_preview = sql[:80] + "..." if len(sql) > 80 else sql

        start = time.perf_counter()
        result = self._run_chdb_query(sql, "DataFrame")
        elapsed_ms = (time.perf_counter() - start) * 1000

        with profiler.step(
            "Metadata Query", sql=sql_preview, duration_ms=elapsed_ms
        ):
            pass

        return result

    def __iter__(self):
        """
        Iterate over column names.

        Matches pandas DataFrame behavior where iterating yields column names.

        Example:
            >>> for col in ds:
            ...     print(col)
        """
        return iter(self.columns)

    # ========== SQL Generation ==========

    def to_sql(
        self,
        quote_char: str = None,
        as_subquery: bool = False,
        execution_format: bool = False,
    ) -> str:
        """
        Generate SQL query: the SQL DataStore sends to the source.

        For a pipeline that runs as one SQL query this is that query, and it
        returns what ``to_pandas()`` returns. A pipeline with a pandas step
        between SQL steps (e.g. ``ds.select('a')[::2].limit(2)``) can't be
        one query: its SQL is the first step only, run on the source before
        the pandas steps and the SQL steps on their result. ``explain()``
        shows every step, and ``execute()`` runs the whole pipeline.

        SQL that reads a DataFrame source as ``__df__`` replays with
        ``Connection.query_df(sql, frame)``. When pandas runs first on the
        frame, that SQL is ``SELECT * FROM __df__``.

        Args:
            quote_char: Quote character for identifiers
            as_subquery: Whether to format as subquery with parentheses
            execution_format: If True, returns the SQL that _execute() runs
                             first against the source (including row order
                             preservation logic). When the plan has later
                             stages (pandas ops, or SQL run on the
                             intermediate DataFrame), those are not included.
                             If False (default), returns the same SQL with
                             the SETTINGS _execute() adds, except for a
                             pipeline the flat query-builder SQL renders
                             (select / filter / sort / limit calls), which
                             keeps that clean form.

        Returns:
            SQL query string
        """
        if quote_char is None:
            quote_char = self.quote_char

        # Handle different query types
        if self._delete_flag:
            sql = self._generate_delete_sql(quote_char)
        elif self._update_fields:
            sql = self._generate_update_sql(quote_char)
        elif self._insert_columns:
            sql = self._generate_insert_sql(quote_char)
        elif execution_format or not self._flat_sql_renders_pipeline():
            # The lazy-op plan as _execute() runs it; the default form also
            # carries the SETTINGS _execute() adds.
            result = self._plan_build_result(quote_char)
            if result is None:
                sql = self._generate_select_sql(quote_char)
            elif execution_format or result.has_settings:
                sql = result.sql
            else:
                sql = self._append_format_settings(result.sql)
        else:
            sql = self._generate_select_sql(quote_char)

        # Add subquery formatting
        if as_subquery or self._is_subquery:
            sql = f"({sql})"
            if self._alias:
                sql = f"{sql} AS {format_identifier(self._alias, quote_char)}"

        return sql

    def _generate_select_sql(self, quote_char: str) -> str:
        """Generate SELECT SQL."""
        parts = []

        # SELECT clause
        if self._select_fields:
            fields_sql = ", ".join(
                field.to_sql(quote_char=quote_char, with_alias=True)
                for field in self._select_fields
            )
            # If _select_star is True, prepend '*' to include all existing columns
            if self._select_star:
                fields_sql = f"*, {fields_sql}"
        else:
            fields_sql = "*"

        distinct_keyword = "DISTINCT " if self._distinct else ""
        parts.append(f"SELECT {distinct_keyword}{fields_sql}")

        # FROM clause
        if self._table_function:
            # Use table function instead of table name
            table_func_sql = self._table_function.to_sql(quote_char=quote_char)
            # Add alias for table function (required by ClickHouse for JOINs)
            alias = self._get_table_alias()
            parts.append(
                f"FROM {table_func_sql} AS {format_identifier(alias, quote_char)}"
            )
        elif self.table_name:
            parts.append(f"FROM {format_identifier(self.table_name, quote_char)}")

        # JOIN clauses
        if self._joins:
            for other_ds, join_type, join_condition in self._joins:
                # Generate JOIN clause
                join_keyword = join_type.value if join_type.value else ""
                if join_keyword:
                    join_clause = f"{join_keyword} JOIN"
                else:
                    join_clause = "JOIN"

                # Handle subquery joins
                if isinstance(other_ds, DataStore) and other_ds._is_subquery:
                    other_table = other_ds.to_sql(
                        quote_char=quote_char, as_subquery=True
                    )
                elif isinstance(other_ds, DataStore) and other_ds._table_function:
                    # Use table function for the joined table with alias
                    table_func_sql = other_ds._table_function.to_sql(
                        quote_char=quote_char
                    )
                    alias = other_ds._get_table_alias()
                    other_table = (
                        f"{table_func_sql} AS {format_identifier(alias, quote_char)}"
                    )
                else:
                    other_table = format_identifier(other_ds.table_name, quote_char)

                # Handle USING vs ON syntax
                if isinstance(join_condition, tuple) and join_condition[0] == "USING":
                    # USING (col1, col2, ...) syntax
                    columns = join_condition[1]
                    using_cols = ", ".join(
                        format_identifier(c, quote_char) for c in columns
                    )
                    parts.append(f"{join_clause} {other_table} USING ({using_cols})")
                else:
                    # ON condition syntax
                    condition_sql = join_condition.to_sql(quote_char=quote_char)
                    parts.append(f"{join_clause} {other_table} ON {condition_sql}")

        # WHERE clause
        if self._where_condition:
            where_sql = self._where_condition.to_sql(quote_char=quote_char)
            parts.append(f"WHERE {where_sql}")

        # GROUP BY clause
        if self._groupby_fields:
            groupby_sql = ", ".join(
                field.to_sql(quote_char=quote_char) for field in self._groupby_fields
            )
            parts.append(f"GROUP BY {groupby_sql}")

        # HAVING clause
        if self._having_condition:
            having_sql = self._having_condition.to_sql(quote_char=quote_char)
            parts.append(f"HAVING {having_sql}")

        # ORDER BY clause
        if self._orderby_fields:
            orderby_parts = []
            for field, ascending in self._orderby_fields:
                field_sql = field.to_sql(quote_char=quote_char)
                direction = "ASC" if ascending else "DESC"
                orderby_parts.append(f"{field_sql} {direction}")
            parts.append(f"ORDER BY {', '.join(orderby_parts)}")

        # LIMIT 1 BY clause (for drop_duplicates with subset)
        # Must come before LIMIT/OFFSET per ClickHouse SQL syntax
        if self._distinct_subset:
            limit_by_cols = ", ".join(
                format_identifier(c, quote_char) for c in self._distinct_subset
            )
            parts.append(f"LIMIT 1 BY {limit_by_cols}")

        # LIMIT clause
        if self._limit_value is not None:
            parts.append(f"LIMIT {self._limit_value}")

        # OFFSET clause
        if self._offset_value is not None:
            parts.append(f"OFFSET {self._offset_value}")

        # Add format settings if present
        if self._format_settings:
            settings_parts = []
            for key, value in self._format_settings.items():
                if isinstance(value, str):
                    escaped = value.replace("\\", "\\\\").replace("'", "''")
                    settings_parts.append(f"{key}='{escaped}'")
                else:
                    settings_parts.append(f"{key}={value}")
            parts.append(f"SETTINGS {', '.join(settings_parts)}")

        return " ".join(parts)

    @staticmethod
    def _format_insert_value(value, quote_char: str = '"') -> str:
        """Format a single value for INSERT SQL.

        Handles None, NaN, NaT, bool, str, datetime, Expression, and numeric types.
        """
        if value is None:
            return "NULL"
        # Check for pandas NA-like values (NaN, NaT, pd.NA)
        try:
            if pd.isna(value):
                return "NULL"
        except (TypeError, ValueError):
            # pd.isna() can raise for non-scalar types
            pass
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, str):
            escaped = value.replace("\\", "\\\\").replace("'", "''")
            return f"\'{escaped}\'"
        if isinstance(value, datetime):
            return f"\'{value.strftime('%Y-%m-%d %H:%M:%S')}\'"
        if isinstance(value, date):
            return f"\'{value.strftime('%Y-%m-%d')}\'"
        if isinstance(value, Expression):
            return value.to_sql(quote_char=quote_char)
        return str(value)

    def _generate_insert_sql(self, quote_char: str) -> str:
        """Generate INSERT SQL (ClickHouse style)."""
        # Determine target (table function or table name)
        if self._table_function:
            if not self._table_function.can_write:
                raise QueryError(
                    f"Table function '{self.source_type}' does not support writing. "
                    f"Read-only table functions: mongodb, sqlite, iceberg, deltaLake, hudi, numbers, generateRandom"
                )
            target = (
                f"TABLE FUNCTION {self._table_function.to_sql(quote_char=quote_char)}"
            )
        elif self.table_name:
            target = format_identifier(self.table_name, quote_char)
        else:
            raise QueryError("Table name or table function required for INSERT")

        parts = [f"INSERT INTO {target}"]

        # Columns
        if self._insert_columns:
            columns_sql = ", ".join(
                format_identifier(col, quote_char) for col in self._insert_columns
            )
            parts.append(f"({columns_sql})")

        # VALUES or SELECT
        if self._insert_select is not None:
            # INSERT INTO ... SELECT ...
            select_sql = self._insert_select.to_sql(quote_char=quote_char)
            parts.append(select_sql)
        elif self._insert_values:
            # INSERT INTO ... VALUES ...
            values_parts = []
            for row in self._insert_values:
                row_values = [self._format_insert_value(v, quote_char) for v in row]
                values_parts.append(f"({', '.join(row_values)})")
            parts.append(f"VALUES {', '.join(values_parts)}")
        else:
            raise QueryError("INSERT query requires either VALUES or SELECT")

        return " ".join(parts)

    def _generate_update_sql(self, quote_char: str) -> str:
        """Generate UPDATE SQL (ClickHouse style: ALTER TABLE ... UPDATE ...)."""
        if not self.table_name:
            raise QueryError("Table name required for UPDATE")

        if not self._update_fields:
            raise QueryError("UPDATE query requires at least one field to update")

        parts = [f"ALTER TABLE {format_identifier(self.table_name, quote_char)}"]

        # UPDATE clause
        update_parts = []
        for field_name, value in self._update_fields:
            field_sql = format_identifier(field_name, quote_char)

            if value is None:
                value_sql = "NULL"
            elif isinstance(value, bool):
                value_sql = "1" if value else "0"
            elif isinstance(value, str):
                escaped = value.replace("\\", "\\\\").replace("'", "''")
                value_sql = f"'{escaped}'"
            elif isinstance(value, Expression):
                value_sql = value.to_sql(quote_char=quote_char)
            else:
                value_sql = str(value)

            update_parts.append(f"{field_sql}={value_sql}")

        parts.append(f"UPDATE {', '.join(update_parts)}")

        # WHERE clause
        if self._where_condition:
            where_sql = self._where_condition.to_sql(quote_char=quote_char)
            parts.append(f"WHERE {where_sql}")

        return " ".join(parts)

    def _generate_delete_sql(self, quote_char: str) -> str:
        """Generate DELETE SQL (ClickHouse style: ALTER TABLE ... DELETE WHERE ...)."""
        if not self.table_name:
            raise QueryError("Table name required for DELETE")

        parts = [f"ALTER TABLE {format_identifier(self.table_name, quote_char)}"]
        parts.append("DELETE")

        # WHERE clause (required for ClickHouse DELETE)
        if self._where_condition:
            where_sql = self._where_condition.to_sql(quote_char=quote_char)
            parts.append(f"WHERE {where_sql}")
        else:
            raise QueryError(
                "ClickHouse DELETE requires WHERE clause. Use WHERE 1=1 to delete all rows."
            )

        return " ".join(parts)

    # ========== Dynamic Field Access ==========

    # List of special attribute names that should not be treated as column names
    _RESERVED_ATTRS = frozenset(
        {
            "is_immutable",
            "is_mutable",
            "is_copy",
            "is_view",
            "config",
            "index",
            "columns",
            "values",
            "dtypes",
            "shape",
            "size",
            "ndim",
            "empty",
            "T",
            "axes",
            "to_pandas",  # Prevent being treated as column name
            "to_df",
        }
    )

    @ignore_copy
    def __getattr__(self, name: str):
        """
        Support dynamic field access: ds.column_name

        Returns a ColumnExpr that displays actual values like pandas.

        Example:
            >>> ds.age        # Shows actual values (like pandas Series)
            >>> ds.age > 18   # Returns Condition for filtering
            >>> ds.age - 10   # Returns ColumnExpr with computed values

        Note:
            Dynamic field access does NOT add table prefix by default.
            join() qualifies the columns of its ON condition with the name of
            the table they were taken from, so ds1.id == ds2.id compares the
            two tables' columns.
        """
        from .column_expr import ColumnExpr

        # Avoid infinite recursion for private attributes
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        # Don't treat reserved/special attributes as column names
        if name in self._RESERVED_ATTRS:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        # Return ColumnExpr that wraps a Field and can execute
        return ColumnExpr(Field(name, source_table=self._join_table_name()), self)

    # ========== Copy Support ==========

    def __copy__(self) -> "DataStore":
        """Create a shallow copy (note: less important now without strict immutability)."""
        new_ds = type(self).__new__(type(self))
        new_ds.__dict__.update(self.__dict__)

        # Copy mutable collections
        new_ds._select_fields = self._select_fields.copy()
        new_ds._joins = self._joins.copy()
        new_ds._groupby_fields = self._groupby_fields.copy()
        new_ds._orderby_fields = self._orderby_fields.copy()
        new_ds._insert_columns = self._insert_columns.copy()
        new_ds._insert_values = self._insert_values.copy()
        new_ds._update_fields = self._update_fields.copy()
        new_ds._format_settings = self._format_settings.copy()
        new_ds._lazy_ops = self._lazy_ops.copy()  # Copy lazy operations

        # Metadata memo (probe/count) is keyed by _cache_version and is a pure
        # function of THIS pipeline; a derived pipeline must start empty rather
        # than share/inherit the parent's answers (two children of a common
        # ancestor can otherwise collide on the same version key).
        new_ds._metadata_memo = {}
        new_ds._frozen_lineage = None
        new_ds._frozen_origin = None
        new_ds._frozen_memo = None

        # Copy operation history
        if hasattr(self, "_operation_history"):
            new_ds._operation_history = self._operation_history.copy()

        # Share connection, executor, and table_function (not deep copied)

        return new_ds

    # ========== Built-in Methods ==========

    def __len__(self) -> int:
        """
        Return the number of rows in the DataStore.

        This method efficiently uses SQL COUNT(*) when possible, falling back to
        execution only when necessary (e.g., after pandas operations).

        This enables using len(ds) on DataStore objects.

        Example:
            >>> ds = DataStore.from_file("large_data.parquet")
            >>> row_count = len(ds.filter(ds.age > 18))  # Uses SQL COUNT(*)
        """
        # Use SQL-based count_rows() for efficiency
        return self.count_rows()

    def __array__(self, dtype=None, copy=None):
        """
        NumPy array interface for compatibility with numpy functions.

        This allows DataStore to be used directly with numpy functions like:
        - np.array(ds)
        - np.mean(ds)
        - np.sum(ds)

        Args:
            dtype: Optional dtype for the resulting array
            copy: If True, ensure the returned array is a copy (numpy 2.0+)

        Returns:
            numpy array representation of the DataFrame

        Example:
            >>> ds = DataStore.from_file("data.csv")
            >>> arr = np.array(ds)  # Convert entire DataFrame to array
            >>> mean = np.mean(ds)  # Compute mean across all values
        """
        import numpy as np

        df = self._execute()
        if isinstance(df, pd.DataFrame):
            # Use to_numpy() to handle categorical/extension dtypes
            arr = df.to_numpy()
        elif isinstance(df, pd.Series):
            arr = df.to_numpy()
        elif df is None:
            arr = np.array([])
        else:
            arr = np.array(df)

        if dtype is not None:
            arr = arr.astype(dtype)
        # Handle copy parameter for numpy 2.0+ compatibility
        if copy:
            arr = np.array(arr, copy=True)
        return arr

    def __dataframe__(self, nan_as_null: bool = False, allow_copy: bool = True):
        """
        DataFrame Interchange Protocol implementation.

        This enables DataStore to be used directly with libraries that support
        the DataFrame Interchange Protocol (e.g., seaborn, plotly, altair).

        Instead of:
            seaborn.countplot(x="col", data=ds.to_df())

        You can now write:
            seaborn.countplot(x="col", data=ds)

        Args:
            nan_as_null: Whether to convert NaN values to null (default: False)
            allow_copy: Whether to allow copying the data (default: True)

        Returns:
            DataFrame interchange object from the underlying pandas DataFrame

        Example:
            >>> import seaborn as sns
            >>> ds = DataStore.from_file("data.csv")
            >>> sns.countplot(x="Survived", hue="Sex", data=ds)  # Works directly!
        """
        df = self._execute()
        return df.__dataframe__(nan_as_null=nan_as_null, allow_copy=allow_copy)

    # ========== String Representation ==========

    def __str__(self) -> str:
        """
        Return string representation - triggers execution.

        This is called by print().
        If we have any operations (SQL or lazy), executes and shows the DataFrame.
        For connection-level DataStore, shows connection info with masked password.
        """
        # Connection-level mode - show connection info
        if (
            self._connection_mode in ("connection", "database")
            and not self._has_sql_state()
            and not self._lazy_ops
        ):
            return self._connection_repr()

        # If we have operations, execute and show the DataFrame
        if self._has_sql_state() or self._lazy_ops:
            try:
                df = self._execute()
                return str(df)
            except Exception as e:
                return f"DataStore (execution failed: {e})"

        # Fallback: show basic info
        return f"DataStore(source_type={self.source_type!r}, table={self.table_name!r})"

    def __repr__(self) -> str:
        """
        Return repr representation - triggers execution.

        This is called in Jupyter/REPL when displaying the object.
        If we have operations, executes and shows the DataFrame.
        For connection-level DataStore, shows connection info with masked password.
        """
        # Connection-level mode - show connection info
        if (
            self._connection_mode in ("connection", "database")
            and not self._has_sql_state()
            and not self._lazy_ops
        ):
            return self._connection_repr()

        # If we have operations, execute and show the DataFrame
        if self._has_sql_state() or self._lazy_ops:
            try:
                df = self._execute()
                return repr(df)
            except Exception as e:
                # If execution fails, show error info
                return f"DataStore(execution failed: {e})"

        # Fallback: show basic info
        parts = [f"DataStore(source_type={self.source_type!r}"]
        if self.table_name:
            parts.append(f", table={self.table_name!r}")
        if self._table_function:
            parts.append(", table_function=True")
        parts.append(")")
        return "".join(parts)

    def _repr_html_(self) -> str:
        """
        Return HTML representation for Jupyter - triggers execution.

        This method is automatically called by Jupyter when displaying the object.
        """
        import html

        # Connection-level mode - show connection info
        if (
            self._connection_mode in ("connection", "database")
            and not self._has_sql_state()
            and not self._lazy_ops
        ):
            return f"<pre>{html.escape(self._connection_repr())}</pre>"

        # If we have operations, execute and show the DataFrame
        if self._has_sql_state() or self._lazy_ops:
            try:
                df = self._execute()
                return df._repr_html_()
            except Exception as e:
                # If execution fails, show error in HTML
                return f"<div><strong>DataStore</strong> (execution failed: {html.escape(str(e))})</div>"

        # Fallback: show basic info in HTML
        info_html = "<div><strong>DataStore</strong><br>"
        info_html += f"Source type: {html.escape(self.source_type or '')}<br>"
        if self.table_name:
            info_html += f"Table: {html.escape(self.table_name)}<br>"
        if self._table_function:
            info_html += "Using table function<br>"
        info_html += "</div>"
        return info_html

    def _connection_repr(self) -> str:
        """
        Generate repr string for connection-level DataStore with masked sensitive fields.

        Returns:
            String like: DataStore(source='clickhouse', host='localhost:9000', user='default', password='***')
        """
        parts = [f"DataStore(source={self.source_type!r}"]

        # Add remote params with masking
        for key, value in self._remote_params.items():
            if value is not None:
                # Mask sensitive fields
                if key.lower() in self._SENSITIVE_FIELDS:
                    parts.append(f", {key}={self._MASKED_VALUE!r}")
                else:
                    parts.append(f", {key}={value!r}")

        # Show default database if set
        if self._default_database:
            parts.append(f", database={self._default_database!r}")

        # Show default table if set
        if self._default_table:
            parts.append(f", table={self._default_table!r}")

        parts.append(")")
        return "".join(parts)
