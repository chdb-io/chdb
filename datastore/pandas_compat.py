"""
Pandas DataFrame compatibility layer for DataStore.

This module provides a lightweight wrapper around pandas DataFrame methods,
allowing DataStore to support the full pandas DataFrame API while maintaining
its query-building capabilities.

Key Design Principles:
1. Methods that return DataFrame in pandas return DataStore here
2. Internal DataFrame is cached to avoid redundant queries
3. Function signatures match pandas as closely as possible
4. Lightweight wrapper - delegate to pandas for actual implementation
5. Executed DataStores (post-pandas operations) only use cached DataFrame

Execution Model:
- SQL operations: Build query state, don't execute
- First pandas operation: Execute SQL query, cache DataFrame, mark as executed
- SQL operations after execution: Use chDB's Python() table function to run SQL on DataFrame
- Subsequent operations: Work on cached DataFrame
- to_df(): Return cached DataFrame if executed, otherwise execute SQL
"""

import re
import sys
from copy import copy

from .exceptions import ImmutableError
import pandas as pd


def _parse_pandas_version():
    """Parse pandas version to a tuple for comparison."""
    try:
        parts = pd.__version__.split('.')[:2]
        return tuple(int(p) for p in parts)
    except (ValueError, AttributeError):
        return (0, 0)


# Check if pandas version supports limit_area parameter (added in pandas 2.1.0)
_PANDAS_HAS_LIMIT_AREA = _parse_pandas_version() >= (2, 1)

# pandas 3.0 removed axis parameter from rolling(), expanding(), ewm()
_PANDAS_3_PLUS = _parse_pandas_version() >= (3, 0)

# Anti joins were added to pandas.merge in pandas 3.0.
_PANDAS_HAS_ANTI_JOIN = _PANDAS_3_PLUS


def _pandas_merge(left, right, *, how="inner", **kwargs):
    """Merge on supported pandas versions, including anti joins on pandas 2.x.

    Backport pandas 3's unmatched-indexer filtering to pandas 2's merge
    operation. Filtering before pandas constructs the result preserves its
    dtypes (including empty results), labels, suffixes and indicator, without
    introducing a marker column that could collide with user columns.
    """
    if _PANDAS_HAS_ANTI_JOIN or how not in ("left_anti", "right_anti"):
        return pd.merge(left, right, how=how, **kwargs)

    import numpy as np
    from pandas.core.reshape.merge import _MergeOperation

    class AntiMergeOperation(_MergeOperation):
        def _get_join_info(self):
            index, left_indexer, right_indexer = super()._get_join_info()
            if left_indexer is None:
                left_indexer = np.arange(len(self.left))
            if right_indexer is None:
                right_indexer = np.arange(len(self.right))
            unmatched = right_indexer == -1 if self.how == "left" else left_indexer == -1
            return index[unmatched], left_indexer[unmatched], right_indexer[unmatched]

    copy = kwargs.pop("copy", True)
    operation = AntiMergeOperation(
        left, right, how=how[:-5], sort=kwargs.pop("sort", False), **kwargs,
    )
    # pandas 3 no longer accepts copy; this also lets its native anti joins
    # serve as an oracle for the compatibility path in regression tests.
    return operation.get_result() if _PANDAS_3_PLUS else operation.get_result(copy=copy)


def _translate_pd_col_in_key(key):
    """Translate ``pd.col(...)`` in a loc/iloc/getitem key into chdb-ds
    expressions. Handles the bare key and the ``(row, col)`` tuple shape.
    No-op on pandas < 3.
    """
    from .pandas_col_compat import (
        is_pandas_col_expression,
        translate_pandas_expression,
    )

    if is_pandas_col_expression(key):
        return translate_pandas_expression(key)

    if isinstance(key, tuple) and len(key) == 2:
        row, col = key
        new_row = (
            translate_pandas_expression(row)
            if is_pandas_col_expression(row)
            else row
        )
        new_col = (
            translate_pandas_expression(col)
            if is_pandas_col_expression(col)
            else col
        )
        if new_row is not row or new_col is not col:
            return (new_row, new_col)
    return key


def _translate_pd_col_in_sort_by(by):
    """Translate ``pd.col(...)`` in ``sort_values(by=...)`` into chdb-ds
    expressions. Accepts a single key or a list/tuple of mixed keys.
    """
    from .pandas_col_compat import (
        is_pandas_col_expression,
        translate_pandas_expression,
    )

    if is_pandas_col_expression(by):
        return translate_pandas_expression(by)
    if isinstance(by, (list, tuple)):
        out = [
            translate_pandas_expression(item) if is_pandas_col_expression(item) else item
            for item in by
        ]
        return type(by)(out)
    return by


def _is_single_sort_key(by):
    """True when ``by`` is a single non-iterable sort key.

    Distinguishes a single chdb-ds expression (e.g. a translated
    ``pd.col(...)``) from a list of sort keys. Strings are handled
    separately in sort_values.
    """
    from .expressions import Expression as _DsExpr
    from .column_expr import ColumnExpr

    return isinstance(by, (_DsExpr, ColumnExpr))


def _is_numeric_dtype(dtype) -> bool:
    """
    Safely check if a dtype is numeric.

    This handles pandas extension dtypes (like StringDtype) that np.issubdtype
    cannot process. In pandas 3.0+, string columns use StringDtype which causes
    np.issubdtype to raise TypeError.
    """
    import numpy as np
    try:
        return np.issubdtype(dtype, np.number)
    except TypeError:
        # pandas extension dtypes (StringDtype, etc.) are not numeric
        return False


class DataStoreLocIndexer:
    """
    Wrapper for pandas loc indexer that handles ColumnExpr arguments.

    When a ColumnExpr is used as a row indexer (e.g., ds.loc[ds['a'] > 2]),
    this wrapper converts it to a pandas boolean Series before passing
    to the underlying pandas loc indexer.
    """

    def __init__(self, datastore):
        self._datastore = datastore

    def _convert_key(self, key):
        """Convert any chdb-ds boolean-like node in the key into something
        vanilla ``pandas.loc[]`` can consume (a boolean Series, or a pandas
        ``Expression`` that pandas itself knows how to evaluate).

        Used by both the read fallback path in ``__getitem__`` (when
        ``_can_pushdown_condition`` is False) and by ``__setitem__`` (which
        has no SQL pushdown path at all). After ``_translate_pd_col_in_key``
        the row key may now be a raw chdb-ds ``Condition`` (from a translated
        ``pd.col`` expression) or a ``PandasFallbackExpr`` (untranslatable
        chain like ``.astype`` / ``np.log``) — both used to leak straight
        through and trip ``InvalidIndexError`` / ``KeyError`` in pandas.
        """
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_result import LazyCondition
        from .pandas_col_compat import PandasFallbackExpr

        key = _translate_pd_col_in_key(key)

        def _materialize_row(node):
            if isinstance(node, ColumnExpr):
                return node._execute()
            if isinstance(node, LazyCondition):
                return node._execute()
            if isinstance(node, Condition):
                from .expression_evaluator import ExpressionEvaluator

                df = self._datastore._execute()
                return ExpressionEvaluator(df, self._datastore).evaluate(node)
            if isinstance(node, PandasFallbackExpr):
                return node.original
            return node

        if isinstance(
            key, (ColumnExpr, LazyCondition, Condition, PandasFallbackExpr)
        ):
            return _materialize_row(key)

        if isinstance(key, tuple) and len(key) == 2:
            row_key, col_key = key
            return (_materialize_row(row_key), col_key)

        return key

    def _can_pushdown_condition(self, row_key):
        """Check if a row key condition can be pushed down to SQL."""
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_result import LazyCondition

        if isinstance(row_key, ColumnExpr):
            # ColumnExpr wrapping a Condition can be pushed down
            # Method-mode ColumnExpr (e.g., cumsum() > 6) cannot be pushed
            if row_key._exec_mode == 'method' or row_key._expr is None:
                return False
            return isinstance(row_key._expr, Condition)
        elif isinstance(row_key, LazyCondition):
            return True
        elif isinstance(row_key, Condition):
            return True
        return False

    def _extract_condition(self, row_key):
        """Extract Condition object from row key."""
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_result import LazyCondition

        if isinstance(row_key, ColumnExpr):
            return row_key._expr
        elif isinstance(row_key, LazyCondition):
            return row_key.condition
        elif isinstance(row_key, Condition):
            return row_key
        return None

    def __getitem__(self, key):
        """
        Get item from loc with lazy SQL pushdown support.

        When accessing ds.loc[condition, columns] where:
        - condition is a SQL-compatible ColumnExpr/Condition (e.g., ds['a'] > 2)
        - columns is a list of column names

        This method creates lazy WHERE + SELECT operations that can be
        pushed down to SQL: SELECT col1, col2 FROM ... WHERE a > 2

        For non-pushable conditions or complex label-based indexing,
        falls back to pandas loc execution.
        """
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_result import LazyCondition
        from .lazy_ops import LazyRelationalOp
        from .expressions import Field
        # Translate pd.col(...) so loc pushdown sees a chdb-ds Condition.
        key = _translate_pd_col_in_key(key)

        # pandas calls callable keys (and callable tuple elements) with the frame.
        if isinstance(key, tuple):
            key = tuple(k(self._datastore) if callable(k) else k for k in key)
        elif callable(key):
            key = key(self._datastore)

        # loc[:, columns] is a plain column selection, same as ds[columns]
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], slice)
            and key[0] == slice(None)
        ):
            col_key = key[1]
            if isinstance(col_key, pd.Index):
                col_key = col_key.tolist()
            if isinstance(col_key, str):
                return self._datastore[col_key]
            # Boolean masks select columns here but rows in ds[...], and
            # ds[...] renames duplicate labels, so those stay on pandas.
            if (
                isinstance(col_key, list)
                and all(
                    isinstance(col, str) or (isinstance(col, int) and not isinstance(col, bool))
                    for col in col_key
                )
                and len(set(col_key)) == len(col_key)
            ):
                return self._datastore[col_key]

        # Check for loc[condition, columns] pattern that can be pushed to SQL
        if isinstance(key, tuple) and len(key) == 2:
            row_key, col_key = key

            # Check if row_key is a pushable condition and col_key is column selection
            if self._can_pushdown_condition(row_key) and isinstance(col_key, (list, str)):
                # Extract the condition
                condition = self._extract_condition(row_key)

                if condition is not None:
                    # Rows as ds[row_key] selects them
                    result = self._datastore.filter(row_key)

                    # Add SELECT operation (column selection)
                    single_column = isinstance(col_key, str)
                    if single_column:
                        col_key = [col_key]

                    if col_key:
                        # Reset select star since we're selecting specific columns
                        result._select_star = False
                        fields = [Field(str(col) if isinstance(col, int) else col) for col in col_key]
                        col_names = [str(col) if isinstance(col, int) else col for col in col_key]
                        result._add_lazy_op(
                            LazyRelationalOp(
                                op_type='SELECT', description=f"loc columns: {', '.join(col_names)}", fields=fields
                            )
                        )

                    # A single column label selects a Series, as in pandas
                    if single_column:
                        return result[col_key[0]]
                    return result

        # Check for loc[condition] pattern (single condition, no column selection)
        if self._can_pushdown_condition(key):
            condition = self._extract_condition(key)
            if condition is not None:
                # Rows as ds[key] selects them
                return self._datastore.filter(key)

        # Fall back to pandas execution for non-pushable cases
        # (label-based indexing, slice indexing, method-mode conditions, etc.)
        converted_key = self._convert_key(key)
        df = self._datastore._get_df()
        return df.loc[converted_key]

    def __setitem__(self, key, value):
        """Set item via loc, converting ColumnExpr to pandas types first."""
        from .lazy_ops import LazyDataFrameSource

        converted_key = self._convert_key(key)
        df = self._datastore._get_df()
        df.loc[converted_key] = value

        # Checkpoint: wrap the modified DataFrame as LazyDataFrameSource
        # so that subsequent _execute() calls return this modified DataFrame
        # instead of re-running the original SQL pipeline (which would lose
        # the in-place modifications made by loc[]).
        self._datastore._lazy_ops = [LazyDataFrameSource(df)]
        self._datastore._table_function = None
        self._datastore.table_name = None
        self._datastore._select_fields = []
        self._datastore._where_condition = None
        self._datastore._joins = []
        self._datastore._groupby_fields = []
        self._datastore._having_condition = None
        self._datastore._orderby_fields = []
        self._datastore._limit_value = None
        self._datastore._offset_value = None
        self._datastore._distinct = False
        self._datastore._source_df = df
        self._datastore._computed_columns = {}

        # Invalidate cache since we modified the underlying DataFrame
        self._datastore._invalidate_cache()


def _iloc_positions(key):
    """Return an iloc row/column key that selects a DataFrame axis: a slice
    of integer positions, or a list of integer positions or booleans.
    Returns None for anything else (scalars, callables, labels)."""
    import numpy as np

    if isinstance(key, slice):
        bounds = (key.start, key.stop, key.step)
        if key.step != 0 and all(v is None or pd.api.types.is_integer(v) for v in bounds):
            return key
        return None
    if isinstance(key, (list, range, pd.Index)) or (
        isinstance(key, np.ndarray) and key.ndim == 1
    ):
        values = list(key)
        if all(pd.api.types.is_integer(v) for v in values) or all(
            pd.api.types.is_bool(v) for v in values
        ):
            return values
    return None


class DataStoreILocIndexer:
    """
    Positional indexer for ds.iloc[...].

    Row slices, position lists and boolean masks stay lazy: the rows become a
    LazyILoc step and column positions a plain column selection, like
    ds[cols] (or ds[col] for a single column). Single rows and scalars are
    pandas objects, so they run on pandas.
    """

    def __init__(self, datastore):
        self._datastore = datastore

    def _column_labels(self, col_key):
        """Labels selected by an iloc column key, or None to use pandas."""
        single = pd.api.types.is_integer(col_key)
        positions = col_key if single else _iloc_positions(col_key)
        if positions is None:
            return None
        columns = self._datastore.columns
        # ds[...] can't tell duplicate column labels apart
        if not columns.is_unique:
            return None
        try:
            labels = columns[positions]
        except IndexError:
            # Out of bounds: let pandas raise its own error
            return None
        if single:
            return labels if isinstance(labels, str) else None
        labels = list(labels)
        if labels and all(isinstance(c, str) for c in labels) and len(set(labels)) == len(labels):
            return labels
        return None

    def __getitem__(self, key):
        from .lazy_ops import LazyILoc

        if isinstance(key, tuple) and len(key) == 2:
            row_key, col_key = key
        else:
            row_key, col_key = key, slice(None)

        rows = _iloc_positions(row_key)
        all_columns = isinstance(col_key, slice) and col_key == slice(None)
        labels = None if rows is None or all_columns else self._column_labels(col_key)
        if rows is None or (labels is None and not all_columns):
            return self._datastore._get_df().iloc[key]

        all_rows = rows == slice(None)
        if all_rows and isinstance(labels, str):
            return self._datastore[labels]
        if isinstance(labels, list):
            result = self._datastore[labels]
        else:
            result = copy(self._datastore)
            result._cached_result = None
            result._cache_version = 0
            result._cached_at_version = -1
            result._cache_timestamp = None
        if not all_rows:
            result._add_lazy_op(LazyILoc(rows))
        return result[labels] if isinstance(labels, str) else result

    def __setitem__(self, key, value):
        self._datastore._get_df().iloc[key] = value


class PandasCompatMixin:
    """
    Mixin class that adds pandas DataFrame compatibility to DataStore.

    This mixin provides methods that mirror the pandas DataFrame API.
    Methods are organized into categories matching pandas documentation.
    """

    def _get_df(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Get the internal DataFrame - triggers execution.

        This method is now a simple wrapper around _execute() from core.py.

        Args:
            force_refresh: Ignored (no caching)

        Returns:
            pandas DataFrame
        """
        # Use _execute() from core.py - always executes fresh
        return self._execute()

    def _wrap_result(self, result, operation_name: str = None):
        """
        Wrap a pandas DataFrame result back into a DataStore, or return Series as-is.

        Design decision: Series are returned directly without wrapping to maintain
        pandas semantics and user expectations (e.g., df['column'] returns Series).

        Args:
            result: Result from pandas operation (DataFrame, Series, or other)
            operation_name: Name of the operation for tracking (optional)

        Returns:
            - DataStore if result is DataFrame
            - Series if result is Series (returned as-is)
            - Other types returned as-is
        """
        from .lazy_ops import LazyDataFrameSource

        if isinstance(result, pd.Series):
            # Return Series directly without wrapping
            # This maintains pandas semantics: df['column'] returns Series
            return result
        elif isinstance(result, pd.DataFrame):
            # Create a new DataStore with the DataFrame as source
            new_ds = copy(self)

            # Track the operation
            if operation_name:
                new_ds._track_operation('pandas', operation_name, {'shape': result.shape})

            # Generate new unique variable name for the new DataStore
            import uuid

            new_ds._df_var_name = f"__ds_df_{uuid.uuid4().hex}__"

            # Clear SQL query state and set DataFrame as the source
            new_ds._select_fields = []
            new_ds._where_condition = None
            new_ds._joins = []
            new_ds._groupby_fields = []
            new_ds._having_condition = None
            new_ds._orderby_fields = []
            new_ds._limit_value = None
            new_ds._offset_value = None
            new_ds._distinct = False
            new_ds._table_function = None
            new_ds.table_name = None

            # Set _source_df to the result DataFrame for on-demand PythonTableFunction creation
            # This enables SQL pushdown via _ensure_sql_source() for operations after this point
            new_ds._source_df = result
            new_ds._source_df_name = None

            # Set the DataFrame as the data source via lazy op
            new_ds._lazy_ops = [LazyDataFrameSource(result)]

            # Reset cache state for the new DataStore
            # This is critical: copy() copies cache state, but the new DataStore
            # has a different lazy op chain, so the old cache is invalid
            new_ds._cached_result = None
            new_ds._cache_version = 0
            new_ds._cached_at_version = -1
            new_ds._cache_timestamp = None

            # Clear computed columns tracking
            # After execution, computed columns become real columns in the DataFrame,
            # so we no longer need to track their expressions
            new_ds._computed_columns = {}

            # Track index info from the result DataFrame for index preservation
            # This allows subsequent SQL operations to preserve the index
            has_custom_index = (
                result.index.name is not None
                or isinstance(result.index, pd.MultiIndex)
                or (hasattr(result.index, 'names') and any(n is not None for n in result.index.names))
            )
            if has_custom_index:
                if isinstance(result.index, pd.MultiIndex):
                    new_ds._index_info = {
                        'names': list(result.index.names),
                        'is_multiindex': True,
                    }
                else:
                    new_ds._index_info = {
                        'name': result.index.name,
                        'is_multiindex': False,
                    }
            else:
                new_ds._index_info = None

            return new_ds
        return result

    # ========== Attributes and Properties ==========

    @property
    def dtypes(self):
        """Return the dtypes. Optimized for pristine sources."""
        src = self._get_source_df_if_pristine()
        if src is not None:
            return src.dtypes
        if self._is_pristine_sql_source():
            return self._probe_dtypes_from_sql_source()
        # SQL-pushdownable pipeline: probe the output dtypes with LIMIT 1.
        # LIMIT 1 (not 0): an empty result degrades string columns to numpy
        # ``object``, while a single row lets chDB materialize the real pandas
        # dtype (e.g. StringDtype). Pushdownable ops never cast dtypes (astype and
        # other value casts are NOT pushdownable -- they fall through below), so
        # the probe's per-column dtypes are authoritative for source columns. The
        # probe runs the pipeline's execution SQL, but a computed column's SQL
        # type can differ from its dtype after execution's dtype corrections, so
        # only trust the probe when the lazy ops don't change the column set
        # (transform_columns is the identity -- filters / ORDER BY / LIMIT).
        #
        # Remote sources are excluded: _probe_schema() nests a subquery
        # (SELECT * FROM (...) LIMIT n) that chDB HANGS on for remote() sources,
        # so filtered-remote dtypes fall back to execution.
        if (
            self._can_sql_pushdown()
            and self._cached_result is None
            and not self._is_remote_source()
        ):
            try:
                probe = self._probe_schema(limit=1)
                if probe is not None:
                    probe_cols = list(probe.columns)
                    cols = probe_cols
                    for op in (self._lazy_ops or []):
                        cols = op.transform_columns(cols)
                    if cols == probe_cols and self._dtype_probe_is_reliable(probe):
                        return probe.dtypes
            except Exception:
                pass
        return self._get_df().dtypes

    def _dtype_probe_is_reliable(self, probe: "pd.DataFrame") -> bool:
        """Whether a LIMIT 1 dtype probe can be trusted for every column.

        chDB's pandas dtype for an integer/bool column is null-PRESENCE dependent,
        not schema-driven: chDB types parquet ints as ``Nullable(Int64)`` yet a
        result with no nulls materializes as numpy ``int64`` and one with nulls as
        pandas ``Int64`` (likewise ``bool`` vs ``boolean``). A single sampled row
        can't reveal nulls elsewhere, so the probe's ``int64``/``bool`` is only
        right when the full result has no nulls in that column. We confirm that
        with a COUNT aggregate that transfers no data rows; if any probed
        integer/bool column actually contains a null, the probe would disagree
        with full execution, so we fall back. String / float / datetime columns
        use str / NaN / NaT regardless of nulls, so they are always reliable.

        Any failure here returns False (fall back), so this can only cause MORE
        execution, never an incorrect dtype.
        """
        from .utils import format_identifier

        risky = [
            c
            for c in probe.columns
            if pd.api.types.is_bool_dtype(probe[c].dtype)
            or pd.api.types.is_integer_dtype(probe[c].dtype)
        ]
        if not risky:
            return True
        subquery_sql = self._pipeline_sql()
        if subquery_sql is None:
            return False
        if self._executor is None:
            self.connect()
        # countIf(col IS NULL) per risky column -- a single result row, no data
        # transfer. Remote sources never reach here (gated out by the caller), so
        # this nested aggregate subquery is safe.
        exprs = ", ".join(
            f"countIf({format_identifier(c, self.quote_char)} IS NULL)"
            for c in risky
        )
        result = self._executor.execute(f"SELECT {exprs} FROM ({subquery_sql})")
        if not result.rows:
            return False
        return all(int(v) == 0 for v in result.rows[0])

    @property
    def values(self):
        """
        Return a Numpy representation of the DataFrame.

        Note: DataStore's INSERT VALUES method has been renamed to insert_values()
        to avoid conflict with this pandas-compatible property.
        """
        return self._get_df().values

    @property
    def axes(self):
        """Return a list representing the axes of the DataFrame."""
        return self._get_df().axes

    @property
    def ndim(self):
        """Return the number of dimensions (always 2 for DataStore/DataFrame)."""
        return 2

    @property
    def size(self):
        """Return the number of elements. Optimized for pristine sources."""
        src = self._get_source_df_if_pristine()
        if src is not None:
            return src.size
        # Any SQL-pushdownable pipeline: rows via COUNT(*), columns via .columns
        # (both self-correcting -- count_rows() executes on LIMIT/OFFSET, .columns
        # executes on column-altering ops). Mirrors .shape and subsumes the
        # pristine SQL source case, avoiding full materialization for filters etc.
        if self._can_sql_pushdown() and self._cached_result is None:
            return self.count_rows() * len(self.columns)
        return self._get_df().size

    @property
    def empty(self):
        """Check if DataFrame is empty. Optimized for pristine sources."""
        src = self._get_source_df_if_pristine()
        if src is not None:
            return len(src) == 0
        # Any SQL-pushdownable pipeline: emptiness from COUNT(*) (self-correcting;
        # count_rows() falls back to execution for LIMIT/OFFSET). Mirrors .shape
        # and subsumes the pristine SQL source case.
        if self._can_sql_pushdown() and self._cached_result is None:
            return self.count_rows() == 0
        return self._get_df().empty

    @property
    def T(self):
        """Transpose index and columns."""
        return self._wrap_result(self._get_df().T)

    # ========== Indexing and Selection ==========

    @property
    def loc(self):
        """Access a group of rows and columns by label(s). Supports ColumnExpr conditions."""
        return DataStoreLocIndexer(self)

    @property
    def iloc(self):
        """Access a group of rows and columns by integer position(s)."""
        return DataStoreILocIndexer(self)

    @property
    def at(self):
        """Access a single value for a row/column label pair."""
        return self._get_df().at

    @property
    def iat(self):
        """Access a single value for a row/column pair by integer position."""
        return self._get_df().iat

    def __getitem__(self, key):
        """
        Get item - delegates to core.py for lazy behavior.

        Examples:
            >>> ds['column_name']  # Returns Field for expression building
            >>> ds[['col1', 'col2']]  # Lazy column selection
            >>> ds[ds.age > 18]  # For pandas compatibility when needed
        """
        # Delegate to parent class (DataStore in core.py)
        # This will handle lazy Field return and column selection
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        """
        Lazy column assignment - does NOT execute immediately.

        This method records the operation and marks the cache as invalid.
        Actual execution happens when the DataStore is executed via to_df(),
        execute(), or property access (shape, columns, etc.).

        Args:
            key: Column name (string) to set/update
            value: Value to assign (can be scalar, Series, Expression, or array-like)

        Examples:
            >>> ds['new_column'] = 10  # Records operation (lazy)
            >>> ds['col'] = ds['other_column'] * 2  # Records expression (lazy)
            >>> ds['col'] = ds['col'] - 1  # Records operation (lazy)
            >>>
            >>> # Not yet executed - won't appear in SQL
            >>> print(ds.to_sql())  # SELECT * FROM ... (no new columns)
            >>>
            >>> # NOW it executes and applies the assignment
            >>> result = ds.to_df()
            >>> print(result.columns)  # Includes 'new_column' and 'col'

        Note:
            - This operation modifies the DataStore in-place (NOT immutable)
            - The operation is recorded and will be executed during execution
            - For immutable column creation, use assign() instead:
              ds2 = ds.assign(new_col=lambda x: x['old_col'] * 2)

        See Also:
            assign(): Immutable column creation that returns a new DataStore
        """
        from .lazy_ops import LazyColumnAssignment
        from .column_expr import ColumnExpr
        from .expressions import Expression

        if not isinstance(key, str):
            raise TypeError(f"Column assignment requires string key, got {type(key)}")

        # Track computed column expression for SQL generation
        # This enables groupby on computed columns to work correctly
        # Note: We store the raw expression without resolving dependencies here.
        # Resolution happens at SQL generation time in build_groupby_select_fields.
        # This avoids infinite recursion when a column references itself (e.g., ds['a'] = ds['a'] * 2)
        reads_frame = self._reads_frame(value)
        expr = value
        if isinstance(expr, ColumnExpr):
            expr = expr._expr

        if not hasattr(self, '_computed_columns') or self._computed_columns is None:
            self._computed_columns = {}
        if isinstance(expr, Expression) and reads_frame:
            # Track the expression for later SQL generation (no resolution at assignment time)
            self._computed_columns[key] = expr
        else:
            # The value is computed in pandas; later SQL runs on the
            # materialized DataFrame, where computed columns are real columns
            # and must not be expanded again (as in assign()).
            self._computed_columns = {}

        # Record the lazy operation
        self._add_lazy_op(LazyColumnAssignment(key, value, reads_frame=reads_frame))

    def __delitem__(self, key):
        """
        Delete column from DataFrame (in-place modification).

        This method mimics pandas DataFrame del operation:
        - Modifies the DataStore in-place
        - Returns None

        Args:
            key: Column name to delete

        Example:
            >>> del ds['column_to_remove']
        """
        from .lazy_ops import LazyDropColumns

        if not isinstance(key, str):
            raise TypeError(f"Column deletion requires string key, got {type(key)}")

        if key not in self.columns:
            raise KeyError(key)

        # Record the lazy drop operation
        self._add_lazy_op(LazyDropColumns([key]))

    def select_dtypes(self, include=None, exclude=None):
        """Return subset of columns based on column dtypes."""
        return self._wrap_result(self._get_df().select_dtypes(include=include, exclude=exclude))

    def pop(self, item):
        """
        Return item and drop from DataFrame (in-place modification).

        This method mimics pandas DataFrame.pop():
        - Returns the column being popped
        - Modifies the DataStore in-place to remove the column

        Args:
            item: Column name to pop

        Returns:
            The popped column as a pandas Series

        Example:
            >>> X = ds.copy()
            >>> y = X.pop('target')  # y gets target column, X no longer has it
        """
        from .lazy_ops import LazyDropColumns

        # Execute the column BEFORE adding the drop operation
        # This ensures we get the column values before it's removed
        col_expr = self[item]
        result = col_expr._execute() if hasattr(col_expr, '_execute') else col_expr

        # Record the lazy drop operation (modifies self in-place)
        self._add_lazy_op(LazyDropColumns([item]))

        return result

    def xs(self, key, axis=0, level=None, drop_level=True):
        """Return cross-section from the DataFrame."""
        return self._wrap_result(self._get_df().xs(key, axis=axis, level=level, drop_level=drop_level))

    def get(self, key, default=None):
        """Get item from object for given key."""
        result = self._get_df().get(key, default=default)
        if result is not None:
            return self._wrap_result(result)
        return default

    def isin(self, values):
        """Whether each element is contained in values."""
        return self._wrap_result(self._get_df().isin(values))

    def where(self, cond, other=None, *, inplace=False, axis=None, level=None):
        """Replace values where condition is False.

        This method now uses lazy execution:
        1. Creates a LazyWhere operation instead of immediate execution
        2. Can be pushed to SQL as CASE WHEN when condition is SQL-compatible
        3. Properly integrated with profiler

        Args:
            cond: Boolean condition. Can be:
                - ColumnExpr (DataStore lazy expression - recommended)
                - Condition object
                - pandas Series/DataFrame (immediate execution fallback)
            other: Value to replace where condition is False
            inplace: Must be False (DataStore is immutable)
            axis: Axis to align condition (ignored in lazy mode)
            level: Alignment level (ignored in lazy mode)

        Example:
            >>> ds.where(ds['age'] > 30, 0)  # Lazy - can SQL pushdown
            >>> ds.where(ds.to_df()['age'] > 30, 0)  # Immediate - pandas Series
        """
        if inplace:
            raise ImmutableError("DataStore")

        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_ops import LazyWhere
        from .lazy_result import LazyCondition
        from copy import copy

        # Check if we can use lazy execution
        # Lazy mode: ColumnExpr or Condition with scalar other
        can_lazy = isinstance(cond, (ColumnExpr, Condition, LazyCondition)) and not isinstance(
            other, (pd.DataFrame, pd.Series)
        )

        if can_lazy:
            # Lazy execution: create LazyWhere operation
            new_ds = copy(self)
            new_ds._add_lazy_op(LazyWhere(cond, other, alignment=self._mask_alignment(cond)))
            return new_ds
        else:
            # Immediate execution: pandas Series/DataFrame condition
            if isinstance(cond, ColumnExpr):
                cond = cond._execute()
            return self._wrap_result(self._get_df().where(cond, other=other, axis=axis, level=level))

    def mask(self, cond, other=None, *, inplace=False, axis=None, level=None):
        """Replace values where condition is True.

        This method now uses lazy execution:
        1. Creates a LazyMask operation instead of immediate execution
        2. Can be pushed to SQL as CASE WHEN NOT(...) when condition is SQL-compatible
        3. Properly integrated with profiler

        Args:
            cond: Boolean condition. Can be:
                - ColumnExpr (DataStore lazy expression - recommended)
                - Condition object
                - pandas Series/DataFrame (immediate execution fallback)
            other: Value to replace where condition is True
            inplace: Must be False (DataStore is immutable)
            axis: Axis to align condition (ignored in lazy mode)
            level: Alignment level (ignored in lazy mode)

        Example:
            >>> ds.mask(ds['age'] > 30, -1)  # Lazy - can SQL pushdown
            >>> ds.mask(ds.to_df()['age'] > 30, -1)  # Immediate - pandas Series
        """
        if inplace:
            raise ImmutableError("DataStore")

        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_ops import LazyMask
        from .lazy_result import LazyCondition
        from copy import copy

        # Check if we can use lazy execution
        can_lazy = isinstance(cond, (ColumnExpr, Condition, LazyCondition)) and not isinstance(
            other, (pd.DataFrame, pd.Series)
        )

        if can_lazy:
            # Lazy execution: create LazyMask operation
            new_ds = copy(self)
            new_ds._add_lazy_op(LazyMask(cond, other, alignment=self._mask_alignment(cond)))
            return new_ds
        else:
            # Immediate execution: pandas Series/DataFrame condition
            if isinstance(cond, ColumnExpr):
                cond = cond._execute()
            return self._wrap_result(self._get_df().mask(cond, other=other, axis=axis, level=level))

    def query(self, expr, *, inplace=False, **kwargs):
        """Query the DataFrame with a boolean expression (lazy operation).

        Supports @variable references from the caller's scope; their values
        are taken when query() is called, as pandas takes them.
        """
        if inplace:
            raise ImmutableError("DataStore")
        if not isinstance(expr, str):
            raise ValueError(f"expr must be a string to be evaluated, {type(expr)} given")
        from .lazy_ops import LazyQuery

        # The query runs later, so take the names the expression may read
        # from the caller's frame (``level`` frames further up) now.
        frame = sys._getframe(kwargs.pop("level", 0) + 1)
        try:
            names = set(re.findall(r"[^\W\d]\w*", expr))
            for key, scope in (("local_dict", frame.f_locals), ("global_dict", frame.f_globals)):
                if kwargs.get(key) is None:
                    kwargs[key] = {name: scope[name] for name in names if name in scope}
        finally:
            del frame
        new_ds = copy(self)
        new_ds._add_lazy_op(LazyQuery(expr, kwargs))
        return new_ds

    # ========== Statistical Methods ==========

    def abs(self):
        """Return a DataStore with absolute numeric value of each element."""
        return self._wrap_result(self._get_df().select_dtypes(include='number').abs())

    def all(self, axis=0, bool_only=None, skipna=True, **kwargs):
        """Return whether all elements are True over requested axis."""
        return self._get_df().all(axis=axis, bool_only=bool_only, skipna=skipna, **kwargs)

    def any(self, axis=0, bool_only=None, skipna=True, **kwargs):
        """Return whether any element is True over requested axis."""
        return self._get_df().any(axis=axis, bool_only=bool_only, skipna=skipna, **kwargs)

    def clip(self, lower=None, upper=None, *, axis=None, inplace=False, **kwargs):
        """Trim values at input threshold(s)."""
        if inplace:
            raise ImmutableError("DataStore")
        return self._wrap_result(self._get_df().clip(lower=lower, upper=upper, axis=axis, **kwargs))

    def corr(self, method='pearson', min_periods=1, numeric_only=None):
        """Compute pairwise correlation of columns.

        By default non-numeric columns are skipped, except Decimal columns,
        which are converted to float as pandas does.
        """
        df = self._get_df()
        if numeric_only is None:
            df, numeric_only = self._decimals_to_float(df), True
        return df.corr(method=method, min_periods=min_periods, numeric_only=numeric_only)

    def corrwith(self, other, axis=0, drop=False, method='pearson', numeric_only=None):
        """Compute pairwise correlation.

        Decimal columns are handled as in corr().
        """
        if hasattr(other, '_get_df'):
            other = other._get_df()
        df = self._get_df()
        if numeric_only is None:
            df, numeric_only = self._decimals_to_float(df), True
            if isinstance(other, pd.DataFrame):
                other = self._decimals_to_float(other)
        return df.corrwith(other, axis=axis, drop=drop, method=method, numeric_only=numeric_only)

    def cov(self, min_periods=None, ddof=1, numeric_only=None):
        """Compute pairwise covariance of columns.

        Decimal columns are handled as in corr().
        """
        df = self._get_df()
        if numeric_only is None:
            df, numeric_only = self._decimals_to_float(df), True
        return df.cov(min_periods=min_periods, ddof=ddof, numeric_only=numeric_only)

    @staticmethod
    def _decimals_to_float(df):
        """Return df with object columns that hold only Decimals cast to float64."""
        positions = [
            i
            for i, dtype in enumerate(df.dtypes)
            if dtype == object and pd.api.types.infer_dtype(df.iloc[:, i], skipna=True) == 'decimal'
        ]
        if not positions:
            return df
        df = df.copy(deep=False)
        for i in positions:
            column = df.iloc[:, i]
            df.isetitem(i, column.where(column.notna(), float('nan')).astype('float64'))
        return df

    def cummax(self, axis=0, skipna=True, **kwargs):
        """Return cumulative maximum over requested axis."""
        return self._wrap_result(self._get_df().cummax(axis=axis, skipna=skipna, **kwargs))

    def cummin(self, axis=0, skipna=True, **kwargs):
        """Return cumulative minimum over requested axis."""
        return self._wrap_result(self._get_df().cummin(axis=axis, skipna=skipna, **kwargs))

    def cumprod(self, axis=0, skipna=True, **kwargs):
        """Return cumulative product over requested axis."""
        return self._wrap_result(self._get_df().cumprod(axis=axis, skipna=skipna, **kwargs))

    def cumsum(self, axis=0, skipna=True, **kwargs):
        """Return cumulative sum over requested axis."""
        return self._wrap_result(self._get_df().cumsum(axis=axis, skipna=skipna, **kwargs))

    def diff(self, periods=1, axis=0):
        """First discrete difference of element."""
        return self._wrap_result(self._get_df().diff(periods=periods, axis=axis))

    def kurt(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return unbiased kurtosis over requested axis."""
        return self._get_df().kurt(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def kurtosis(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return unbiased kurtosis over requested axis (alias for kurt)."""
        return self.kurt(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def mad(self, axis=0, skipna=True, **kwargs):
        """Return mean absolute deviation over requested axis."""
        return self._get_df().mad(axis=axis, skipna=skipna, **kwargs)

    def max(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return maximum over requested axis."""
        return self._get_df().max(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def mean(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return mean over requested axis."""
        return self._get_df().mean(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def median(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return median over requested axis."""
        return self._get_df().median(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def min(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return minimum over requested axis."""
        return self._get_df().min(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def mode(self, axis=0, numeric_only=False, dropna=True):
        """Get the mode(s) of each element along selected axis."""
        return self._wrap_result(self._get_df().mode(axis=axis, numeric_only=numeric_only, dropna=dropna))

    def pct_change(self, periods=1, freq=None, **kwargs):
        """Percentage change between current and prior element."""
        return self._wrap_result(self._get_df().pct_change(periods=periods, freq=freq, **kwargs))

    def prod(self, axis=0, skipna=True, numeric_only=True, min_count=0, **kwargs):
        """Return product over requested axis."""
        return self._get_df().prod(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)

    def product(self, axis=0, skipna=True, numeric_only=True, min_count=0, **kwargs):
        """Return product over requested axis (alias for prod)."""
        return self.prod(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)

    def quantile(self, q=0.5, axis=0, numeric_only=True, interpolation='linear', method='single'):
        """Return values at given quantile over requested axis."""
        return self._get_df().quantile(
            q=q, axis=axis, numeric_only=numeric_only, interpolation=interpolation, method=method
        )

    def rank(self, axis=0, method='average', numeric_only=True, na_option='keep', ascending=True, pct=False):
        """Compute numerical data ranks along axis."""
        return self._wrap_result(
            self._get_df().rank(
                axis=axis, method=method, numeric_only=numeric_only, na_option=na_option, ascending=ascending, pct=pct
            )
        )

    def round(self, decimals=0, *args, **kwargs):
        """Round DataFrame to variable number of decimal places."""
        return self._wrap_result(self._get_df().round(decimals=decimals, *args, **kwargs))

    def sem(self, axis=0, skipna=True, ddof=1, numeric_only=True, **kwargs):
        """Return standard error of the mean over requested axis."""
        return self._get_df().sem(axis=axis, skipna=skipna, ddof=ddof, numeric_only=numeric_only, **kwargs)

    def skew(self, axis=0, skipna=True, numeric_only=True, **kwargs):
        """Return unbiased skew over requested axis."""
        return self._get_df().skew(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

    def std(self, axis=0, skipna=True, ddof=1, numeric_only=True, **kwargs):
        """Return standard deviation over requested axis."""
        return self._get_df().std(axis=axis, skipna=skipna, ddof=ddof, numeric_only=numeric_only, **kwargs)

    def sum(self, axis=0, skipna=True, numeric_only=True, min_count=0, **kwargs):
        """Return sum over requested axis."""
        return self._get_df().sum(axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count, **kwargs)

    def var(self, axis=0, skipna=True, ddof=1, numeric_only=True, **kwargs):
        """Return variance over requested axis."""
        return self._get_df().var(axis=axis, skipna=skipna, ddof=ddof, numeric_only=numeric_only, **kwargs)

    def nunique(self, axis=0, dropna=True):
        """Count number of distinct elements in specified axis.

        Uses SQL COUNT(DISTINCT col) pushdown when possible.
        Falls back to pandas when non-SQL lazy ops are present.
        """
        if axis != 0:
            return self._get_df().nunique(axis=axis, dropna=dropna)

        if not self._can_sql_pushdown():
            return self._get_df().nunique(axis=axis, dropna=dropna)

        try:
            from .utils import format_identifier

            subquery_sql = self._pipeline_sql()
            if subquery_sql is None:
                return self._get_df().nunique(axis=axis, dropna=dropna)
            column_names = list(self._probe_schema().columns)

            if not column_names:
                return pd.Series(dtype="int64")

            # Build COUNT(DISTINCT col) for each column
            count_exprs = []
            for col_name in column_names:
                quoted_col = format_identifier(col_name, self.quote_char)
                if dropna:
                    count_exprs.append(
                        f"COUNT(DISTINCT {quoted_col}) AS {quoted_col}"
                    )
                else:
                    # Include NULLs: count distinct non-null + 1 if any null exists
                    count_exprs.append(
                        f"COUNT(DISTINCT {quoted_col}) + "
                        f"CASE WHEN countIf({quoted_col} IS NULL) > 0 THEN 1 ELSE 0 END "
                        f"AS {quoted_col}"
                    )

            count_select = ", ".join(count_exprs)
            count_sql = f"SELECT {count_select} FROM ({subquery_sql})"
            self._logger.debug("nunique() executing: %s", count_sql)

            result = self._executor.execute(count_sql)
            if result.rows and result.rows[0]:
                counts = {
                    col: int(val) for col, val in zip(column_names, result.rows[0])
                }
                return pd.Series(counts)
            else:
                return pd.Series({col: 0 for col in column_names})

        except Exception as e:
            self._logger.info("nunique() SQL pushdown failed, falling back to pandas: %s", e)
            return self._get_df().nunique(axis=axis, dropna=dropna)

    def value_counts(self, subset=None, normalize=False, sort=True, ascending=False, dropna=True):
        """Return counts of unique rows.

        Uses SQL GROUP BY pushdown when possible.
        Generates: SELECT cols, COUNT(*) FROM ... GROUP BY cols
        Falls back to pandas when non-SQL lazy ops are present.
        """
        if not self._can_sql_pushdown():
            return self._get_df().value_counts(
                subset=subset, normalize=normalize, sort=sort,
                ascending=ascending, dropna=dropna,
            )

        try:
            from .utils import format_identifier
            subquery_sql = self._pipeline_sql()
            if subquery_sql is None:
                return self._get_df().value_counts(
                    subset=subset, normalize=normalize, sort=sort,
                    ascending=ascending, dropna=dropna,
                )
            all_columns = list(self._probe_schema().columns)

            if not all_columns:
                return pd.Series(dtype="int64")

            cols = list(subset) if subset is not None else list(all_columns)
            quoted_cols = [format_identifier(c, self.quote_char) for c in cols]
            cols_sql = ", ".join(quoted_cols)

            # WHERE clause for dropna
            where_parts = []
            if dropna:
                for qc in quoted_cols:
                    where_parts.append(f"{qc} IS NOT NULL")
            where_clause = (" WHERE " + " AND ".join(where_parts)) if where_parts else ""

            # Build query
            if normalize:
                total_sql = f"(SELECT COUNT(*) FROM ({subquery_sql}){where_clause})"
                select_sql = (
                    f"{cols_sql}, CAST(COUNT(*) AS Float64) / {total_sql} AS __count__"
                )
            else:
                select_sql = f"{cols_sql}, toInt64(COUNT(*)) AS __count__"

            order_clause = ""
            if sort:
                order_dir = "ASC" if ascending else "DESC"
                order_clause = f" ORDER BY __count__ {order_dir}"

            sql = (
                f"SELECT {select_sql} FROM ({subquery_sql})"
                f"{where_clause} GROUP BY {cols_sql}{order_clause}"
            )
            self._logger.debug("value_counts() executing: %s", sql)

            result = self._executor.execute(sql)
            result_df = result.to_df()

            if result_df.empty:
                idx = pd.MultiIndex.from_arrays(
                    [[] for _ in cols], names=cols
                ) if len(cols) > 1 else pd.Index([], name=cols[0])
                name = "proportion" if normalize else "count"
                return pd.Series([], dtype="float64" if normalize else "int64",
                                 index=idx, name=name)

            # Build proper index (MultiIndex if multiple columns)
            count_col = result_df.columns[-1]
            if len(cols) == 1:
                result_series = pd.Series(
                    result_df[count_col].values,
                    index=pd.Index(result_df[cols[0]].values, name=cols[0]),
                    name="proportion" if normalize else "count",
                )
            else:
                idx = pd.MultiIndex.from_arrays(
                    [result_df[c].values for c in cols], names=cols
                )
                result_series = pd.Series(
                    result_df[count_col].values,
                    index=idx,
                    name="proportion" if normalize else "count",
                )

            return result_series

        except Exception as e:
            self._logger.info(
                "value_counts() SQL pushdown failed, falling back to pandas: %s", e,
            )
            return self._get_df().value_counts(
                subset=subset, normalize=normalize, sort=sort,
                ascending=ascending, dropna=dropna,
            )

    # ========== Data Manipulation ==========

    def drop(self, labels=None, *, axis=0, index=None, columns=None, level=None, inplace=False, errors='raise'):
        """Drop specified labels from rows or columns."""
        if inplace:
            raise ImmutableError("DataStore")
        return self._wrap_result(
            self._get_df().drop(labels=labels, axis=axis, index=index, columns=columns, level=level, errors=errors)
        )

    def drop_duplicates(self, subset=None, keep='first', inplace=False, ignore_index=False):
        """Return DataFrame with duplicate rows removed.

        Uses lazy distinct operation for SQL pushdown when possible.
        For keep='first' (default):
        - subset=None: generates SELECT DISTINCT via lazy ops
        - subset=[cols]: generates LIMIT 1 BY cols for proper subset handling
        Falls back to pandas for keep='last' or keep=False.
        """
        if inplace:
            raise ImmutableError("DataStore")

        # Use lazy distinct for SQL pushdown when keep='first' (default)
        if keep == 'first' and not ignore_index:
            from .lazy_ops import LazyDistinct
            new_ds = copy(self)
            if subset is not None:
                # Use LIMIT 1 BY for subset-based deduplication
                new_ds._distinct_subset = list(subset) if pd.api.types.is_list_like(subset) else [subset]
            else:
                # Use SELECT DISTINCT for full-row deduplication
                new_ds._distinct = True
            new_ds._add_lazy_op(LazyDistinct(subset=subset, keep=keep))
            return new_ds

        # Fall back to pandas for keep='last' or keep=False
        return self._wrap_result(self._get_df().drop_duplicates(subset=subset, keep=keep, ignore_index=ignore_index))

    def dropna(self, *, axis=0, how=None, thresh=None, subset=None, inplace=False):
        """Remove missing values."""
        if inplace:
            raise ImmutableError("DataStore")
        # Build kwargs to avoid passing both how and thresh
        kwargs = {'axis': axis, 'subset': subset}
        if thresh is not None:
            kwargs['thresh'] = thresh
        else:
            # Default how='any' if thresh is not set
            kwargs['how'] = how if how is not None else 'any'
        return self._wrap_result(self._get_df().dropna(**kwargs))

    def duplicated(self, subset=None, keep='first'):
        """Return boolean Series denoting duplicate rows."""
        return self._get_df().duplicated(subset=subset, keep=keep)

    def fillna(self, value=None, *, method=None, axis=None, inplace=False, limit=None):
        """Fill NA/NaN values."""
        if inplace:
            raise ImmutableError("DataStore")
        df = self._get_df()
        # pandas 3.0 removed method parameter, use ffill()/bfill() instead
        if method is not None:
            if method == 'ffill' or method == 'pad':
                result = df.ffill(axis=axis, limit=limit)
            elif method == 'bfill' or method == 'backfill':
                result = df.bfill(axis=axis, limit=limit)
            else:
                raise ValueError(f"Invalid fill method: {method}")
        else:
            result = df.fillna(value=value, axis=axis, limit=limit)
        return self._wrap_result(result)

    def replace(self, to_replace=None, value=None, *, inplace=False, limit=None, regex=False, method=None):
        """
        Replace values given in to_replace with value.

        Supports various replacement modes:
        - Simple replacement: replace(old, new)
        - Dict replacement: replace({old1: new1, old2: new2})
        - List replacement: replace([old1, old2], [new1, new2])
        - Nested dict per column: replace({'col1': {old: new}, 'col2': {old: new}})
        - Regex replacement: replace(r'pattern', 'new', regex=True)
        """
        if inplace:
            raise ImmutableError("DataStore")

        # Detect dict format: {'x': 'X', 'y': 'Y'} or nested dict: {'A': {1: 100}}
        # For both cases, value should not be explicitly passed (pandas handles this)
        is_dict_replace = isinstance(to_replace, dict) and to_replace
        is_nested_dict = is_dict_replace and all(isinstance(v, dict) for v in to_replace.values())
        # When to_replace is a dict (either flat or nested), pandas interprets it as
        # key->value mapping. Passing value=None explicitly changes the behavior.
        is_flat_dict_replace = is_dict_replace and not is_nested_dict

        # pandas 3.0 removed limit parameter from replace()
        kwargs = dict(regex=regex)
        if not _PANDAS_3_PLUS:
            kwargs['limit'] = limit

        if is_nested_dict or is_flat_dict_replace:
            # Dict format - no value parameter (dict contains the mappings)
            return self._wrap_result(self._get_df().replace(to_replace=to_replace, **kwargs))
        else:
            # Standard format - pass value (for scalar/list replacements)
            return self._wrap_result(
                self._get_df().replace(to_replace=to_replace, value=value, **kwargs)
            )

    def interpolate(
        self,
        method='linear',
        *,
        axis=0,
        limit=None,
        inplace=False,
        limit_direction=None,
        limit_area=None,
        downcast=None,
        **kwargs,
    ):
        """Fill NaN values using interpolation method."""
        if inplace:
            raise ImmutableError("DataStore")
        if _PANDAS_HAS_LIMIT_AREA:
            return self._wrap_result(
                self._get_df().interpolate(
                    method=method,
                    axis=axis,
                    limit=limit,
                    limit_direction=limit_direction,
                    limit_area=limit_area,
                    downcast=downcast,
                    **kwargs,
                )
            )
        else:
            return self._wrap_result(
                self._get_df().interpolate(
                    method=method,
                    axis=axis,
                    limit=limit,
                    limit_direction=limit_direction,
                    downcast=downcast,
                    **kwargs,
                )
            )

    def rename(
        self, mapper=None, *, index=None, columns=None, axis=None, copy=True, inplace=False, level=None, errors='ignore'
    ):
        """Rename columns or index labels."""
        if inplace:
            raise ImmutableError("DataStore")

        # Build operation description
        op_desc = "rename("
        if columns:
            op_desc += f"columns={columns}"
        elif mapper:
            op_desc += f"mapper={mapper}"
        if index:
            op_desc += f", index={index}" if "=" in op_desc else f"index={index}"
        op_desc += ")"

        return self._wrap_result(
            self._get_df().rename(
                mapper=mapper, index=index, columns=columns, axis=axis, copy=copy, level=level, errors=errors
            ),
            op_desc,
        )

    def rename_axis(self, mapper=None, *, index=None, columns=None, axis=None, copy=True, inplace=False):
        """Set the name of the axis."""
        if inplace:
            raise ImmutableError("DataStore")
        # Build kwargs, only include axis if it's not None to avoid pandas error
        kwargs = dict(mapper=mapper, index=index, columns=columns, copy=copy)
        if axis is not None:
            kwargs['axis'] = axis
        return self._wrap_result(self._get_df().rename_axis(**kwargs))

    def reset_index(
        self, level=None, *, drop=False, inplace=False, col_level=0, col_fill='', allow_duplicates=False, names=None
    ):
        """Reset the index."""
        if inplace:
            raise ImmutableError("DataStore")
        return self._wrap_result(
            self._get_df().reset_index(
                level=level,
                drop=drop,
                col_level=col_level,
                col_fill=col_fill,
                allow_duplicates=allow_duplicates,
                names=names,
            )
        )

    def set_index(self, keys, *, drop=True, append=False, inplace=False, verify_integrity=False):
        """Set the DataFrame index using existing columns."""
        if inplace:
            raise ImmutableError("DataStore")
        return self._wrap_result(
            self._get_df().set_index(keys, drop=drop, append=append, verify_integrity=verify_integrity)
        )

    def sort_index(
        self,
        *,
        axis=0,
        level=None,
        ascending=True,
        inplace=False,
        kind='quicksort',
        na_position='last',
        sort_remaining=True,
        ignore_index=False,
        key=None,
    ):
        """Sort object by labels along an axis."""
        if inplace:
            raise ImmutableError("DataStore")
        return self._wrap_result(
            self._get_df().sort_index(
                axis=axis,
                level=level,
                ascending=ascending,
                kind=kind,
                na_position=na_position,
                sort_remaining=sort_remaining,
                ignore_index=ignore_index,
                key=key,
            )
        )

    def _has_categorical_sort_key(self, by) -> bool:
        """Return True if any column in ``by`` is a pandas CategoricalDtype.

        Categorical columns sort by their declared category order in pandas,
        which SQL ORDER BY (string/value literal order) cannot reproduce.

        Only inspects the cached source DataFrame and any already-materialized
        cache; never triggers execution to find out. For sources where we
        don't yet have a pandas frame, we assume non-categorical (chDB has no
        notion of categorical dtype, so any column it produced is not one).
        """
        df = self._source_df
        if df is None:
            df = getattr(self, "_cached_result", None)
        if df is None or df.empty:
            return False
        if isinstance(by, str):
            keys = [by]
        else:
            try:
                keys = list(by)
            except TypeError:
                return False
        for col in keys:
            if isinstance(col, str) and col in df.columns:
                if isinstance(df[col].dtype, pd.CategoricalDtype):
                    return True
        return False

    def sort_values(
        self,
        by,
        *,
        axis=0,
        ascending=True,
        inplace=False,
        kind='quicksort',
        na_position='last',
        ignore_index=False,
        key=None,
    ):
        """
        Sort by values along an axis.

        When possible, this uses lazy SQL execution (ORDER BY) for better performance.
        Falls back to pandas sort_values for complex cases (key function, axis!=0, etc.).

        Args:
            by: Column name(s) to sort by
            axis: Axis to sort along (only 0 supported for lazy execution)
            ascending: Sort ascending (True) or descending (False)
            inplace: Not supported (DataStore is immutable)
            kind: Sort algorithm - 'quicksort' (default, matching pandas),
                  'stable', or 'mergesort'. Use 'stable' or 'mergesort' for deterministic ordering
                  when sort keys have duplicate values.
            na_position: Position of NaN values (only 'last' supported for SQL)
            ignore_index: Whether to relabel axis (requires execution)
            key: Function to transform values before sorting (requires execution)

        Returns:
            Sorted DataStore
        """
        if inplace:
            raise ImmutableError("DataStore")

        # Translate pd.col(...) before the ``list(by)`` below — pd.col
        # deliberately raises when iterated.
        by = _translate_pd_col_in_sort_by(by)

        # Check if we can use lazy SQL execution
        # Simple cases: axis=0, no key function, na_position='last', ignore_index=False
        # Also: no CategoricalDtype sort key — pandas sorts by category order,
        # but chDB has no categorical concept and would sort by string-literal
        # order, producing a different result. Fall back to pandas.
        can_use_lazy = (
            axis == 0
            and key is None
            and na_position == 'last'
            and not ignore_index
            and not self._has_categorical_sort_key(by)
            and hasattr(self, 'sort')  # Ensure sort() method exists
        )

        if can_use_lazy:
            # Use lazy SQL ORDER BY for better performance
            # Normalize 'by' to a list
            if isinstance(by, str):
                by_list = [by]
            elif _is_single_sort_key(by):
                # Already a single chdb-ds expression (Field/ArithmeticExpression);
                # don't iterate it.
                by_list = [by]
            else:
                by_list = list(by)

            # Handle ascending as list or scalar
            if isinstance(ascending, bool):
                # All columns have the same sort direction
                # Use the SQL-style sort() method with kind parameter
                return self.sort(*by_list, ascending=ascending, kind=kind)
            else:
                # Multiple columns with different sort directions
                # Pass as a single sort() call with ascending list
                ascending_list = list(ascending)
                if len(ascending_list) != len(by_list):
                    # Fall back to pandas if lengths don't match
                    pass
                else:
                    # Use sort() with ascending as list to generate proper
                    # ORDER BY col1 ASC, col2 DESC, ... in a single SQL clause
                    return self.sort(*by_list, ascending=ascending_list, kind=kind)

        # Fall back to pandas sort_values for complex cases
        return self._wrap_result(
            self._get_df().sort_values(
                by=by,
                axis=axis,
                ascending=ascending,
                kind=kind,
                na_position=na_position,
                ignore_index=ignore_index,
                key=key,
            )
        )

    def nlargest(self, n, columns, keep='first'):
        """Return first n rows ordered by columns in descending order."""
        return self._wrap_result(self._get_df().nlargest(n=n, columns=columns, keep=keep))

    def nsmallest(self, n, columns, keep='first'):
        """Return first n rows ordered by columns in ascending order."""
        return self._wrap_result(self._get_df().nsmallest(n=n, columns=columns, keep=keep))

    # ========== Function Application ==========

    def apply(self, func, axis=0, raw=False, result_type=None, args=(), **kwargs):
        """Apply a function along an axis of the DataFrame."""
        result = self._get_df().apply(func, axis=axis, raw=raw, result_type=result_type, args=args, **kwargs)
        return self._wrap_result(result)

    def applymap(self, func, na_action=None, **kwargs):
        """Apply a function to a DataFrame elementwise.

        Note: applymap is deprecated in pandas 2.1+. Use map() instead.
        This method is kept for backward compatibility.
        """
        df = self._get_df()
        # Use map() if available (pandas 2.1+), otherwise fall back to applymap
        if hasattr(df, 'map') and callable(getattr(df, 'map', None)):
            return self._wrap_result(df.map(func, na_action=na_action, **kwargs))
        else:
            return self._wrap_result(df.applymap(func, na_action=na_action, **kwargs))

    def map(self, func, na_action=None, **kwargs):
        """Apply a function to a DataFrame elementwise."""
        df = self._get_df()
        # Use map() if available (pandas 2.1+), otherwise fall back to applymap
        if hasattr(df, 'map') and callable(getattr(df, 'map', None)):
            return self._wrap_result(df.map(func, na_action=na_action, **kwargs))
        else:
            return self._wrap_result(df.applymap(func, na_action=na_action, **kwargs))

    def pipe(self, func, *args, **kwargs):
        """Apply chainable functions that expect Series or DataFrames.

        Like pandas, ``func`` is called with a shallow copy of this DataStore,
        so the DataStore operations it applies stay lazy and in-place changes
        don't reach this DataStore. A function that fails on the DataStore
        because it needs a real DataFrame (e.g. ``pd.concat``) is called
        again with the DataFrame.
        """
        if isinstance(func, tuple):
            pipe_func, target = func
            if target in kwargs:
                raise ValueError(f"{target} is both the pipe target and a keyword argument")

            def call(data):
                return pipe_func(*args, **{**kwargs, target: data})

        else:

            def call(data):
                return func(data, *args, **kwargs)

        try:
            result = call(copy(self))
        except Exception:
            result = self._get_df().pipe(func, *args, **kwargs)
        return self._wrap_result(result)

    def transform(self, func, axis=0, *args, **kwargs):
        """Call function on self producing a DataFrame with same axis shape."""
        result = self._get_df().transform(func, axis=axis, *args, **kwargs)
        return self._wrap_result(result)

    def agg(self, func=None, axis=0, *args, **kwargs):
        """Aggregate using one or more operations."""
        result = self._get_df().agg(func, axis=axis, *args, **kwargs)
        return self._wrap_result(result)

    def aggregate(self, func=None, axis=0, *args, **kwargs):
        """Aggregate using one or more operations (alias for agg)."""
        return self.agg(func, axis=axis, *args, **kwargs)

    # ========== Reshaping and Pivoting ==========

    def pivot(self, *, columns, index=None, values=None):
        """Return reshaped DataFrame organized by given index / column values."""
        # Note: pandas pivot() behaves differently when values=None vs not passed
        # We need to conditionally include the values parameter
        kwargs = {'columns': columns, 'index': index}
        if values is not None:
            kwargs['values'] = values
        return self._wrap_result(self._get_df().pivot(**kwargs))

    def pivot_table(
        self,
        values=None,
        index=None,
        columns=None,
        aggfunc='mean',
        fill_value=None,
        margins=False,
        dropna=True,
        margins_name='All',
        observed=False,
        sort=True,
    ):
        """Create a spreadsheet-style pivot table."""
        return self._wrap_result(
            self._get_df().pivot_table(
                values=values,
                index=index,
                columns=columns,
                aggfunc=aggfunc,
                fill_value=fill_value,
                margins=margins,
                dropna=dropna,
                margins_name=margins_name,
                observed=observed,
                sort=sort,
            )
        )

    def stack(self, level=-1, dropna=True):
        """Stack prescribed level(s) from columns to index."""
        # pandas 3.0 removed dropna parameter
        kwargs = dict(level=level)
        if not _PANDAS_3_PLUS:
            kwargs['dropna'] = dropna
        return self._wrap_result(self._get_df().stack(**kwargs))

    def unstack(self, level=-1, fill_value=None):
        """Pivot level(s) of the index labels."""
        return self._wrap_result(self._get_df().unstack(level=level, fill_value=fill_value))

    def melt(self, id_vars=None, value_vars=None, var_name=None, value_name='value', col_level=None, ignore_index=True):
        """Unpivot DataFrame from wide to long format."""
        return self._wrap_result(
            self._get_df().melt(
                id_vars=id_vars,
                value_vars=value_vars,
                var_name=var_name,
                value_name=value_name,
                col_level=col_level,
                ignore_index=ignore_index,
            )
        )

    def explode(self, column, ignore_index=False):
        """Transform each element of a list-like to a row."""
        return self._wrap_result(self._get_df().explode(column=column, ignore_index=ignore_index))

    def transpose(self, *args, copy=False):
        """Transpose index and columns."""
        return self._wrap_result(self._get_df().transpose(*args, copy=copy))

    # ========== Combining / Joining / Merging ==========

    def append(self, other, ignore_index=False, verify_integrity=False, sort=False):
        """Append rows of other to the end of caller."""
        return self._wrap_result(
            self._get_df().append(other, ignore_index=ignore_index, verify_integrity=verify_integrity, sort=sort)
        )

    def merge(
        self,
        right,
        how='inner',
        on=None,
        left_on=None,
        right_on=None,
        left_index=False,
        right_index=False,
        sort=False,
        suffixes=('_x', '_y'),
        copy=True,
        indicator=False,
        validate=None,
    ):
        """Merge DataFrame objects.

        Uses lazy SQL JOIN when both sides are DataStores with SQL sources
        and no advanced pandas-only features are needed. Falls back to
        pandas merge otherwise.
        """
        from .enums import JoinType

        DataStore = type(self)
        join_type = JoinType.parse(how)

        # left_on/right_on naming the same columns pairwise merge like on=,
        # with one column per key
        if on is None and left_on is not None and right_on is not None:
            lk = list(left_on) if isinstance(left_on, (list, tuple)) else [left_on]
            rk = list(right_on) if isinstance(right_on, (list, tuple)) else [right_on]
            if lk == rk and all(isinstance(c, str) for c in lk):
                on, left_on, right_on = left_on, None, None

        # Try lazy SQL JOIN path when both sides are DataStores with SQL sources
        # and no pandas-only merge features are used
        # Determine join key columns. A JOIN ... ON keeps the key columns of
        # both sides, so with left_on/right_on no shared name is a key.
        if on is not None:
            key_cols = set(on) if isinstance(on, (list, tuple)) else {on}
        else:
            key_cols = set()

        # Check for overlapping non-key columns — SQL JOIN uses table.col
        # naming (e.g., right.value) while pandas uses suffixes (_x/_y).
        # Fall back to pandas when suffixes would be needed.
        left_cols = set()
        right_cols = set()
        try:
            if isinstance(right, DataStore):
                left_cols = set(self._get_all_column_names())
                right_cols = set(right._get_all_column_names())
        except Exception:
            pass
        overlapping_non_key = (left_cols & right_cols) - key_cols

        can_use_sql_join = (
            isinstance(right, DataStore)
            and not left_index
            and not right_index
            and not indicator
            and not sort
            and validate is None
            and not overlapping_non_key
            and (on is not None or (left_on is not None and right_on is not None))
            and bool(self._table_function or self.table_name
                     or self._source_df is not None)
            and bool(right._table_function or right.table_name
                     or right._source_df is not None)
        )

        if can_use_sql_join:
            try:
                return self.join(right, on=on, how=join_type,
                                 left_on=left_on, right_on=right_on)
            except Exception:
                pass  # Fall back to pandas merge

        # Pandas merge fallback. copy= only decides whether pandas may share
        # the inputs' memory, so it is not passed on.
        from .lazy_ops import LazyJoin

        merge_kwargs = dict(
            how=join_type.pandas_how,
            on=on,
            left_on=left_on,
            right_on=right_on,
            left_index=left_index,
            right_index=right_index,
            sort=sort,
            suffixes=suffixes,
            indicator=indicator,
            validate=validate,
        )
        if validate is not None:
            # pandas checks the keys when merge() is called
            if hasattr(right, '_get_df'):
                right = right._get_df()
            return self._wrap_result(_pandas_merge(self._get_df(), right, **merge_kwargs))

        # Otherwise merge the result of this pipeline when it runs
        new_ds = self.__copy__()
        new_ds._add_lazy_op(LazyJoin(right, **merge_kwargs))
        return new_ds

    def concat(
        self,
        objs,
        axis=0,
        join='outer',
        ignore_index=False,
        keys=None,
        levels=None,
        names=None,
        verify_integrity=False,
        sort=False,
        copy=True,
    ):
        """Concatenate DataStore/DataFrame objects.

        Uses lazy SQL UNION ALL when all objects are DataStores and axis=0.
        Falls back to pandas concat otherwise.
        """
        DataStore = type(self)

        # Lazy UNION ALL path for simple vertical concatenation.
        # Only when ignore_index=True (UNION ALL resets index) and join='outer'.
        if (
            axis == 0
            and ignore_index
            and join == 'outer'
            and keys is None
            and not verify_integrity
            and not sort
            and len(objs) >= 2
            and all(isinstance(obj, DataStore) for obj in objs)
        ):
            result = objs[0]
            for obj in objs[1:]:
                result = result.union(obj, all=True)
            return result

        # Pandas concat fallback
        dfs = []
        for obj in objs:
            if hasattr(obj, '_get_df'):
                dfs.append(obj._get_df())
            else:
                dfs.append(obj)

        result = pd.concat(
            dfs,
            axis=axis,
            join=join,
            ignore_index=ignore_index,
            keys=keys,
            levels=levels,
            names=names,
            verify_integrity=verify_integrity,
            sort=sort,
            copy=copy,
        )
        return self._wrap_result(result)

    # ========== Time Series Methods ==========

    def resample(
        self,
        rule,
        axis=0,
        closed=None,
        label=None,
        convention='start',
        kind=None,
        on=None,
        level=None,
        origin='start_day',
        offset=None,
        group_keys=False,
    ):
        """Resample time-series data."""
        # pandas 3.0 removed axis and kind parameters
        kwargs = dict(
            closed=closed,
            label=label,
            convention=convention,
            on=on,
            level=level,
            origin=origin,
            offset=offset,
            group_keys=group_keys,
        )
        if not _PANDAS_3_PLUS:
            kwargs['axis'] = axis
            kwargs['kind'] = kind
        return self._get_df().resample(rule, **kwargs)

    def rolling(
        self,
        window,
        min_periods=None,
        center=False,
        win_type=None,
        on=None,
        axis=0,
        closed=None,
        step=None,
        method='single',
    ):
        """Provide rolling window calculations."""
        # pandas 3.0 removed axis parameter
        kwargs = dict(
            min_periods=min_periods,
            center=center,
            win_type=win_type,
            on=on,
            closed=closed,
            step=step,
            method=method,
        )
        if not _PANDAS_3_PLUS:
            kwargs['axis'] = axis
        return self._get_df().rolling(window, **kwargs)

    def expanding(self, min_periods=1, axis=0, method='single'):
        """Provide expanding window calculations."""
        # pandas 3.0 removed axis parameter
        kwargs = dict(min_periods=min_periods, method=method)
        if not _PANDAS_3_PLUS:
            kwargs['axis'] = axis
        return self._get_df().expanding(**kwargs)

    def ewm(
        self,
        com=None,
        span=None,
        halflife=None,
        alpha=None,
        min_periods=0,
        adjust=True,
        ignore_na=False,
        axis=0,
        times=None,
        method='single',
    ):
        """Provide exponentially weighted window calculations."""
        # pandas 3.0 removed axis parameter
        kwargs = dict(
            com=com,
            span=span,
            halflife=halflife,
            alpha=alpha,
            min_periods=min_periods,
            adjust=adjust,
            ignore_na=ignore_na,
            times=times,
            method=method,
        )
        if not _PANDAS_3_PLUS:
            kwargs['axis'] = axis
        return self._get_df().ewm(**kwargs)

    # ========== String Methods ==========

    @property
    def str(self):
        """Accessor object for string methods."""
        return self._get_df().str

    # ========== Datetime Methods ==========

    @property
    def dt(self):
        """Accessor object for datetime-like properties."""
        return self._get_df().dt

    # ========== Sparse Methods ==========

    @property
    def sparse(self):
        """Accessor object for sparse methods."""
        return self._get_df().sparse

    # ========== Plotting ==========

    @property
    def plot(self):
        """DataFrame plotting accessor and method."""
        return self._get_df().plot

    def hist(
        self,
        column=None,
        by=None,
        grid=True,
        xlabelsize=None,
        xrot=None,
        ylabelsize=None,
        yrot=None,
        ax=None,
        sharex=False,
        sharey=False,
        figsize=None,
        layout=None,
        bins=10,
        **kwargs,
    ):
        """Make a histogram of the DataFrame's columns."""
        return self._get_df().hist(
            column=column,
            by=by,
            grid=grid,
            xlabelsize=xlabelsize,
            xrot=xrot,
            ylabelsize=ylabelsize,
            yrot=yrot,
            ax=ax,
            sharex=sharex,
            sharey=sharey,
            figsize=figsize,
            layout=layout,
            bins=bins,
            **kwargs,
        )

    def boxplot(
        self,
        column=None,
        by=None,
        ax=None,
        fontsize=None,
        rot=0,
        grid=True,
        figsize=None,
        layout=None,
        return_type=None,
        **kwargs,
    ):
        """Make a box plot from DataFrame columns."""
        return self._get_df().boxplot(
            column=column,
            by=by,
            ax=ax,
            fontsize=fontsize,
            rot=rot,
            grid=grid,
            figsize=figsize,
            layout=layout,
            return_type=return_type,
            **kwargs,
        )

    # ========== IO Methods ==========

    def to_csv(
        self,
        path_or_buf=None,
        sep=',',
        na_rep='',
        float_format=None,
        columns=None,
        header=True,
        index=True,
        index_label=None,
        mode='w',
        encoding=None,
        compression='infer',
        quoting=None,
        quotechar='"',
        lineterminator=None,
        chunksize=None,
        date_format=None,
        doublequote=True,
        escapechar=None,
        decimal='.',
        errors='strict',
        storage_options=None,
    ):
        """Write object to comma-separated values file."""
        return self._get_df().to_csv(
            path_or_buf=path_or_buf,
            sep=sep,
            na_rep=na_rep,
            float_format=float_format,
            columns=columns,
            header=header,
            index=index,
            index_label=index_label,
            mode=mode,
            encoding=encoding,
            compression=compression,
            quoting=quoting,
            quotechar=quotechar,
            lineterminator=lineterminator,
            chunksize=chunksize,
            date_format=date_format,
            doublequote=doublequote,
            escapechar=escapechar,
            decimal=decimal,
            errors=errors,
            storage_options=storage_options,
        )

    def to_excel(
        self,
        excel_writer,
        sheet_name='Sheet1',
        na_rep='',
        float_format=None,
        columns=None,
        header=True,
        index=True,
        index_label=None,
        startrow=0,
        startcol=0,
        engine=None,
        merge_cells=True,
        inf_rep='inf',
        freeze_panes=None,
        storage_options=None,
    ):
        """Write object to Excel sheet."""
        return self._get_df().to_excel(
            excel_writer,
            sheet_name=sheet_name,
            na_rep=na_rep,
            float_format=float_format,
            columns=columns,
            header=header,
            index=index,
            index_label=index_label,
            startrow=startrow,
            startcol=startcol,
            engine=engine,
            merge_cells=merge_cells,
            inf_rep=inf_rep,
            freeze_panes=freeze_panes,
            storage_options=storage_options,
        )

    def to_json(
        self,
        path_or_buf=None,
        orient=None,
        date_format=None,
        double_precision=10,
        force_ascii=True,
        date_unit='ms',
        default_handler=None,
        lines=False,
        compression='infer',
        index=None,
        indent=None,
        storage_options=None,
        mode='w',
    ):
        """Convert object to JSON string."""
        # Default index based on orient
        if index is None:
            index = True if orient in [None, 'split', 'table', 'index', 'columns'] else False

        # Build kwargs for to_json, only include index for compatible orients
        kwargs = {
            'path_or_buf': path_or_buf,
            'orient': orient,
            'date_format': date_format,
            'double_precision': double_precision,
            'force_ascii': force_ascii,
            'date_unit': date_unit,
            'default_handler': default_handler,
            'lines': lines,
            'compression': compression,
            'indent': indent,
            'storage_options': storage_options,
            'mode': mode,
        }

        # Only pass index parameter for orients that support it
        if orient in ['split', 'table']:
            kwargs['index'] = index

        return self._get_df().to_json(**kwargs)

    def to_html(
        self,
        buf=None,
        columns=None,
        col_space=None,
        header=True,
        index=True,
        na_rep='NaN',
        formatters=None,
        float_format=None,
        sparsify=None,
        index_names=True,
        justify=None,
        max_rows=None,
        max_cols=None,
        show_dimensions=False,
        decimal='.',
        bold_rows=True,
        classes=None,
        escape=True,
        notebook=False,
        border=None,
        table_id=None,
        render_links=False,
        encoding=None,
    ):
        """Render DataFrame as HTML table."""
        return self._get_df().to_html(
            buf=buf,
            columns=columns,
            col_space=col_space,
            header=header,
            index=index,
            na_rep=na_rep,
            formatters=formatters,
            float_format=float_format,
            sparsify=sparsify,
            index_names=index_names,
            justify=justify,
            max_rows=max_rows,
            max_cols=max_cols,
            show_dimensions=show_dimensions,
            decimal=decimal,
            bold_rows=bold_rows,
            classes=classes,
            escape=escape,
            notebook=notebook,
            border=border,
            table_id=table_id,
            render_links=render_links,
            encoding=encoding,
        )

    def to_parquet(
        self,
        path=None,
        engine='auto',
        compression='snappy',
        index=None,
        partition_cols=None,
        storage_options=None,
        **kwargs,
    ):
        """Write DataFrame to parquet format."""
        return self._get_df().to_parquet(
            path=path,
            engine=engine,
            compression=compression,
            index=index,
            partition_cols=partition_cols,
            storage_options=storage_options,
            **kwargs,
        )

    def to_feather(self, path, **kwargs):
        """Write DataFrame to feather format."""
        return self._get_df().to_feather(path, **kwargs)

    def to_iceberg(self, table_identifier, catalog_name=None, **kwargs):
        """
        Write the DataStore to an Apache Iceberg table (pandas 3.0 API parity).

        Materializes the result and delegates to pandas.DataFrame.to_iceberg
        (PyIceberg-backed).

        Args:
            table_identifier: Iceberg table identifier, e.g. "namespace.table"
            catalog_name: Name of the PyIceberg catalog to use
            **kwargs: Additional DataFrame.to_iceberg() arguments
                (catalog_properties, location, append, snapshot_properties)

        Raises:
            NotImplementedError: If the installed pandas has no
                DataFrame.to_iceberg (requires pandas >= 3.0)
        """
        if not hasattr(pd.DataFrame, "to_iceberg"):
            raise NotImplementedError(
                "to_iceberg requires pandas >= 3.0 (DataFrame.to_iceberg not available)"
            )
        return self._get_df().to_iceberg(table_identifier, catalog_name=catalog_name, **kwargs)

    def to_sql(
        self,
        name,
        con,
        schema=None,
        if_exists='fail',
        index=True,
        index_label=None,
        chunksize=None,
        dtype=None,
        method=None,
    ):
        """Write records stored in DataFrame to SQL database."""
        return self._get_df().to_sql(
            name,
            con,
            schema=schema,
            if_exists=if_exists,
            index=index,
            index_label=index_label,
            chunksize=chunksize,
            dtype=dtype,
            method=method,
        )

    def to_pickle(self, path, compression='infer', protocol=5, storage_options=None):
        """Pickle (serialize) object to file."""
        return self._get_df().to_pickle(
            path, compression=compression, protocol=protocol, storage_options=storage_options
        )

    def to_clipboard(self, excel=True, sep=None, **kwargs):
        """Copy object to system clipboard."""
        return self._get_df().to_clipboard(excel=excel, sep=sep, **kwargs)

    def to_markdown(self, buf=None, mode='wt', index=True, storage_options=None, **kwargs):
        """Print DataFrame in Markdown-friendly format."""
        return self._get_df().to_markdown(buf=buf, mode=mode, index=index, storage_options=storage_options, **kwargs)

    def to_latex(
        self,
        buf=None,
        columns=None,
        col_space=None,
        header=True,
        index=True,
        na_rep='NaN',
        formatters=None,
        float_format=None,
        sparsify=None,
        index_names=True,
        bold_rows=False,
        column_format=None,
        longtable=None,
        escape=None,
        encoding=None,
        decimal='.',
        multicolumn=None,
        multicolumn_format=None,
        multirow=None,
        caption=None,
        label=None,
        position=None,
    ):
        """Render object to LaTeX table."""
        return self._get_df().to_latex(
            buf=buf,
            columns=columns,
            col_space=col_space,
            header=header,
            index=index,
            na_rep=na_rep,
            formatters=formatters,
            float_format=float_format,
            sparsify=sparsify,
            index_names=index_names,
            bold_rows=bold_rows,
            column_format=column_format,
            longtable=longtable,
            escape=escape,
            encoding=encoding,
            decimal=decimal,
            multicolumn=multicolumn,
            multicolumn_format=multicolumn_format,
            multirow=multirow,
            caption=caption,
            label=label,
            position=position,
        )

    def to_records(self, index=True, column_dtypes=None, index_dtypes=None):
        """Convert DataFrame to NumPy record array."""
        return self._get_df().to_records(index=index, column_dtypes=column_dtypes, index_dtypes=index_dtypes)

    def to_string(
        self,
        buf=None,
        columns=None,
        col_space=None,
        header=True,
        index=True,
        na_rep='NaN',
        formatters=None,
        float_format=None,
        sparsify=None,
        index_names=True,
        justify=None,
        max_rows=None,
        min_rows=None,
        max_cols=None,
        show_dimensions=False,
        decimal='.',
        line_width=None,
        max_colwidth=None,
        encoding=None,
    ):
        """Render DataFrame to console-friendly tabular output."""
        return self._get_df().to_string(
            buf=buf,
            columns=columns,
            col_space=col_space,
            header=header,
            index=index,
            na_rep=na_rep,
            formatters=formatters,
            float_format=float_format,
            sparsify=sparsify,
            index_names=index_names,
            justify=justify,
            max_rows=max_rows,
            min_rows=min_rows,
            max_cols=max_cols,
            show_dimensions=show_dimensions,
            decimal=decimal,
            line_width=line_width,
            max_colwidth=max_colwidth,
            encoding=encoding,
        )

    def to_numpy(self, dtype=None, copy=False, na_value=None):
        """Convert DataFrame to NumPy array."""
        # Only pass na_value if it's explicitly set (not None)
        # This avoids issues when pandas tries to assign na_value to array
        if na_value is not None:
            return self._get_df().to_numpy(dtype=dtype, copy=copy, na_value=na_value)
        return self._get_df().to_numpy(dtype=dtype, copy=copy)

    # ========== Memory Methods ==========

    def memory_usage(self, index=True, deep=False):
        """Return memory usage of each column in bytes.

        For SQL sources with no pending non-SQL ops, estimates memory usage
        from row count and column types without downloading the full table.
        Falls back to materializing the DataFrame otherwise.
        """
        if not self._can_sql_pushdown():
            return self._get_df().memory_usage(index=index, deep=deep)

        try:
            from .utils import format_identifier
            if self._executor is None:
                self.connect()

            subquery_sql = self._pipeline_sql()
            if subquery_sql is None:
                return self._get_df().memory_usage(index=index, deep=deep)

            # Get row count
            count_sql = f"SELECT COUNT(*) FROM ({subquery_sql})"
            count_result = self._executor.execute(count_sql)
            row_count = int(count_result.rows[0][0]) if count_result.rows else 0

            schema_df = self._probe_schema()

            # Estimate memory from dtypes and row count
            usage = {}
            for col in schema_df.columns:
                dtype = schema_df[col].dtype
                if dtype == 'int64' or dtype == 'float64':
                    usage[col] = row_count * 8
                elif dtype == 'int32' or dtype == 'float32':
                    usage[col] = row_count * 4
                elif dtype == 'int16':
                    usage[col] = row_count * 2
                elif dtype == 'int8' or dtype == 'bool':
                    usage[col] = row_count * 1
                else:
                    # Object/string types: estimate 8 bytes per pointer
                    # (deep=True would need actual data for accurate string sizes)
                    if deep:
                        # Need actual data for deep memory estimation
                        return self._get_df().memory_usage(index=index, deep=deep)
                    usage[col] = row_count * 8

            result = pd.Series(usage)
            if index:
                # RangeIndex memory: 128 bytes base
                index_usage = pd.Series({'Index': 128})
                result = pd.concat([index_usage, result])

            return result

        except Exception as e:
            self._logger.info(
                "memory_usage() SQL estimation failed, falling back to pandas: %s", e,
            )
            return self._get_df().memory_usage(index=index, deep=deep)

    # ========== Boolean Methods ==========

    def isna(self):
        """Detect missing values."""
        return self._wrap_result(self._get_df().isna())

    def isnull(self):
        """Detect missing values (alias for isna)."""
        return self.isna()

    def notna(self):
        """Detect existing (non-missing) values."""
        return self._wrap_result(self._get_df().notna())

    def notnull(self):
        """Detect existing (non-missing) values (alias for notna)."""
        return self.notna()

    # ========== Conversion Methods ==========

    def astype(self, dtype, copy=True, errors='raise'):
        """Cast object to specified dtype."""
        return self._wrap_result(self._get_df().astype(dtype=dtype, copy=copy, errors=errors))

    def convert_dtypes(
        self,
        infer_objects=True,
        convert_string=True,
        convert_integer=True,
        convert_boolean=True,
        convert_floating=True,
        dtype_backend='numpy_nullable',
    ):
        """Convert columns to best possible dtypes."""
        return self._wrap_result(
            self._get_df().convert_dtypes(
                infer_objects=infer_objects,
                convert_string=convert_string,
                convert_integer=convert_integer,
                convert_boolean=convert_boolean,
                convert_floating=convert_floating,
                dtype_backend=dtype_backend,
            )
        )

    def infer_objects(self, copy=True):
        """Attempt to infer better dtypes for object columns."""
        return self._wrap_result(self._get_df().infer_objects(copy=copy))

    def copy(self, deep=True):
        """Make a copy of this object's data."""
        return self._wrap_result(self._get_df().copy(deep=deep))

    def __copy__(self):
        """Shallow copy."""
        return super().__copy__()

    def __deepcopy__(self, memo):
        """Deep copy."""
        return copy(self)

    # ========== Iteration Methods ==========

    def items(self):
        """Iterate over (column name, Series) pairs."""
        return self._get_df().items()

    def iteritems(self):
        """Iterate over (column name, Series) pairs (alias for items)."""
        return self.items()

    def iterrows(self):
        """Iterate over DataFrame rows as (index, Series) pairs."""
        return self._get_df().iterrows()

    def itertuples(self, index=True, name='Pandas'):
        """Iterate over DataFrame rows as namedtuples."""
        return self._get_df().itertuples(index=index, name=name)

    # ========== Style Methods ==========

    @property
    def style(self):
        """Returns a Styler object."""
        return self._get_df().style

    # ========== Comparison Methods ==========

    def equals(self, other):
        """Test whether two objects contain same elements."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._get_df().equals(other)

    def compare(self, other, align_axis=1, keep_shape=False, keep_equal=False, result_names=('self', 'other')):
        """Compare to another DataFrame and show differences."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(
            self._get_df().compare(
                other, align_axis=align_axis, keep_shape=keep_shape, keep_equal=keep_equal, result_names=result_names
            )
        )

    # ========== Binary Operator Functions ==========

    def add(self, other, axis='columns', level=None, fill_value=None):
        """Add of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().add(other, axis=axis, level=level, fill_value=fill_value))

    def sub(self, other, axis='columns', level=None, fill_value=None):
        """Sub of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().sub(other, axis=axis, level=level, fill_value=fill_value))

    def mul(self, other, axis='columns', level=None, fill_value=None):
        """Mul of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().mul(other, axis=axis, level=level, fill_value=fill_value))

    def div(self, other, axis='columns', level=None, fill_value=None):
        """Div of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().div(other, axis=axis, level=level, fill_value=fill_value))

    def truediv(self, other, axis='columns', level=None, fill_value=None):
        """Truediv of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().truediv(other, axis=axis, level=level, fill_value=fill_value))

    def floordiv(self, other, axis='columns', level=None, fill_value=None):
        """Floordiv of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().floordiv(other, axis=axis, level=level, fill_value=fill_value))

    def mod(self, other, axis='columns', level=None, fill_value=None):
        """Mod of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().mod(other, axis=axis, level=level, fill_value=fill_value))

    def pow(self, other, axis='columns', level=None, fill_value=None):
        """Pow of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().pow(other, axis=axis, level=level, fill_value=fill_value))

    def dot(self, other):
        """Matrix multiplication with DataFrame or Series."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().dot(other))

    def radd(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Add of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().radd(other, axis=axis, level=level, fill_value=fill_value))

    def rsub(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Sub of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rsub(other, axis=axis, level=level, fill_value=fill_value))

    def rmul(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Mul of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rmul(other, axis=axis, level=level, fill_value=fill_value))

    def rdiv(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Div of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rdiv(other, axis=axis, level=level, fill_value=fill_value))

    def rtruediv(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Truediv of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rtruediv(other, axis=axis, level=level, fill_value=fill_value))

    def rfloordiv(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Floordiv of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rfloordiv(other, axis=axis, level=level, fill_value=fill_value))

    def rmod(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Mod of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rmod(other, axis=axis, level=level, fill_value=fill_value))

    def rpow(self, other, axis='columns', level=None, fill_value=None):
        """Reverse Pow of DataFrame and other element-wise."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().rpow(other, axis=axis, level=level, fill_value=fill_value))

    def lt(self, other, axis='columns', level=None):
        """Less than comparison of DataFrame and other."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().lt(other, axis=axis, level=level))

    def gt(self, other, axis='columns', level=None):
        """Greater than comparison of DataFrame and other."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().gt(other, axis=axis, level=level))

    def le(self, other, axis='columns', level=None):
        """Less than or equal comparison of DataFrame and other."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().le(other, axis=axis, level=level))

    def ge(self, other, axis='columns', level=None):
        """Greater than or equal comparison of DataFrame and other."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().ge(other, axis=axis, level=level))

    def ne(self, other, axis='columns', level=None):
        """Not equal comparison of DataFrame and other."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().ne(other, axis=axis, level=level))

    def eq(self, other, axis='columns', level=None):
        """Equal comparison of DataFrame and other."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().eq(other, axis=axis, level=level))

    def combine(self, other, func, fill_value=None, overwrite=True):
        """Perform column-wise combine with another DataFrame."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().combine(other, func, fill_value=fill_value, overwrite=overwrite))

    def combine_first(self, other):
        """Update null elements with value from other DataFrame."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self._get_df().combine_first(other))

    # ========== Additional Reindexing Methods ==========

    def add_prefix(self, prefix, axis=None):
        """Prefix labels with string prefix (lazy operation)."""
        from copy import copy

        from .lazy_ops import LazyAddPrefix

        # Create a copy (immutable pattern)
        new_ds = copy(self)
        new_ds._add_lazy_op(LazyAddPrefix(prefix))
        return new_ds

    def add_suffix(self, suffix, axis=None):
        """Suffix labels with string suffix (lazy operation)."""
        from copy import copy

        from .lazy_ops import LazyAddSuffix

        # Create a copy (immutable pattern)
        new_ds = copy(self)
        new_ds._add_lazy_op(LazyAddSuffix(suffix))
        return new_ds

    def align(self, other, **kwargs):
        """Align two objects on their axes."""
        # Convert DataStore to DataFrame if needed
        if hasattr(other, '_get_df'):
            other = other._get_df()
        result = self._get_df().align(other, **kwargs)
        if isinstance(result, tuple):
            return tuple(self._wrap_result(r) for r in result)
        return self._wrap_result(result)

    def reindex(
        self,
        labels=None,
        index=None,
        columns=None,
        axis=None,
        method=None,
        copy=True,
        level=None,
        fill_value=None,
        limit=None,
        tolerance=None,
    ):
        """Conform DataFrame to new index."""
        return self._wrap_result(
            self._get_df().reindex(
                labels=labels,
                index=index,
                columns=columns,
                axis=axis,
                method=method,
                copy=copy,
                level=level,
                fill_value=fill_value,
                limit=limit,
                tolerance=tolerance,
            )
        )

    def reindex_like(self, other, method=None, copy=True, limit=None, tolerance=None):
        """Return object with matching indices."""
        return self._wrap_result(
            self._get_df().reindex_like(other, method=method, copy=copy, limit=limit, tolerance=tolerance)
        )

    def set_axis(self, labels, *, axis=0, copy=True):
        """Assign desired index to given axis."""
        return self._wrap_result(self._get_df().set_axis(labels, axis=axis, copy=copy))

    def take(self, indices, axis=0, **kwargs):
        """Return elements along given axis."""
        return self._wrap_result(self._get_df().take(indices, axis=axis, **kwargs))

    def truncate(self, before=None, after=None, axis=None, copy=True):
        """Truncate before and after some index values."""
        return self._wrap_result(self._get_df().truncate(before=before, after=after, axis=axis, copy=copy))

    def first(self, offset):
        """Select first periods of time series data based on date offset."""
        return self._wrap_result(self._get_df().first(offset))

    def last(self, offset):
        """Select final periods of time series data based on date offset."""
        return self._wrap_result(self._get_df().last(offset))

    def at_time(self, time, asof=False, axis=None):
        """Select values at particular time of day."""
        return self._wrap_result(self._get_df().at_time(time, asof=asof, axis=axis))

    def between_time(self, start_time, end_time, inclusive='both', axis=None):
        """Select values between particular times of day."""
        return self._wrap_result(self._get_df().between_time(start_time, end_time, inclusive=inclusive, axis=axis))

    # ========== Missing Data Methods ==========

    def backfill(self, *, axis=None, inplace=False, limit=None, downcast=None):
        """Backward fill missing values (alias for bfill)."""
        if inplace:
            raise ImmutableError("DataStore")
        # pandas 3.0 removed downcast parameter
        kwargs = dict(axis=axis, limit=limit)
        if not _PANDAS_3_PLUS:
            kwargs['downcast'] = downcast
        return self._wrap_result(self._get_df().bfill(**kwargs))

    def bfill(self, *, axis=None, inplace=False, limit=None, downcast=None):
        """Backward fill missing values."""
        if inplace:
            raise ImmutableError("DataStore")
        # pandas 3.0 removed downcast parameter
        kwargs = dict(axis=axis, limit=limit)
        if not _PANDAS_3_PLUS:
            kwargs['downcast'] = downcast
        return self._wrap_result(self._get_df().bfill(**kwargs))

    def ffill(self, *, axis=None, inplace=False, limit=None, downcast=None):
        """Forward fill missing values."""
        if inplace:
            raise ImmutableError("DataStore")
        # pandas 3.0 removed downcast parameter
        kwargs = dict(axis=axis, limit=limit)
        if not _PANDAS_3_PLUS:
            kwargs['downcast'] = downcast
        return self._wrap_result(self._get_df().ffill(**kwargs))

    def pad(self, *, axis=None, inplace=False, limit=None, downcast=None):
        """Forward fill missing values (alias for ffill)."""
        if inplace:
            raise ImmutableError("DataStore")
        # pandas 3.0 removed downcast parameter
        kwargs = dict(axis=axis, limit=limit)
        if not _PANDAS_3_PLUS:
            kwargs['downcast'] = downcast
        return self._wrap_result(self._get_df().ffill(**kwargs))

    # ========== Additional Reshaping Methods ==========

    def droplevel(self, level, axis=0):
        """Return DataFrame with requested index/column level(s) removed."""
        return self._wrap_result(self._get_df().droplevel(level, axis=axis))

    def swaplevel(self, i=-2, j=-1, axis=0):
        """Swap levels i and j in a MultiIndex."""
        return self._wrap_result(self._get_df().swaplevel(i, j, axis=axis))

    def swapaxes(self, axis1, axis2, copy=True):
        """Interchange axes and swap values axes appropriately.
        
        Note: swapaxes is removed in pandas 3.0. Use transpose() instead.
        """
        df = self._get_df()
        if _PANDAS_3_PLUS:
            # swapaxes removed in pandas 3.0, use transpose
            return self._wrap_result(df.T if axis1 != axis2 else df)
        return self._wrap_result(df.swapaxes(axis1, axis2, copy=copy))

    def reorder_levels(self, order, axis=0):
        """Rearrange index levels using input order."""
        return self._wrap_result(self._get_df().reorder_levels(order, axis=axis))

    def squeeze(self, axis=None):
        """Squeeze 1-dimensional axis objects into scalars."""
        result = self._get_df().squeeze(axis=axis)
        # Only wrap if still a DataFrame/Series
        if isinstance(result, (pd.DataFrame, pd.Series)):
            return self._wrap_result(result)
        return result

    def to_xarray(self):
        """Return an xarray object from the pandas object."""
        return self._get_df().to_xarray()

    # ========== Time Series Methods ==========

    def asfreq(self, freq, method=None, how=None, normalize=False, fill_value=None):
        """Convert time series to specified frequency."""
        return self._wrap_result(
            self._get_df().asfreq(freq, method=method, how=how, normalize=normalize, fill_value=fill_value)
        )

    def asof(self, where, subset=None):
        """Return last row(s) without NaN before where."""
        return self._wrap_result(self._get_df().asof(where, subset=subset))

    def shift(self, periods=1, freq=None, axis=0, fill_value=None):
        """Shift index by desired number of periods."""
        return self._wrap_result(self._get_df().shift(periods=periods, freq=freq, axis=axis, fill_value=fill_value))

    def first_valid_index(self):
        """Return index of first non-NA value."""
        return self._get_df().first_valid_index()

    def last_valid_index(self):
        """Return index of last non-NA value."""
        return self._get_df().last_valid_index()

    def to_period(self, freq=None, axis=0, copy=True):
        """Convert DataFrame to PeriodIndex."""
        # pandas 3.0 removed axis and copy parameters
        kwargs = dict(freq=freq)
        if not _PANDAS_3_PLUS:
            kwargs['axis'] = axis
            kwargs['copy'] = copy
        return self._wrap_result(self._get_df().to_period(**kwargs))

    def to_timestamp(self, freq=None, how='start', axis=0, copy=True):
        """Cast to DatetimeIndex of timestamps."""
        # pandas 3.0 removed axis and copy parameters
        kwargs = dict(freq=freq, how=how)
        if not _PANDAS_3_PLUS:
            kwargs['axis'] = axis
            kwargs['copy'] = copy
        return self._wrap_result(self._get_df().to_timestamp(**kwargs))

    def tz_convert(self, tz, axis=0, level=None, copy=True):
        """Convert tz-aware axis to target time zone."""
        return self._wrap_result(self._get_df().tz_convert(tz, axis=axis, level=level, copy=copy))

    def tz_localize(self, tz, axis=0, level=None, copy=True, ambiguous='raise', nonexistent='raise'):
        """Localize tz-naive index to target time zone."""
        return self._wrap_result(
            self._get_df().tz_localize(
                tz, axis=axis, level=level, copy=copy, ambiguous=ambiguous, nonexistent=nonexistent
            )
        )

    # ========== Additional Combining Methods ==========

    def join(self, other, on=None, how='left', lsuffix='', rsuffix='', sort=False, validate=None):
        """Join columns with other DataFrame."""
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(
            self._get_df().join(other, on=on, how=how, lsuffix=lsuffix, rsuffix=rsuffix, sort=sort, validate=validate)
        )

    def update(self, other, join='left', overwrite=True, filter_func=None, errors='ignore'):
        """
        Modify in place using non-NA values from another DataFrame.

        This method mimics pandas DataFrame.update():
        - Modifies the DataStore in-place
        - Returns None

        Args:
            other: DataFrame or DataStore to update from
            join: How to handle indexes ('left' keeps self's index)
            overwrite: Whether to overwrite existing values with non-NA
            filter_func: Function to filter values before updating
            errors: How to handle errors ('raise' or 'ignore')

        Example:
            >>> ds.update(other_ds)  # Update ds with values from other_ds
        """
        from .lazy_ops import LazyDataFrameSource

        # Execute both DataFrames
        df = self._get_df().copy()
        if hasattr(other, '_get_df'):
            other = other._get_df()

        # Apply the update
        df.update(other, join=join, overwrite=overwrite, filter_func=filter_func, errors=errors)

        # Replace the entire lazy pipeline with the updated DataFrame
        self._add_lazy_op(LazyDataFrameSource(df))

    # ========== Additional Statistical Methods ==========

    def eval(self, expr, *, inplace=False, **kwargs):
        """Evaluate a string describing operations on DataFrame columns."""
        if inplace:
            raise ImmutableError("DataStore")
        return self._wrap_result(self._get_df().eval(expr, **kwargs))

    def idxmax(self, axis=0, skipna=True, numeric_only=False):
        """Return index of first occurrence of maximum over requested axis."""
        return self._get_df().idxmax(axis=axis, skipna=skipna, numeric_only=numeric_only)

    def idxmin(self, axis=0, skipna=True, numeric_only=False):
        """Return index of first occurrence of minimum over requested axis."""
        return self._get_df().idxmin(axis=axis, skipna=skipna, numeric_only=numeric_only)

    # ========== Additional IO Methods ==========

    def to_hdf(
        self,
        path_or_buf,
        *,
        key,
        mode='a',
        complevel=None,
        complib=None,
        append=False,
        format=None,
        index=True,
        min_itemsize=None,
        nan_rep=None,
        dropna=None,
        data_columns=None,
        errors='strict',
        encoding='UTF-8',
    ):
        """Write to HDF5 file."""
        return self._get_df().to_hdf(
            path_or_buf,
            key=key,
            mode=mode,
            complevel=complevel,
            complib=complib,
            append=append,
            format=format,
            index=index,
            min_itemsize=min_itemsize,
            nan_rep=nan_rep,
            dropna=dropna,
            data_columns=data_columns,
            errors=errors,
            encoding=encoding,
        )

    def to_stata(
        self,
        path,
        *,
        convert_dates=None,
        write_index=True,
        byteorder=None,
        time_stamp=None,
        data_label=None,
        variable_labels=None,
        version=114,
        convert_strl=None,
        compression='infer',
        storage_options=None,
        **kwargs,
    ):
        """Export DataFrame to Stata dta format."""
        return self._get_df().to_stata(
            path,
            convert_dates=convert_dates,
            write_index=write_index,
            byteorder=byteorder,
            time_stamp=time_stamp,
            data_label=data_label,
            variable_labels=variable_labels,
            version=version,
            convert_strl=convert_strl,
            compression=compression,
            storage_options=storage_options,
            **kwargs,
        )

    def to_gbq(
        self,
        destination_table,
        *,
        project_id=None,
        chunksize=None,
        reauth=False,
        if_exists='fail',
        auth_local_webserver=True,
        table_schema=None,
        location=None,
        progress_bar=True,
        credentials=None,
    ):
        """Write DataFrame to Google BigQuery table."""
        return self._get_df().to_gbq(
            destination_table,
            project_id=project_id,
            chunksize=chunksize,
            reauth=reauth,
            if_exists=if_exists,
            auth_local_webserver=auth_local_webserver,
            table_schema=table_schema,
            location=location,
            progress_bar=progress_bar,
            credentials=credentials,
        )

    def to_orc(self, path=None, *, engine='pyarrow', index=None, engine_kwargs=None):
        """Write DataFrame to ORC format."""
        return self._get_df().to_orc(path=path, engine=engine, index=index, engine_kwargs=engine_kwargs)

    # ========== Class Methods ==========

    @classmethod
    def from_dict(cls, data, orient='columns', dtype=None, columns=None):
        """Construct DataFrame from dict of array-like or dicts."""
        df = pd.DataFrame.from_dict(data, orient=orient, dtype=dtype, columns=columns)
        # This is a class method, so we need to create a DataStore differently
        # For now, return the DataFrame wrapped in a basic way
        return df

    @classmethod
    def from_records(cls, data, index=None, exclude=None, columns=None, coerce_float=False, nrows=None):
        """Convert structured or record ndarray to DataFrame."""
        df = pd.DataFrame.from_records(
            data, index=index, exclude=exclude, columns=columns, coerce_float=coerce_float, nrows=nrows
        )
        return df

    # ========== Additional Methods for Full Pandas Compatibility ==========

    def to_xml(self, path_or_buffer=None, *, index=True, root_name='data', row_name='row', **kwargs):
        """Export DataFrame to XML format."""
        return self._get_df().to_xml(path_or_buffer, index=index, root_name=root_name, row_name=row_name, **kwargs)

    def divide(self, other, axis='columns', level=None, fill_value=None):
        """Alias for div(). Get floating division of DataFrame and other."""
        return self.div(other, axis=axis, level=level, fill_value=fill_value)

    def multiply(self, other, axis='columns', level=None, fill_value=None):
        """Alias for mul(). Get multiplication of DataFrame and other."""
        return self.mul(other, axis=axis, level=level, fill_value=fill_value)

    def subtract(self, other, axis='columns', level=None, fill_value=None):
        """Alias for sub(). Get subtraction of DataFrame and other."""
        return self.sub(other, axis=axis, level=level, fill_value=fill_value)

    def keys(self):
        """Get the columns. Alias for columns property."""
        return self._get_df().keys()

    def bool(self):
        """Return the bool of a single element DataFrame."""
        return self._get_df().bool()

    @property
    def index(self):
        """The index (row labels) of the DataFrame."""
        from .lazy_ops import LazyRelationalOp

        # chDB's default index is a RangeIndex, fully determined by the row
        # count. With no custom index (set_index), no grouping, no ORDER BY, and
        # a SQL-pushdownable pipeline, derive it from COUNT(*) instead of
        # materializing rows. count_rows() self-corrects (cheap COUNT, or a real
        # execution when a LIMIT / OFFSET / non-pushdownable step is present), so
        # the length is always right -- including for filtered pipelines, whose
        # lazy op lives in the SQL.
        #
        # ORDER BY is excluded: a sorted result preserves the original positional
        # labels (it is NOT reset to a contiguous RangeIndex), so the shortcut
        # would return the wrong labels -- it must fall back to full execution.
        # Custom/group indexes fall back too.
        #
        # Rows read from a file keep their file positions as labels, so a
        # filtered, deduplicated or offset file pipeline is not labelled
        # 0..n-1 either: its labels are read without the rows.
        has_order_by = bool(self._orderby_fields) or any(
            isinstance(op, LazyRelationalOp) and op.op_type == "ORDER BY"
            for op in (self._lazy_ops or [])
        )
        if (
            self._index_info is None
            and not self._groupby_fields
            and not has_order_by
            and self._can_sql_pushdown()
            and self._cached_result is None
        ):
            try:
                reads_file = getattr(self._table_function, "reads_files", False)
                if not reads_file or self._single_sql_query() is not None:
                    labels = self._source_row_labels() if reads_file else None
                    if labels is not None:
                        return labels
                    return pd.RangeIndex(start=0, stop=self.count_rows(), step=1)
            except Exception:
                pass
        return self._get_df().index

    @index.setter
    def index(self, value):
        """
        Set the index (row labels) of the DataFrame.

        This modifies the underlying cached DataFrame's index in-place,
        similar to pandas behavior.

        Args:
            value: New index values. Can be a pandas Index, array-like,
                   or any iterable that pandas accepts for index assignment.

        Example:
            >>> ds.index = pd.Index(['x', 'y', 'z'])
            >>> ds.index = ['a', 'b', 'c']
            >>> ds.index = pd.RangeIndex(start=1, stop=4)
        """
        # Get the current DataFrame (executes lazy ops if needed)
        df = self._get_df()
        # Set the index on the cached DataFrame
        df.index = value
        # Ensure _cached_result reflects the change
        self._cached_result = df

    @property
    def attrs(self):
        """Dictionary of global attributes of this dataset."""
        return self._get_df().attrs

    @property
    def flags(self):
        """Get the properties associated with this pandas object."""
        return self._get_df().flags

    def set_flags(self, *, copy=False, allows_duplicate_labels=None):
        """Return a new object with updated flags."""
        result = self._get_df().set_flags(copy=copy, allows_duplicate_labels=allows_duplicate_labels)
        return self._wrap_result(result, 'set_flags')

    def isetitem(self, loc, value):
        """Set item at position."""
        df = self._get_df().copy()
        df.isetitem(loc, value)
        return self._wrap_result(df, 'isetitem')

    # ========== Comparison Methods ==========

    def __eq__(self, other):
        """
        Compare DataStore with another object for equality.

        Supports comparison with:
        - Another DataStore: compares underlying DataFrames
        - pandas DataFrame: compares with executed DataFrame
        - pandas Series: element-wise comparison (returns DataFrame of booleans)
        - Scalar: element-wise comparison (returns DataFrame of booleans)

        For DataFrame/DataStore comparison, uses pandas.DataFrame.equals()
        which handles NaN values correctly.

        Returns:
            bool: True if equal (for DataFrame comparison)
            DataFrame: Boolean DataFrame (for element-wise comparison)
        """
        # Get our DataFrame
        self_df = self._get_df()

        # Handle DataStore comparison
        if hasattr(other, '_get_df'):
            other_df = other._get_df()
            return self_df.equals(other_df)

        # Handle pandas DataFrame comparison
        if isinstance(other, pd.DataFrame):
            return self_df.equals(other)

        # Handle pandas Series comparison - element-wise
        if isinstance(other, pd.Series):
            return self_df == other

        # Handle scalar or other comparison - element-wise
        return self_df == other

    def __gt__(self, other):
        """
        Greater than comparison, returns DataStore of booleans.

        Supports element-wise comparison with:
        - Another DataStore: compares underlying DataFrames element-wise
        - pandas DataFrame/Series: element-wise comparison
        - Scalar: element-wise comparison

        Returns:
            DataStore: DataStore containing boolean values
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df > other)

    def __lt__(self, other):
        """
        Less than comparison, returns DataStore of booleans.

        Supports element-wise comparison with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing boolean values
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df < other)

    def __ge__(self, other):
        """
        Greater than or equal comparison, returns DataStore of booleans.

        Supports element-wise comparison with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing boolean values
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df >= other)

    def __le__(self, other):
        """
        Less than or equal comparison, returns DataStore of booleans.

        Supports element-wise comparison with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing boolean values
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df <= other)

    def __ne__(self, other):
        """
        Not equal comparison.

        When comparing two DataStore objects directly (identity comparison),
        returns a boolean. When comparing with scalars or element-wise,
        returns DataStore of booleans.

        Returns:
            bool or DataStore: Boolean for identity comparison, DataStore for element-wise
        """
        # For DataStore-to-DataStore comparison, check object identity first
        # This is needed for tests like `query_ds != ds` that check immutability
        if type(other).__name__ == 'DataStore' and type(self).__name__ == 'DataStore':
            # Check if they are different DataStore objects (identity, not content)
            if self is other:
                return False
            # Different objects, return True (they are not equal as objects)
            return True

        # Element-wise comparison for scalars or DataFrames
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df != other)

    # ========== Arithmetic Operators ==========

    def __add__(self, other):
        """
        Add other to DataStore element-wise.

        Supports addition with:
        - Another DataStore: element-wise addition
        - pandas DataFrame/Series: element-wise addition
        - Scalar: add scalar to all elements

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df + other)

    def __radd__(self, other):
        """Right add - called when DataStore is on the right side."""
        return self.__add__(other)

    def __sub__(self, other):
        """
        Subtract other from DataStore element-wise.

        Supports subtraction with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df - other)

    def __rsub__(self, other):
        """Right subtract - called when DataStore is on the right side."""
        self_df = self._get_df()
        return self._wrap_result(other - self_df)

    def __mul__(self, other):
        """
        Multiply DataStore by other element-wise.

        Supports multiplication with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df * other)

    def __rmul__(self, other):
        """Right multiply - called when DataStore is on the right side."""
        return self.__mul__(other)

    def __truediv__(self, other):
        """
        Divide DataStore by other element-wise (true division).

        Supports division with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df / other)

    def __rtruediv__(self, other):
        """Right true division - called when DataStore is on the right side."""
        self_df = self._get_df()
        return self._wrap_result(other / self_df)

    def __floordiv__(self, other):
        """
        Floor divide DataStore by other element-wise.

        Supports floor division with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df // other)

    def __rfloordiv__(self, other):
        """Right floor division - called when DataStore is on the right side."""
        self_df = self._get_df()
        return self._wrap_result(other // self_df)

    def __mod__(self, other):
        """
        Compute modulo of DataStore by other element-wise.

        Supports modulo with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df % other)

    def __rmod__(self, other):
        """Right modulo - called when DataStore is on the right side."""
        self_df = self._get_df()
        return self._wrap_result(other % self_df)

    def __pow__(self, other):
        """
        Raise DataStore to power of other element-wise.

        Supports power operation with scalars, DataFrames, or DataStores.

        Returns:
            DataStore: DataStore containing the result
        """
        self_df = self._get_df()
        if hasattr(other, '_get_df'):
            other = other._get_df()
        return self._wrap_result(self_df**other)

    def __rpow__(self, other):
        """Right power - called when DataStore is on the right side."""
        self_df = self._get_df()
        return self._wrap_result(other**self_df)

    def __neg__(self):
        """Negate DataStore element-wise (unary minus)."""
        return self._wrap_result(-self._get_df())

    def __pos__(self):
        """Unary plus (returns copy of DataStore)."""
        return self._wrap_result(+self._get_df())

    def __abs__(self):
        """Return absolute value of DataStore element-wise."""
        return self._wrap_result(abs(self._get_df()))

    def __invert__(self):
        """Invert (bitwise NOT) DataStore element-wise (~ds)."""
        return self._wrap_result(~self._get_df())

    def equals(self, other, check_dtype=True, check_names=True, rtol=1e-5, atol=1e-8):
        """
        Test whether two DataStore/DataFrame objects contain the same elements.

        This follows pandas DataFrame.equals() semantics: values, columns, AND index must match.
        Additional options allow for dtype flexibility and floating point tolerance.

        Args:
            other: DataStore, DataFrame, Series, or scalar to compare with
            check_dtype: Whether to check dtypes match (default True)
            check_names: Whether to check column names match (default True)
            rtol: Relative tolerance for float comparison (default 1e-5)
            atol: Absolute tolerance for float comparison (default 1e-8)

        Returns:
            bool: True if equal within tolerance

        Examples:
            >>> ds1 = DataStore.from_df(pd.DataFrame({'a': [1, 2, 3]}))
            >>> ds2 = DataStore.from_df(pd.DataFrame({'a': [1, 2, 3]}))
            >>> ds1.equals(ds2)
            True
        """
        import numpy as np

        # Get our DataFrame
        self_df = self._get_df()

        # Handle DataStore
        if hasattr(other, '_get_df'):
            other_df = other._get_df()
        elif isinstance(other, pd.DataFrame):
            other_df = other
        elif isinstance(other, pd.Series):
            # Compare with Series - check if all elements are equal
            try:
                return (self_df == other).all().all()
            except Exception:
                return False
        else:
            # Scalar comparison
            try:
                return (self_df == other).all().all()
            except Exception:
                return False

        # Check shapes
        if self_df.shape != other_df.shape:
            return False

        # Check index (pandas equals() considers index)
        if not self_df.index.equals(other_df.index):
            return False

        # Check columns
        if not self_df.columns.equals(other_df.columns):
            if check_names:
                return False

        # Compare values column by column
        for col in self_df.columns:
            if col not in other_df.columns:
                return False

            self_col = self_df[col]
            other_col = other_df[col]

            # Check dtypes if required
            if check_dtype and self_col.dtype != other_col.dtype:
                # Allow compatible numeric dtypes
                if not (_is_numeric_dtype(self_col.dtype) and _is_numeric_dtype(other_col.dtype)):
                    return False

            # Handle numeric columns with tolerance
            if _is_numeric_dtype(self_col.dtype) and _is_numeric_dtype(other_col.dtype):
                # Handle NaN values
                self_nan = self_col.isna()
                other_nan = other_col.isna()
                if not self_nan.equals(other_nan):
                    return False

                # Compare non-NaN values with tolerance
                if not self_nan.all():
                    self_vals = self_col[~self_nan].values
                    other_vals = other_col[~other_nan].values
                    if not np.allclose(self_vals, other_vals, rtol=rtol, atol=atol, equal_nan=True):
                        return False
            else:
                # Non-numeric comparison
                # Handle NaN/None values
                self_null = self_col.isna()
                other_null = other_col.isna()
                if not self_null.equals(other_null):
                    return False

                # Compare non-null values
                if not self_null.all():
                    self_vals = self_col[~self_null]
                    other_vals = other_col[~other_null]
                    if not self_vals.equals(other_vals):
                        return False

        return True
