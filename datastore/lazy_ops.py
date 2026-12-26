"""
Lazy operation system for DataStore.

This module implements a lazy evaluation system where operations are recorded
and only executed when execution is triggered (e.g., print, to_df()).
"""

from typing import Any, Dict, List, Optional, Tuple, Union, TYPE_CHECKING
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np

from .expressions import (
    Expression,
    Field,
    Literal,
    ArithmeticExpression,
    is_star_item,
    projection_name,
)
from .config import get_logger


def _needs_memory_copy(df: pd.DataFrame) -> bool:
    """
    Check if a DataFrame has a memory layout that is incompatible with chDB's Python() table function.

    When a pandas DataFrame is created from a 2D numpy array, columns become
    non-contiguous strided views into the original array's memory. chDB's Python()
    table function cannot correctly read this layout, causing corrupted column data
    where values shift between columns.

    This function detects such problematic cases by checking if any numeric column's
    underlying array is not C-contiguous (indicating a strided view into shared memory).

    Args:
        df: The pandas DataFrame or Series to check

    Returns:
        True if the DataFrame needs to be copied before use with chDB, False otherwise

    Example:
        >>> data = np.random.normal(size=(5, 2))
        >>> df = pd.DataFrame(data, columns=['A', 'B'])  # Columns are strided views
        >>> _needs_memory_copy(df)  # Returns True
        True

        >>> df2 = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})  # Independent columns
        >>> _needs_memory_copy(df2)  # Returns False
        False

    See Also:
        https://github.com/chdb-io/chdb/issues/XXX (to be reported)
    """
    # Series objects don't have the multi-column memory layout issue
    if isinstance(df, pd.Series):
        return False

    if len(df.columns) < 2:
        return False

    # Get numeric columns only (the issue affects numeric arrays)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        return False

    # Check if any numeric column's values array is not C-contiguous
    # Non-contiguous arrays indicate strided views into a shared 2D block,
    # which chDB's Python() table function cannot read correctly
    for col in numeric_cols:
        col_values = df[col].values
        if hasattr(col_values, "flags") and not col_values.flags["C_CONTIGUOUS"]:
            return True

    return False


def _operand_state(obj):
    """
    The other operand of a lazy join, merge or union as it is now, so changes
    made to it before execution don't reach the result (pandas reads it at
    call time): a DataStore's frozen view, or a copy of a pandas DataFrame or
    Series (a shallow one under Copy-on-Write).
    """
    from .core import DataStore

    if isinstance(obj, DataStore):
        return obj._frozen()
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        from .pandas_col_compat import PANDAS_3_PLUS

        return obj.copy(deep=not PANDAS_3_PLUS)
    return obj


if TYPE_CHECKING:
    from .core import DataStore


class LazyOp(ABC):
    """
    Base class for lazy operations.

    Each operation knows how to:
    1. Describe itself (for explain())
    2. Execute itself on a DataFrame
    3. Transform column list (for column tracking)
    4. Optimize itself (future)
    """

    def __init__(self):
        self._logger = get_logger()

    @abstractmethod
    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """
        Execute this operation on a DataFrame.

        Args:
            df: Input DataFrame
            context: DataStore instance (for accessing other state)

        Returns:
            Modified DataFrame
        """
        pass

    @abstractmethod
    def describe(self) -> str:
        """Return a human-readable description of this operation."""
        pass

    def can_push_to_sql(self) -> bool:
        """Whether this operation can be pushed down to SQL layer."""
        return False

    def execution_engine(self) -> str:
        """
        Return which engine will execute this operation.

        Returns:
            'chDB' - will use chDB SQL engine
            'Pandas' - will use Pandas operations
            'mixed' - uses both (e.g., column assignment with SQL function)

        Note:
            This method enables explain() to accurately report execution engines.
            Subclasses should override this if they can use chDB.
        """
        return "Pandas"  # Default: most LazyOps use Pandas

    def transform_columns(self, columns: List[str]) -> List[str]:
        """
        Transform a column list based on this operation's effect.

        This allows tracking column changes through the lazy op chain without
        executing the operations. Used by _ensure_sql_source() and other
        methods that need to know the current column state.

        Args:
            columns: Current list of column names

        Returns:
            New list of column names after this operation would be applied.
            Default implementation returns columns unchanged.
        """
        return columns

    def _log_execute(self, op_name: str, details: str = None, prefix: str = "Pandas"):
        """Log operation execution at DEBUG level with indentation."""
        if details:
            self._logger.debug("    [%s] Executing %s: %s", prefix, op_name, details)
        else:
            self._logger.debug("    [%s] Executing %s", prefix, op_name)


class LazyColumnAssignment(LazyOp):
    """
    Lazy column assignment: df[col] = expr

    Example:
        nat["n_nationkey"] = nat["n_nationkey"] - 1
    """

    def __init__(
        self,
        column: str,
        expr: Union[Expression, Any],
        null_as_nan: Optional[bool] = None,
        reads_frame: bool = True,
        input_dtypes: Optional[Dict[str, np.dtype]] = None,
    ):
        """
        Args:
            column: Column to assign
            expr: Value or expression to assign
            null_as_nan: Whether every column a condition in ``expr`` reads
                is either never NULL or NULL only where pandas has NaN/NaT
                (so pandas compares it as False). ``None`` means unknown;
                ``DataStore._add_lazy_op`` fills it from the pipeline's
                source dtypes.
            reads_frame: Whether ``expr`` is evaluated on the frame being
                transformed (see ``DataStore._reads_frame``). Otherwise it is
                a value taken from another DataStore or state: it is evaluated
                on the state it was taken from and assigned aligned by index,
                as pandas assigns a Series.
            input_dtypes: NumPy dtypes of the numeric columns of the frame
                ``expr`` reads (see ``DataStore._column_numpy_dtypes``), used
                to keep pandas' result dtype for arithmetic computed in SQL.
                ``DataStore._add_lazy_op`` fills it for arithmetic.
        """
        super().__init__()
        self.column = column
        self.expr = expr
        self.null_as_nan = null_as_nan
        self.reads_frame = reads_frame
        self.input_dtypes = input_dtypes

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Add the assigned column if it doesn't exist."""
        if self.column not in columns:
            return columns + [self.column]
        return columns

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute column assignment using unified ExpressionEvaluator."""
        from .column_expr import ColumnExpr
        from .expression_evaluator import ExpressionEvaluator

        self._log_execute("ColumnAssignment", f"column='{self.column}'")
        df = df.copy()  # Don't modify input

        if self.reads_frame:
            # Use unified expression evaluator (respects function_config)
            value = ExpressionEvaluator(df, context).evaluate(self.expr)
        elif isinstance(self.expr, Expression):
            # e.g. a CASE built on another state: evaluated on that state
            value = ColumnExpr(expr=self.expr, datastore=self.expr._datastore)._execute()
        else:
            value = self.expr._execute()

        # Assign
        df[self.column] = value
        self._logger.debug("      -> DataFrame shape after assignment: %s", df.shape)
        return df

    def describe(self) -> str:
        from .column_expr import ColumnExpr
        from .lazy_result import LazySeries

        def sql_repr(expr):
            try:
                return expr.to_sql(quote_char='"')
            except NotImplementedError:
                # e.g. CASE WHEN over a PandasFallbackExpr, evaluated in pandas
                return f"<{type(expr).__name__}>"

        if isinstance(self.expr, ColumnExpr):
            # Handle different ColumnExpr modes
            if self.expr._expr is not None:
                # Expression mode - use SQL representation
                expr_str = sql_repr(self.expr._expr)
            elif self.expr._method_name is not None:
                # Method mode - show method name
                expr_str = f"<ColumnExpr: {self.expr._method_name}()>"
            elif self.expr._agg_func_name is not None:
                # Aggregation mode - show aggregation function
                expr_str = f"<ColumnExpr: {self.expr._agg_func_name}()>"
            elif self.expr._executor is not None:
                # Executor mode
                expr_str = "<ColumnExpr: executor>"
            else:
                expr_str = "<ColumnExpr>"
        elif isinstance(self.expr, Expression):
            expr_str = sql_repr(self.expr)
        elif isinstance(self.expr, LazySeries):
            # Avoid triggering execution - use descriptive string
            expr_str = f"<LazySeries: {self.expr._method_name}>"
        elif isinstance(self.expr, pd.Series):
            # Avoid printing entire Series content
            expr_str = f"<Series: {self.expr.dtype}, len={len(self.expr)}>"
        elif isinstance(self.expr, pd.DataFrame):
            # Avoid printing entire DataFrame content
            expr_str = f"<DataFrame: {self.expr.shape}>"
        else:
            # For other types, limit repr length to avoid verbose output
            raw_repr = repr(self.expr)
            if len(raw_repr) > 80:
                expr_str = raw_repr[:77] + "..."
            else:
                expr_str = raw_repr
        return f"Assign column '{self.column}' = {expr_str}"

    def execution_engine(self) -> str:
        """
        Determine which engine will execute this assignment.

        Returns 'chDB' if the expression uses SQL functions (CastFunction, etc.),
        'Pandas' for simple arithmetic/field access.
        """
        return self._determine_engine(self.expr)

    def _determine_engine(self, expr) -> str:
        """Recursively determine which engine an expression will use."""
        from .functions import Function, CastFunction
        from .function_executor import function_config
        from .column_expr import ColumnExpr
        from .expressions import DateTimePropertyExpr, DateTimeMethodExpr
        from .case_when import CaseWhenExpr

        # Handle ColumnExpr - unwrap
        if isinstance(expr, ColumnExpr):
            return self._determine_engine(expr._expr)

        if isinstance(expr, CastFunction):
            # CastFunction always uses chDB
            return "chDB"

        elif isinstance(expr, CaseWhenExpr):
            # CaseWhenExpr - delegate to its own execution_engine method
            return expr.execution_engine()

        elif isinstance(expr, DateTimePropertyExpr):
            # DateTime property - check function_config for engine selection
            if function_config.should_use_pandas(expr.property_name):
                return "Pandas"
            else:
                return "chDB"

        elif isinstance(expr, DateTimeMethodExpr):
            # DateTime method - check function_config for engine selection
            if function_config.should_use_pandas(expr.method_name):
                return "Pandas"
            else:
                return "chDB"

        elif isinstance(expr, Function):
            # Check function config
            # Use pandas_name if available (for functions where SQL name differs from user-facing name)
            func_name = (getattr(expr, "pandas_name", None) or expr.name).lower()
            if function_config.should_use_pandas(
                func_name
            ) and function_config.has_pandas_implementation(func_name):
                return "Pandas"
            else:
                return "chDB"

        elif isinstance(expr, ArithmeticExpression):
            # Check both sides
            left_engine = self._determine_engine(expr.left)
            right_engine = self._determine_engine(expr.right)
            if left_engine == "chDB" or right_engine == "chDB":
                return "chDB"  # If any part uses chDB, the whole thing does
            return "Pandas"

        elif isinstance(expr, (Field, Literal)):
            return "Pandas"

        else:
            # Scalar value, Series, etc.
            return "Pandas"

    def can_push_to_sql(
        self, existing_columns: list = None, computed_columns: set = None
    ) -> bool:
        """
        Check if this column assignment can be pushed to SQL as a SELECT expression.

        The key insight is that SQL pushdown for column assignments requires
        proper subquery wrapping when:
        1. The expression references another computed column (requires subquery)
        2. The column name already exists (use EXCEPT to override)
        3. The expression has pandas-specific kwargs (e.g., na=False for str.contains)

        This method only checks if the expression ITSELF is SQL-compatible.
        The SQLBuilder will handle subquery wrapping when needed.

        Args:
            existing_columns: Original columns from the data source (for EXCEPT detection)
            computed_columns: Columns computed in the current SQL layer (for subquery detection)

        Returns:
            True if the expression can be converted to SQL
        """
        from .column_expr import ColumnExpr
        from .functions import Function

        if not self.reads_frame:
            return False

        # Check for pandas-specific kwargs that can't be properly expressed in SQL
        # (e.g., str.contains(na=False) - SQL NULL semantics differ from pandas)
        if self._has_pandas_only_kwargs(self.expr):
            return False

        if not self._condition_matches_pandas_in_sql():
            return False

        if self._has_non_scalar_literal(self.expr):
            return False

        # Check if expr is a ColumnExpr
        if isinstance(self.expr, ColumnExpr):
            # First check if expression contains pandas-only operations
            # (e.g., ** operator which causes dtype mismatch in SQL)
            if self._is_pandas_only_function(self.expr):
                return False
            # Use canonical method to check SQL compatibility
            return self.expr.is_sql_compatible()

        # Check if expr is directly an Expression
        if isinstance(self.expr, Expression):
            # Check if it's a Function that's pandas-only
            if self._is_pandas_only_function(self.expr):
                return False
            # CaseWhenExpr may have type mismatch issues in ClickHouse multiIf
            # When THEN and ELSE return different types (Int vs Float), SQL fails
            # Be conservative and don't push CaseWhenExpr to SQL
            from .case_when import CaseWhenExpr

            if isinstance(self.expr, CaseWhenExpr):
                return False
            return True

        # Other types (scalar values, pandas Series, etc.) can't be pushed to SQL
        return False

    def _is_pandas_only_function(self, expr) -> bool:
        """
        Check if expression contains pandas-only functions that cannot be pushed to SQL.

        Uses the global function_config to determine pandas-only functions,
        ensuring consistency with the rest of the system.
        """
        from .functions import Function
        from .function_executor import function_config
        from .expressions import ArithmeticExpression
        from .column_expr import ColumnExpr
        from .pandas_col_compat import PandasFallbackExpr

        # pd.col fallback nodes always force pandas execution.
        if isinstance(expr, PandasFallbackExpr):
            return True

        # Check ColumnExpr FIRST (before checking left/right attributes)
        if isinstance(expr, ColumnExpr):
            if expr._expr is not None:
                return self._is_pandas_only_function(expr._expr)
            return False

        if isinstance(expr, Function):
            func_name = expr.name.lower()
            # Use global config to check if function is pandas-only
            # All pandas-only functions are centralized in function_executor.PANDAS_ONLY_FUNCTIONS
            if function_config.is_pandas_only(func_name):
                return True
            # Recursively check function arguments
            for arg in expr.args:
                if self._is_pandas_only_function(arg):
                    return True

        elif isinstance(expr, ArithmeticExpression):
            # Certain arithmetic operators cause dtype differences in SQL
            # ** (power), // (floor div), % (modulo) return different types in ClickHouse
            if expr.operator in {"**", "//", "%"}:
                return True
            # Recursively check operands
            if self._is_pandas_only_function(expr.left):
                return True
            if self._is_pandas_only_function(expr.right):
                return True

        elif hasattr(expr, "left") and hasattr(expr, "right"):
            # Other binary expressions (BinaryCondition)
            left = expr.left
            right = expr.right
            if not callable(left) and self._is_pandas_only_function(left):
                return True
            if not callable(right) and self._is_pandas_only_function(right):
                return True

        return False

    def _sql_tree(self):
        from .column_expr import ColumnExpr

        expr = self.expr._expr if isinstance(self.expr, ColumnExpr) else self.expr
        return expr if isinstance(expr, Expression) else None

    def _condition_matches_pandas_in_sql(self) -> bool:
        """
        Whether conditions (comparisons, AND/OR/NOT) in the value give the
        pandas result when computed in SQL.

        pandas compares NaN/NaT as False, but nullable extension dtypes (Int64,
        boolean, ...) propagate NA, and its result dtype is bool. SQL is
        rendered with per-comparison ifNull() and a Bool cast (see
        ``get_sql_expression``), which matches pandas only when every input
        column is never NULL or NULL only for NaN/NaT (``null_as_nan``).
        Performance mode pushes conditions regardless and returns SQL's native
        result (UInt8, NULL kept).
        """
        from .config import is_performance_mode
        from .conditions import (
            BinaryCondition,
            CompoundCondition,
            Condition,
            NotCondition,
            UnaryCondition,
        )

        expr = self._sql_tree()
        if expr is None or not expr.find(Condition):
            return True
        if is_performance_mode():
            return True
        if not isinstance(expr, Condition):
            return False
        supported = (BinaryCondition, CompoundCondition, NotCondition, UnaryCondition)
        if any(
            isinstance(node, Condition) and not isinstance(node, supported)
            for node in expr.nodes()
        ):
            return False
        return bool(self.null_as_nan)

    def _has_non_scalar_literal(self, expr) -> bool:
        """
        Check if expression tree contains a literal other than a number,
        bool, string or None (e.g. datetime or timedelta): arithmetic with
        those has pandas semantics (Timedelta results, units) that the SQL
        rendering doesn't reproduce.
        """
        from .column_expr import ColumnExpr

        if isinstance(expr, ColumnExpr):
            expr = expr._expr
        if not isinstance(expr, Expression):
            return False
        for node in expr.find(Literal):
            value = node.value
            if isinstance(value, (Expression, ColumnExpr)):
                continue
            if isinstance(value, np.timedelta64) or (
                value is not None
                and not isinstance(value, (bool, int, float, str, np.number, np.bool_))
            ):
                return True
        return False

    def _has_pandas_only_kwargs(self, expr) -> bool:
        """
        Recursively check if expression tree contains pandas-only kwargs.

        These kwargs (like na=False for str.contains) have semantics that
        can't be properly expressed in SQL, so we must fall back to pandas.
        """
        from .functions import Function
        from .column_expr import ColumnExpr

        # Check ColumnExpr FIRST (before checking left/right attributes)
        # because ColumnExpr has left/right as methods, not expressions
        if isinstance(expr, ColumnExpr):
            if expr._expr is not None:
                return self._has_pandas_only_kwargs(expr._expr)
            return False

        if isinstance(expr, Function):
            # Check pandas_kwargs for special parameters
            if expr.pandas_kwargs:
                # 'na' parameter especially affects NULL handling
                # SQL NULLs behave differently than pandas NA handling
                if "na" in expr.pandas_kwargs and expr.pandas_kwargs["na"] is not None:
                    return True
            # Recursively check function arguments
            for arg in expr.args:
                if self._has_pandas_only_kwargs(arg):
                    return True

        elif hasattr(expr, "left") and hasattr(expr, "right"):
            # Binary expressions (ArithmeticExpression, BinaryCondition)
            # Make sure left/right are not methods
            left = expr.left
            right = expr.right
            if not callable(left) and self._has_pandas_only_kwargs(left):
                return True
            if not callable(right) and self._has_pandas_only_kwargs(right):
                return True

        return False

    def get_sql_expression(self) -> Expression:
        """
        Get the SQL expression for this column assignment.

        Returns an Expression with the column name as alias, suitable for
        use in SELECT clause: SELECT *, (expr) AS "column"

        In pandas mode a condition is rendered with every comparison wrapped
        in NullSafeCondition, so a NULL (NaN/NaT) input compares the way
        pandas does before AND/OR/NOT combine the results, and cast to Bool:
        - NaN > 1 returns False (not NULL)
        - 'str' != NULL returns True (not NULL)
        In performance mode the condition is rendered as is.

        In pandas mode arithmetic is also converted to the dtype pandas
        gives it where ClickHouse would widen it (see ``keep_numpy_dtypes``).

        Raises:
            ValueError: If expression is not SQL-convertible
        """
        from copy import copy
        from .column_expr import ColumnExpr
        from .config import is_performance_mode
        from .conditions import Condition, NullSafeCondition

        if isinstance(self.expr, ColumnExpr) and self.expr._expr is None:
            raise ValueError(f"ColumnExpr has no SQL expression: {self.expr}")
        expr = self._sql_tree()
        if expr is None:
            raise ValueError(f"Expression is not SQL-convertible: {type(self.expr)}")

        if isinstance(expr, Condition) and not is_performance_mode():
            expr = _null_safe_comparisons(expr)
            if not isinstance(expr, NullSafeCondition):
                expr = NullSafeCondition(expr)
        else:
            # Copy the expression to avoid modifying the original
            expr = copy(expr)
            if self.input_dtypes and not is_performance_mode():
                expr = keep_numpy_dtypes(expr, self.input_dtypes)
        expr.alias = self.column
        return expr


def aligned_mask(mask, df: pd.DataFrame, alignment: str):
    """
    ``mask`` (a boolean Series evaluated on the state it was taken from) as
    an indexer of ``df``'s rows: its values when ``alignment`` is "position"
    and it has one per row, otherwise the Series itself, which pandas aligns
    by index label and rejects with IndexingError when its index doesn't
    cover ``df``'s.
    """
    if not isinstance(mask, pd.Series):
        return mask
    if alignment == "position" and len(mask) == len(df):
        # The array keeps a nullable boolean mask's dtype, so pandas applies
        # its NA rules (NA selects no row) instead of rejecting object values.
        return pd.Series(mask.array, index=df.index, name=mask.name)
    return mask


# Conversions to the dtypes pandas arithmetic can keep narrower than
# ClickHouse's result type (int8 + 1 is Int16 there, float32 + 1 Float64,
# uint64 - 1 Int64). Like NumPy they wrap integers around and turn a float out
# of float32's range into inf, and keep Nullable.
_NUMPY_DTYPE_CONVERSIONS = {
    "int8": "toInt8",
    "int16": "toInt16",
    "int32": "toInt32",
    "uint8": "toUInt8",
    "uint16": "toUInt16",
    "uint32": "toUInt32",
    "uint64": "toUInt64",
    "float32": "toFloat32",
}
_CONVERSION_NUMPY_DTYPES = {
    func.lower(): np.dtype(dtype) for dtype, func in _NUMPY_DTYPE_CONVERSIONS.items()
}
_NUMPY_ARITHMETIC = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": np.true_divide,
}


def numeric_numpy_dtype(dtype) -> Optional[np.dtype]:
    """
    The NumPy dtype pandas arithmetic on a column of ``dtype`` computes in
    (a nullable Int8 column's is int8), or None for a non-numeric dtype.
    """
    if isinstance(dtype, pd.ArrowDtype):
        return None
    dtype = getattr(dtype, "numpy_dtype", dtype)
    if isinstance(dtype, np.dtype) and dtype.kind in "iuf":
        return dtype
    return None


def numpy_result_dtype(expr, dtypes: Dict[str, np.dtype]) -> Optional[np.dtype]:
    """
    NumPy dtype pandas gives ``expr`` (a column, a conversion or +, -, *, /
    arithmetic on them and number literals) on columns of ``dtypes``, or None
    when unknown.

    The dtype comes from running the arithmetic on empty arrays, so a number
    literal promotes the way it does for the installed NumPy (NumPy 2 keeps
    int8 + 1 as int8). pandas passes a NumPy scalar on as a Python number,
    so it promotes the same way. A literal NumPy rejects for the column's
    dtype, like int8 + 300, gives None.
    """
    from .functions import Function

    if isinstance(expr, Field):
        return dtypes.get(expr.name)
    if isinstance(expr, Function):
        if len(expr.args) == 1:
            return _CONVERSION_NUMPY_DTYPES.get(expr.name.lower())
        return None
    if (
        not isinstance(expr, ArithmeticExpression)
        or expr.operator not in _NUMPY_ARITHMETIC
        or expr._involves_string_operand()
    ):
        return None

    def operand(side):
        if isinstance(side, Literal):
            value = side.value
            if isinstance(value, np.number):
                value = value.item()
            return value if isinstance(value, (int, float)) else None
        dtype = numpy_result_dtype(side, dtypes)
        return None if dtype is None else np.empty(0, dtype)

    left, right = operand(expr.left), operand(expr.right)
    if left is None or right is None:
        return None
    if not isinstance(left, np.ndarray) and not isinstance(right, np.ndarray):
        return None
    try:
        with np.errstate(all="ignore"):
            return _NUMPY_ARITHMETIC[expr.operator](left, right).dtype
    except (OverflowError, TypeError):
        return None


def keep_numpy_dtypes(expr: Expression, dtypes: Dict[str, np.dtype]) -> Expression:
    """
    ``expr`` with each arithmetic step whose pandas dtype ClickHouse would
    widen converted to that dtype, so int8 + 1 stays int8 and wraps around
    and float32 * 1e100 stays float32 (inf), as in pandas.
    """
    from .functions import Function

    if not isinstance(expr, ArithmeticExpression) or expr._involves_string_operand():
        return expr
    left = keep_numpy_dtypes(expr.left, dtypes)
    right = keep_numpy_dtypes(expr.right, dtypes)
    if left is not expr.left or right is not expr.right:
        expr = ArithmeticExpression(expr.operator, left, right, expr.alias)
    dtype = numpy_result_dtype(expr, dtypes)
    conversion = _NUMPY_DTYPE_CONVERSIONS.get(str(dtype)) if dtype is not None else None
    if conversion is None:
        return expr
    return Function(
        conversion, ArithmeticExpression(expr.operator, left, right), alias=expr.alias
    )


def _null_safe_comparisons(cond, nan_columns=None):
    """
    Copy of ``cond`` with each comparison wrapped in NullSafeCondition, or
    with ``nan_columns``, each comparison that reads only those columns (a
    NULL in any other one stands for pandas NA and stays NULL).
    """
    from .conditions import BinaryCondition, CompoundCondition, NotCondition, NullSafeCondition
    from .core import _reads_within

    if isinstance(cond, BinaryCondition):
        if nan_columns is None or _reads_within(cond.columns_read(), nan_columns):
            return NullSafeCondition(cond)
        return cond
    if isinstance(cond, CompoundCondition):
        return CompoundCondition(
            cond.operator,
            _null_safe_comparisons(cond.left, nan_columns),
            _null_safe_comparisons(cond.right, nan_columns),
            cond.alias,
        )
    if isinstance(cond, NotCondition):
        return NotCondition(_null_safe_comparisons(cond.condition, nan_columns), cond.alias)
    return cond


class LazyAssignCallable(LazyOp):
    """
    Lazy ``assign(column=func)`` evaluated with pandas semantics: ``func``
    receives the materialized DataFrame.

    Example:
        ds.assign(flag=lambda df: df["a"] | df["b"])
    """

    def __init__(self, column: str, func):
        super().__init__()
        self.column = column
        self.func = func

    def transform_columns(self, columns: List[str]) -> List[str]:
        if self.column not in columns:
            return columns + [self.column]
        return columns

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("AssignCallable", f"column='{self.column}'")
        return df.assign(**{self.column: self.func})

    def describe(self) -> str:
        func_name = getattr(self.func, "__name__", "<callable>")
        return f"Assign column '{self.column}' = {func_name}(df)"


class LazyQuery(LazyOp):
    """
    Lazy ``query(expr)`` evaluated with pandas. ``kwargs`` are passed to
    ``DataFrame.query()`` and hold the ``@variables`` of the caller's scope
    as ``local_dict`` / ``global_dict``, taken when ``query()`` was called.

    Example:
        ds.query("b > @threshold")
    """

    def __init__(self, expr: str, kwargs: Dict[str, Any]):
        super().__init__()
        self.expr = expr
        self.kwargs = kwargs

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("Query", repr(self.expr))
        rows_before = len(df)
        result = df.query(self.expr, **self.kwargs)
        self._logger.debug("      -> Filtered: %d -> %d rows", rows_before, len(result))
        return result

    def describe(self) -> str:
        return f"Query: {self.expr}"


class LazyColumnSelection(LazyOp):
    """
    Lazy column selection: df[["col1", "col2"]]

    Example:
        nat[["n_name", "n_nationkey"]]
    """

    def __init__(self, columns: List[str]):
        super().__init__()
        self.columns = columns

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Return only the selected columns (preserving order)."""
        return [c for c in self.columns if c in columns or c in self.columns]

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("ColumnSelection", f"columns={self.columns}")
        result = df[self.columns]
        self._logger.debug("      -> DataFrame shape after selection: %s", result.shape)
        return result

    def describe(self) -> str:
        return f"Select columns: {', '.join(self.columns)}"

    def can_push_to_sql(self) -> bool:
        # Could be pushed to SQL SELECT
        return True


class LazyDropColumns(LazyOp):
    """Drop specified labels from rows or columns: df.drop(...)"""

    def __init__(
        self,
        columns=None,
        *,
        labels=None,
        axis=0,
        index=None,
        level=None,
        errors="raise",
    ):
        super().__init__()
        self.columns = columns
        self.labels = labels
        self.axis = axis
        self.index = index
        self.level = level
        self.errors = errors

    @property
    def drops_rows(self) -> bool:
        return self.index is not None or (
            self.labels is not None and self.axis in (0, "index")
        )

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Remove the dropped columns."""
        drop_cols = self.columns
        if drop_cols is None and self.labels is not None and self.axis in (1, "columns"):
            drop_cols = self.labels
        if drop_cols is None:
            return columns
        if isinstance(drop_cols, (str, tuple)) or not pd.api.types.is_list_like(drop_cols):
            drop_set = {drop_cols}
        else:
            drop_set = set(drop_cols)
        return [c for c in columns if c not in drop_set]

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute(
            "DropColumns",
            f"labels={self.labels}, axis={self.axis}, index={self.index}, columns={self.columns}",
        )
        result = df.drop(
            labels=self.labels,
            axis=self.axis,
            index=self.index,
            columns=self.columns,
            level=self.level,
            errors=self.errors,
        )
        self._logger.debug("      -> DataFrame shape after drop: %s", result.shape)
        return result

    def describe(self) -> str:
        if self.columns is not None and self.index is None and self.labels is None:
            cols = (
                [self.columns]
                if isinstance(self.columns, (str, tuple)) or not pd.api.types.is_list_like(self.columns)
                else list(self.columns)
            )
            return f"Drop columns: {', '.join(map(str, cols))}"
        return f"Drop (labels={self.labels}, axis={self.axis}, index={self.index}, columns={self.columns})"


class LazyRenameColumns(LazyOp):
    """Rename columns or index labels: df.rename(...)

    Handles both regular columns and MultiIndex columns.
    For MultiIndex columns, pd.rename() doesn't work with tuple->string mappings,
    so we use direct column assignment instead.
    """

    def __init__(
        self,
        mapping: Optional[Dict[str, str]] = None,
        *,
        mapper=None,
        index=None,
        columns=None,
        axis=None,
        copy: bool = True,
        level=None,
        errors: str = "ignore",
    ):
        super().__init__()
        self.mapping = mapping
        self.mapper = mapper
        self.index = index
        self.columns = columns
        self.axis = axis
        self.copy = copy
        self.level = level
        self.errors = errors

    @property
    def renames_index(self) -> bool:
        return self.index is not None or (
            self.mapper is not None and self.axis in (None, 0, "index")
        )

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Apply the rename mapping to column names."""
        if self.mapping is not None:
            return [self.mapping.get(c, c) for c in columns]
        col_mapper = (
            self.columns
            if self.columns is not None
            else (self.mapper if self.axis in (1, "columns") else None)
        )
        if isinstance(col_mapper, dict):
            return [col_mapper.get(c, c) for c in columns]
        if callable(col_mapper):
            return [col_mapper(c) for c in columns]
        return columns

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        if self.mapping is not None:
            self._log_execute("RenameColumns", f"mapping={self.mapping}")

            # Check if we have MultiIndex columns that need renaming to flat strings
            # This happens when user does: ds.columns = ['flat_name1', 'flat_name2', ...]
            # after a groupby().agg() which creates MultiIndex columns
            has_multiindex_to_flat = any(
                isinstance(old, tuple) and isinstance(new, str)
                for old, new in self.mapping.items()
            )

            if has_multiindex_to_flat:
                # For MultiIndex -> flat string renaming, we need direct assignment
                # because pd.rename() doesn't handle tuple->string mapping
                new_columns = []
                for col in df.columns:
                    if col in self.mapping:
                        new_columns.append(self.mapping[col])
                    else:
                        new_columns.append(col)
                result = df.copy()
                result.columns = new_columns
            else:
                # Standard rename for regular columns
                result = df.rename(columns=self.mapping)
        else:
            self._log_execute(
                "RenameColumns",
                f"mapper={self.mapper}, index={self.index}, columns={self.columns}, axis={self.axis}",
            )
            result = df.rename(
                mapper=self.mapper,
                index=self.index,
                columns=self.columns,
                axis=self.axis,
                copy=self.copy,
                level=self.level,
                errors=self.errors,
            )

        self._logger.debug("      -> New columns: %s", list(result.columns))
        return result

    def describe(self) -> str:
        if self.mapping is not None:
            renames = ", ".join(f"{old}→{new}" for old, new in self.mapping.items())
            return f"Rename columns: {renames}"
        parts = []
        if self.columns is not None:
            parts.append(f"columns={self.columns}")
        elif self.mapper is not None:
            parts.append(f"mapper={self.mapper}")
        if self.index is not None:
            parts.append(f"index={self.index}")
        return f"Rename ({', '.join(parts)})"


class LazyAddPrefix(LazyOp):
    """Add prefix to all columns."""

    def __init__(self, prefix: str):
        super().__init__()
        self.prefix = prefix

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Add prefix to all column names."""
        return [f"{self.prefix}{c}" for c in columns]

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("AddPrefix", f"prefix='{self.prefix}'")
        result = df.add_prefix(self.prefix)
        self._logger.debug("      -> New columns: %s", list(result.columns))
        return result

    def describe(self) -> str:
        return f"Add prefix '{self.prefix}' to all columns"


class LazyAddSuffix(LazyOp):
    """Add suffix to all columns."""

    def __init__(self, suffix: str):
        super().__init__()
        self.suffix = suffix

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Add suffix to all column names."""
        return [f"{c}{self.suffix}" for c in columns]

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("AddSuffix", f"suffix='{self.suffix}'")
        result = df.add_suffix(self.suffix)
        self._logger.debug("      -> New columns: %s", list(result.columns))
        return result

    def describe(self) -> str:
        return f"Add suffix '{self.suffix}' to all columns"


class LazyFillNA(LazyOp):
    """Fill NA values."""

    def __init__(self, value=None, method=None, axis=None, limit=None):
        super().__init__()
        self.value = value
        self.method = method
        self.axis = axis
        self.limit = limit

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute(
            "FillNA",
            f"value={self.value}, method={self.method}, axis={self.axis}, limit={self.limit}",
        )
        # pandas 3.0 removed method parameter, use ffill()/bfill() instead
        if self.method is not None:
            if self.method == 'ffill' or self.method == 'pad':
                result = df.ffill(axis=self.axis, limit=self.limit)
            elif self.method == 'bfill' or self.method == 'backfill':
                result = df.bfill(axis=self.axis, limit=self.limit)
            else:
                raise ValueError(f"Invalid fill method: {self.method}")
        else:
            result = df.fillna(value=self.value, axis=self.axis, limit=self.limit)
        return result

    def describe(self) -> str:
        if self.method:
            return f"Fill NA with method '{self.method}'"
        return f"Fill NA with value {self.value}"


class LazyDropNA(LazyOp):
    """Drop rows with NA values."""

    def __init__(self, how="any", subset=None):
        super().__init__()
        self.how = how
        self.subset = subset

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("DropNA", f"how='{self.how}', subset={self.subset}")
        rows_before = len(df)
        result = df.dropna(how=self.how, subset=self.subset)
        self._logger.debug(
            "[Pandas]   -> Dropped %d rows (from %d to %d)",
            rows_before - len(result),
            rows_before,
            len(result),
        )
        return result

    def describe(self) -> str:
        desc = f"Drop NA (how='{self.how}')"
        if self.subset:
            desc += f" on columns: {', '.join(self.subset)}"
        return desc


class LazyDistinct(LazyOp):
    """Drop duplicate rows: df.drop_duplicates()"""

    def __init__(self, subset=None, keep="first"):
        super().__init__()
        self.subset = subset
        self.keep = keep

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("Distinct", f"subset={self.subset}, keep='{self.keep}'")
        rows_before = len(df)
        result = df.drop_duplicates(subset=self.subset, keep=self.keep)
        self._logger.debug(
            "    [Pandas] -> Dropped %d duplicate rows (from %d to %d)",
            rows_before - len(result),
            rows_before,
            len(result),
        )
        return result

    def describe(self) -> str:
        if self.subset:
            cols = self.subset if pd.api.types.is_list_like(self.subset) else [self.subset]
            return f"Distinct on columns: {', '.join(map(str, cols))}"
        return "Distinct (all columns)"

    def can_push_to_sql(self) -> bool:
        # DISTINCT can be pushed to SQL
        return True


class LazyAsType(LazyOp):
    """Cast column types."""

    def __init__(self, dtype, copy: bool = True, errors: str = "raise"):
        super().__init__()
        self.dtype = dtype
        self.copy = copy
        self.errors = errors

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        self._log_execute("AsType", f"dtype={self.dtype}, copy={self.copy}, errors={self.errors}")
        result = df.astype(dtype=self.dtype, copy=self.copy, errors=self.errors)
        self._logger.debug("      -> New dtypes: %s", dict(result.dtypes))
        return result

    def describe(self) -> str:
        return f"Cast types: {self.dtype}"


class LazyRelationalOp(LazyOp):
    """
    A relational operation that can be executed via SQL or pandas.

    This stores both the SQL description and the original condition/parameters,
    so it can be executed either as SQL (compiled into query) or on a DataFrame
    (using pandas operations).

    When operations are purely SQL-based, they are compiled into a SQL query.
    When mixed with pandas operations, later relational ops execute on DataFrames.

    Example:
        users = ds.from_file('users.csv')
        users = users.select('name', 'age')  # Records LazyRelationalOp
        users['doubled'] = users['age'] * 2  # Records LazyColumnAssignment
        users = users.filter(users['age'] > 25)  # Records another LazyRelationalOp
    """

    def __init__(
        self,
        op_type: str,
        description: str,
        condition=None,
        fields=None,
        ascending=True,
        limit_value=None,
        offset_value=None,
        kind="quicksort",
        alignment="position",
    ):
        """
        Args:
            op_type: Type of SQL operation (e.g., 'SELECT', 'WHERE', 'ORDER BY', 'LIMIT', 'OFFSET')
            description: Human-readable description
            condition: Original condition object for WHERE operations
            fields: List of fields for SELECT/ORDER BY operations
            ascending: Sort direction for ORDER BY
            limit_value: Value for LIMIT
            offset_value: Value for OFFSET
            kind: Sort algorithm for ORDER BY ('quicksort', 'stable', 'mergesort', etc.)
            alignment: For PANDAS_FILTER, how the evaluated mask is matched to
                the rows: "position" (the rows are those it was evaluated
                on) or "index" (by index label, as pandas aligns a boolean
                Series; see DataStore._mask_alignment).
        """
        super().__init__()
        self.op_type = op_type
        self.description = description
        self.condition = condition
        self.fields = fields
        self.ascending = ascending
        self.limit_value = limit_value
        self.offset_value = offset_value
        self.kind = kind
        self.alignment = alignment

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Transform columns based on the operation type."""
        if self.op_type == "SELECT" and self.fields:
            # SELECT with '*' keeps the current columns and adds the other
            # fields (a field named like an existing column replaces it in
            # place); an explicit SELECT returns only the selected columns.
            has_star = any(is_star_item(f) for f in self.fields)
            selected = list(columns) if has_star else []
            for f in self.fields:
                if is_star_item(f):
                    continue
                name = projection_name(f)
                if name is not None and name not in selected:
                    selected.append(name)
            return selected if selected else columns
        # Other operations (WHERE, ORDER BY, LIMIT, OFFSET) don't change columns
        return columns

    # Map SQL op_type to pandas terminology for logging
    _PANDAS_OP_NAMES = {
        "WHERE": "filter",
        "SELECT": "select",
        "ORDER BY": "sort_values",
        "LIMIT": "head",
        "OFFSET": "iloc",
    }

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute this filter/transform operation on a DataFrame using pandas."""
        pandas_op = self._PANDAS_OP_NAMES.get(self.op_type, self.op_type)
        self._log_execute(f"Pandas {pandas_op}", self.description)
        rows_before = len(df)

        if self.op_type == "SELECT" and self.fields:
            # Select specific columns, handling '*' to mean all existing columns
            has_star = any(is_star_item(f) for f in self.fields)
            if has_star:
                # Start with all existing columns
                selected_cols = list(df.columns)
                # Add any additional columns (expressions with aliases)
                for f in self.fields:
                    if is_star_item(f):
                        continue
                    if isinstance(f, str):
                        if f not in selected_cols and f in df.columns:
                            selected_cols.append(f)
                    elif hasattr(f, "alias") and f.alias:
                        # Expression with alias - this is a computed column
                        # It should already exist in df if SQL was executed
                        if f.alias not in selected_cols and f.alias in df.columns:
                            selected_cols.append(f.alias)
                    elif hasattr(f, "name"):
                        name = (
                            f.name.strip('"')
                            if isinstance(f.name, str)
                            else str(f.name)
                        )
                        if name not in selected_cols and name in df.columns:
                            selected_cols.append(name)
            else:
                # No star - select specific columns
                cols = [
                    (
                        f
                        if isinstance(f, str)
                        else (f.alias if hasattr(f, "alias") and f.alias else f.name)
                    )
                    for f in self.fields
                ]
                # Handle Field objects - strip quotes
                cols = [c.strip('"') if isinstance(c, str) else str(c) for c in cols]
                selected_cols = [c for c in cols if c in df.columns]

            # Log column selection
            self._logger.debug("      -> df[%s]", selected_cols)
            if selected_cols:
                result = df[selected_cols]
                self._logger.debug("      -> Selected columns: %s", selected_cols)
                return result
            return df
        elif self.op_type == "WHERE" and self.condition is not None:
            # Log the condition (executed via pandas boolean mask)
            try:
                condition_sql = self.condition.to_sql(quote_char='"')
                self._logger.debug("      -> Condition: %s", condition_sql)
            except Exception:
                pass
            # Apply filter condition on DataFrame using pandas
            result = self._apply_condition(df, self.condition, context)
            self._logger.debug(
                "      -> df[mask]: %d -> %d rows", rows_before, len(result)
            )
            return result
        elif self.op_type == "PANDAS_FILTER" and self.condition is not None:
            # Method-mode ColumnExpr condition (e.g., cumsum() > 6, rank() > 3)
            # or pd.col fallback expression (e.g., pd.col('x').astype(int) > 0)
            # Execute the condition to get boolean Series
            from .column_expr import ColumnExpr
            from .pandas_col_compat import PandasFallbackExpr
            from .expression_evaluator import ExpressionEvaluator

            if isinstance(self.condition, PandasFallbackExpr):
                evaluator = ExpressionEvaluator(df, context)
                bool_series = evaluator.evaluate(self.condition)
                if len(bool_series) == len(df):
                    result = df[bool_series.values]
                else:
                    result = df.loc[bool_series.index[bool_series]]
                self._logger.debug(
                    "      -> Pandas filter (pd.col fallback): %d -> %d rows",
                    rows_before,
                    len(result),
                )
                return result
            from .lazy_result import LazyCondition

            if isinstance(self.condition, (ColumnExpr, LazyCondition)):
                # Set datastore for proper execution context
                if self.condition._datastore is None:
                    self.condition._datastore = context
                # Evaluated on the state the mask was taken from
                bool_series = self.condition._execute()
                result = df[aligned_mask(bool_series, df, self.alignment)]
                self._logger.debug(
                    "      -> Pandas filter (method-mode): %d -> %d rows",
                    rows_before,
                    len(result),
                )
                return result
            return df
        elif self.op_type == "ORDER BY" and self.fields:
            # Sort DataFrame
            cols = [f if isinstance(f, str) else f.name for f in self.fields]
            existing_cols = [c for c in cols if c in df.columns]
            # Log sort info
            try:
                direction = "ascending" if self.ascending else "descending"
                self._logger.debug(
                    "      -> df.sort_values(by=%s, ascending=%s, kind=%s)",
                    existing_cols,
                    self.ascending,
                    self.kind,
                )
            except Exception:
                pass
            if existing_cols:
                result = df.sort_values(
                    by=existing_cols, ascending=self.ascending, kind=self.kind
                )
                self._logger.debug(
                    "      -> Sorted by: %s (%s, kind=%s)",
                    existing_cols,
                    direction,
                    self.kind,
                )
                return result
            return df
        elif self.op_type == "LIMIT" and self.limit_value is not None:
            self._logger.debug("      -> df.head(%d)", self.limit_value)
            result = df.head(self.limit_value)
            self._logger.debug("      -> Limited to %d rows", self.limit_value)
            return result
        elif self.op_type == "OFFSET" and self.offset_value is not None:
            self._logger.debug("      -> df.iloc[%d:]", self.offset_value)
            result = df.iloc[self.offset_value :]
            self._logger.debug("      -> Offset by %d rows", self.offset_value)
            return result
        return df

    def _apply_condition(
        self, df: pd.DataFrame, condition, context: "DataStore"
    ) -> pd.DataFrame:
        """Apply a condition to filter a DataFrame."""
        from .conditions import Condition, CompoundCondition, NotCondition

        if isinstance(condition, CompoundCondition):
            if condition.operator == "AND":
                # Apply both conditions
                result = self._apply_condition(df, condition.left, context)
                return self._apply_condition(result, condition.right, context)
            elif condition.operator == "OR":
                # Get masks for both and combine with OR
                left_mask = self._get_condition_mask(df, condition.left, context)
                right_mask = self._get_condition_mask(df, condition.right, context)
                return df[left_mask | right_mask]
        elif isinstance(condition, NotCondition):
            mask = self._get_condition_mask(df, condition.condition, context)
            return df[~mask]
        elif isinstance(condition, Condition):
            mask = self._get_condition_mask(df, condition, context)
            return df[mask]
        return df

    def _get_condition_mask(self, df: pd.DataFrame, condition, context: "DataStore"):
        """Get a boolean mask for a condition."""
        from .conditions import (
            Condition,
            BinaryCondition,
            CompoundCondition,
            NotCondition,
        )
        from .conditions import InCondition, BetweenCondition, UnaryCondition

        if not isinstance(condition, Condition):
            return pd.Series([True] * len(df), index=df.index)

        if isinstance(condition, CompoundCondition):
            left_mask = self._get_condition_mask(df, condition.left, context)
            right_mask = self._get_condition_mask(df, condition.right, context)
            if condition.operator == "AND":
                return left_mask & right_mask
            elif condition.operator == "OR":
                return left_mask | right_mask
            return left_mask

        if isinstance(condition, NotCondition):
            return ~self._get_condition_mask(df, condition.condition, context)

        if isinstance(condition, BinaryCondition):
            left = self._evaluate_operand(df, condition.left, context)
            right = self._evaluate_operand(df, condition.right, context)

            op = condition.operator
            if op == "=":
                return left == right
            elif op in ("!=", "<>"):
                return left != right
            elif op == ">":
                return left > right
            elif op == ">=":
                return left >= right
            elif op == "<":
                return left < right
            elif op == "<=":
                return left <= right
            elif op == "LIKE":
                # Convert SQL LIKE to regex
                pattern = str(right).replace("%", ".*").replace("_", ".")
                return left.astype(str).str.match(f"^{pattern}$", case=True)
            elif op == "IN":
                return left.isin(right if isinstance(right, (list, tuple)) else [right])
            elif op == "IS":
                # Handle IS NULL
                if right is None or str(right).upper() == "NULL":
                    return left.isna()
                return left == right
            return pd.Series([True] * len(df), index=df.index)

        if isinstance(condition, InCondition):
            left = self._evaluate_operand(df, condition.expression, context)
            values = condition.values
            if condition.negate:
                return ~left.isin(values)
            return left.isin(values)

        if isinstance(condition, BetweenCondition):
            field = self._evaluate_operand(df, condition.expression, context)
            low = self._evaluate_operand(df, condition.lower, context)
            high = self._evaluate_operand(df, condition.upper, context)
            # BetweenCondition doesn't have negate attribute, always inclusive
            return (field >= low) & (field <= high)

        if isinstance(condition, UnaryCondition):
            field = self._evaluate_operand(df, condition.expression, context)
            if condition.operator == "IS NULL":
                return field.isna()
            elif condition.operator == "IS NOT NULL":
                return field.notna()

        return pd.Series([True] * len(df), index=df.index)

    def _evaluate_operand(self, df: pd.DataFrame, operand, context: "DataStore"):
        """
        Evaluate an operand using unified ExpressionEvaluator.

        This delegates to ExpressionEvaluator which respects function_config.
        """
        from .expression_evaluator import ExpressionEvaluator

        evaluator = ExpressionEvaluator(df, context)
        return evaluator.evaluate(operand)

    def describe(self) -> str:
        return f"{self.op_type}: {self.description}"

    def describe_pandas(self) -> str:
        """Describe using pandas terminology instead of SQL."""
        pandas_op = self._PANDAS_OP_NAMES.get(self.op_type, self.op_type)
        return f"{pandas_op}: {self.description}"

    def can_push_to_sql(self) -> bool:
        return True


def _aggregate_dtype(dtype, func: str, values: pd.Series):
    """
    The dtype pandas gives ``func``'s result over a column of ``dtype``,
    for the ``values`` a SQL aggregate returned; None keeps them as they are.
    """
    nullable = isinstance(dtype, pd.api.extensions.ExtensionDtype)
    base = getattr(dtype, "numpy_dtype", None) if nullable else dtype
    if base is None or base.kind not in "biuf":
        return None
    kind = getattr(values.dtype, "numpy_dtype", values.dtype).kind
    if base.kind == "f" or (base.kind == "b" and func not in ("sum", "prod")):
        return dtype if kind == base.kind else None
    if kind not in "iu":
        return None
    present = values.dropna()
    if not nullable and len(present) < len(values):
        # A numpy integer column can't hold NA (min_count): pandas uses float64
        return np.dtype("float64")
    if base.kind == "b":
        return pd.Int64Dtype() if nullable else np.dtype("int64")
    info = np.iinfo(base)
    if present.empty or (present.min() >= info.min and present.max() <= info.max):
        return dtype
    if base.kind == "i":
        return pd.Int64Dtype() if nullable else np.dtype("int64")
    return pd.UInt64Dtype() if nullable else np.dtype("uint64")


# The pandas reduction of each SQL aggregate that an expression aggregate
# (``agg(total=col('v').sum() * 2)``) may call, for running it in pandas
_PANDAS_REDUCTIONS = {
    "sum": ("sum", {}),
    "avg": ("mean", {}),
    "min": ("min", {}),
    "max": ("max", {}),
    "count": ("count", {}),
    "uniqexact": ("nunique", {}),
    "uniq": ("nunique", {}),
    "median": ("median", {}),
    "stddevsamp": ("std", {}),
    "stddevpop": ("std", {"ddof": 0}),
    "varsamp": ("var", {}),
    "varpop": ("var", {"ddof": 0}),
}


def _pandas_reduction(node) -> Optional[Tuple[str, dict]]:
    """
    ``(pandas method, kwargs)`` of the aggregate call ``node``, or None when
    it has no pandas equivalent. argMin/argMax over the row position are
    first()/last() in row order (see ``functions.aggregate``).
    """
    from .functions import Function

    name = node.name.lower()
    if name in ("argmin", "argmax"):
        position = node.args[1] if len(node.args) == 2 else None
        if type(position).__name__ == "RowPosition" or (
            isinstance(position, Function) and position.name == "rowNumberInAllBlocks"
        ):
            return ("first", {}) if name == "argmin" else ("last", {})
        return None
    if len(node.args) > 1:
        return None
    return _PANDAS_REDUCTIONS.get(name)


def _has_pandas_form(expr) -> bool:
    """
    Whether an expression aggregate can run in pandas: each aggregate call
    in it has a pandas reduction and reads a row-wise argument.
    """
    from .functions import AggregateFunction

    for node in expr.subtree():
        if getattr(node, "is_window", False):
            return False
        if isinstance(node, AggregateFunction):
            if _pandas_reduction(node) is None:
                return False
            if any(
                isinstance(inner, AggregateFunction)
                for arg in node.args
                if isinstance(arg, Expression)
                for inner in arg.subtree()
            ):
                return False
    return True


class LazyGroupByAgg(LazyOp):
    """
    Lazy groupby aggregation operation.

    This allows groupby operations to remain lazy until execution is triggered.
    Returns a DataFrame with group keys as index (or columns if as_index=False).

    Example:
        ds.groupby('category').mean()  # Returns DataStore with LazyGroupByAgg
        ds.groupby('category').agg({'value': 'sum'})
        ds.groupby('category').agg(total=('value', 'sum'))  # Named aggregation
        ds.groupby('category').agg(total=col('value').sum())  # SQL expression
    """

    def __init__(
        self,
        groupby_cols: List[str],
        agg_func: str = None,
        agg_dict: dict = None,
        named_agg: dict = None,
        sort: bool = True,
        as_index: bool = True,
        dropna: bool = True,
        single_column_agg: bool = False,
        selected_columns: List[str] = None,
        expr_agg: dict = None,
        observed: Optional[bool] = None,
        pandas_agg: tuple = None,
        **kwargs,
    ):
        """
        Args:
            groupby_cols: Column names to group by
            agg_func: Aggregation function name ('mean', 'sum', etc.) for all columns
            agg_dict: Dict mapping columns to aggregation functions (for pandas-style agg)
            named_agg: Dict of named aggregations {alias: (col, func)} (pandas named agg syntax)
            sort: Sort group keys (default: True, matching pandas behavior).
                  When True, the result is sorted by group keys in ascending order.
            as_index: If True (default), group keys become the index.
                      If False, group keys are returned as columns.
            dropna: If True (default), exclude NA/null values in keys.
                    If False, NA values are also grouped. Matches pandas default.
            single_column_agg: If True, this agg was called on a single column via
                               ColumnExpr.agg(['funcs']), which in pandas returns flat column names
            selected_columns: List of column names to aggregate (None = all columns).
            expr_agg: Dict of SQL aggregate expressions {alias: expr}
                (``agg(total=col('v').sum())``); they only run in SQL.
            observed: For categorical keys, only show observed categories.
                      None (default) uses the pandas default.
            pandas_agg: ``(column, method, kwargs)``: the pandas reduction
                of a column, or of a row-wise expression's values, an
                ``expr_agg`` with one output stands for, run when the step
                executes in pandas (categorical keys). Without
                it, the pandas form is derived from the expressions (see
                ``_pandas_expr_agg``).
            **kwargs: Additional arguments passed to aggregation function
        """
        super().__init__()
        self.groupby_cols = groupby_cols
        self.agg_func = agg_func
        self.agg_dict = agg_dict
        self.named_agg = named_agg
        self.expr_agg = expr_agg
        self.sort = sort
        self.as_index = as_index
        self.dropna = dropna
        self.single_column_agg = single_column_agg
        self.selected_columns = selected_columns
        self.observed = observed
        self.pandas_agg = pandas_agg
        self.kwargs = kwargs

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute groupby aggregation on DataFrame."""
        self._log_execute(
            "GroupByAgg",
            f"groupby={self.groupby_cols}, func={self.agg_func or self.agg_dict or self.named_agg}, sort={self.sort}, as_index={self.as_index}, dropna={self.dropna}, selected_columns={self.selected_columns}",
        )

        # Pass sort, as_index, dropna and observed parameters to pandas groupby
        observed_kwargs = {} if self.observed is None else {"observed": self.observed}
        pandas_agg = self.pandas_agg
        if self.expr_agg and pandas_agg is not None and isinstance(pandas_agg[0], Expression):
            # A computed column: its values on the rows, grouped by the keys
            # as a temporary column
            from .expression_evaluator import ExpressionEvaluator
            from .utils import unique_name

            expr, method, method_kwargs = pandas_agg
            values = ExpressionEvaluator(df, context).evaluate(expr)
            value_column = unique_name("__value__", set(df.columns) | set(self.expr_agg))
            df = df[list(self.groupby_cols)].copy()
            # .array keeps an extension dtype (Int64 stays Int64)
            df[value_column] = values.array if isinstance(values, pd.Series) else values
            pandas_agg = (value_column, method, method_kwargs)
        grouped = df.groupby(
            self.groupby_cols,
            sort=self.sort,
            as_index=self.as_index,
            dropna=self.dropna,
            **observed_kwargs,
        )
        # Only the selected columns are aggregated, a selected group key too
        if self.selected_columns:
            grouped = grouped[list(self.selected_columns)]

        if self.expr_agg and pandas_agg is not None:
            # A column reduction the builder named the pandas form of
            (alias,) = self.expr_agg
            column, method, method_kwargs = pandas_agg
            result = getattr(grouped[column], method)(**method_kwargs)
            if isinstance(result, pd.Series):
                result = result.to_frame(alias)
            else:
                result = result.rename(columns={column: alias})
        elif self.expr_agg:
            result = self._pandas_expr_agg(df, context, observed_kwargs)
        elif self.named_agg is not None:
            # Pandas named aggregation: agg(alias=('col', 'func'))
            # Pass the named_agg dict as **kwargs to grouped.agg()
            result = grouped.agg(**self.named_agg)
            # as_index=True: groupby keys remain in index (pandas default behavior)
            # as_index=False: groupby keys become columns (handled by groupby() call above)
        elif self.agg_dict is not None:
            # Pandas-style: agg({'col': 'func'})
            result = grouped.agg(self.agg_dict, **self.kwargs)
        elif self.agg_func == "size":
            # size() returns Series, convert to DataFrame
            result = grouped.size().to_frame("size")
            if not self.as_index:
                result = result.reset_index()
        else:
            # Single function for all columns; nunique's own dropna is kept
            # apart from the group keys' dropna
            agg_method = getattr(grouped, self.agg_func)
            result = agg_method(
                **{
                    ("dropna" if key == "nunique_dropna" else key): value
                    for key, value in self.kwargs.items()
                }
            )

        self._logger.debug("      -> GroupBy result shape: %s", result.shape)
        return result

    def runs_in_pandas(self) -> bool:
        """
        Whether ``execute()`` can compute this aggregation with pandas, as
        a categorical group key needs: a SQL expression aggregate needs a
        pandas form (``pandas_agg``, or one derived from the expression).
        """
        if not self.expr_agg:
            return True
        if self.pandas_agg is not None:
            from .functions import AggregateFunction

            column = self.pandas_agg[0]
            # An expression's values are computed on the rows
            return not isinstance(column, Expression) or not any(
                getattr(node, "is_window", False) or isinstance(node, AggregateFunction)
                for node in column.subtree()
            )
        return all(_has_pandas_form(expr) for expr in self.expr_agg.values())

    def _pandas_expr_agg(self, df: pd.DataFrame, context, observed_kwargs: dict) -> pd.DataFrame:
        """
        The SQL expression aggregates computed with pandas: each aggregate
        call is its pandas reduction of the row-wise argument over the
        groups, and the rest of the expression is evaluated on those
        per-group values. pandas orders the groups, and gives categories
        without rows the reduction's value for no rows (0 for sum, NaN for
        mean) when ``observed`` is False.
        """
        from copy import copy

        from .expression_evaluator import ExpressionEvaluator
        from .functions import AggregateFunction

        from .utils import unique_name

        key_names = list(self.groupby_cols)
        evaluator = ExpressionEvaluator(df, context)
        keys = df[key_names]
        # Temporary columns are unlike every key, source column and output
        taken = set(key_names) | set(df.columns) | set(self.expr_agg)
        value_column = unique_name("__value__", taken)

        def grouped(frame):
            return frame.groupby(key_names, sort=self.sort, dropna=self.dropna, **observed_kwargs)

        reduced = {}

        def reduce(node):
            func, func_kwargs = _pandas_reduction(node)
            arg = node.args[0] if node.args else None
            if arg is None or (isinstance(arg, Literal) and arg.value == "*"):
                func, values = "size", np.zeros(len(df))
            else:
                values = evaluator.evaluate(arg)
                # .array keeps an extension dtype (Int64 sums stay Int64)
                values = values.array if isinstance(values, pd.Series) else values
            frame = keys.copy()
            frame[value_column] = values
            return getattr(grouped(frame)[value_column], func)(**func_kwargs)

        def substitute(value):
            """``value`` with every aggregate call in it, also in nested
            lists, tuples and dicts (CASE WHEN branches), replaced by a
            reference to its per-group values."""
            if isinstance(value, AggregateFunction):
                name = unique_name(f"__agg_{len(reduced)}__", taken)
                reduced[name] = reduce(value)
                return Field(name)
            if isinstance(value, (list, tuple)):
                items = [substitute(item) for item in value]
                if all(a is b for a, b in zip(items, value)):
                    return value
                return type(value)(items)
            if isinstance(value, dict):
                items = {key: substitute(item) for key, item in value.items()}
                if all(items[key] is value[key] for key in value):
                    return value
                return items
            if not isinstance(value, Expression):
                return value
            changed = {}
            for attr, item in vars(value).items():
                new = substitute(item)
                if new is not item:
                    changed[attr] = new
            if not changed:
                return value
            value = copy(value)
            for attr, item in changed.items():
                setattr(value, attr, item)
            return value

        outputs = {alias: substitute(expr) for alias, expr in self.expr_agg.items()}
        # One row per group, also for groups the aggregates leave out
        index = grouped(keys.assign(**{value_column: 0}))[value_column].size().index
        aggregated = pd.DataFrame(reduced, index=index)
        # Outside an aggregate an expression reads the group keys
        frame = aggregated.copy()
        for name in key_names:
            frame[name] = index.get_level_values(name)
        output_evaluator = ExpressionEvaluator(frame, context)
        result = pd.DataFrame(index=index)
        for alias, expr in outputs.items():
            value = output_evaluator.evaluate(expr)
            result[alias] = value if isinstance(value, pd.Series) else pd.Series(value, index=index)
        if not self.as_index:
            # The keys become columns; a key an output is named like is
            # dropped, as pandas does
            kept = [name for name in key_names if name not in result.columns]
            if kept:
                result = result.reset_index(level=kept)
            if len(kept) < len(key_names):
                result = result.reset_index(drop=True)
        return result

    def describe(self) -> str:
        if self.expr_agg:
            func_str = ", ".join(
                f"{alias}={expr.to_sql()}" for alias, expr in self.expr_agg.items()
            )
        elif self.named_agg:
            func_str = str(self.named_agg)
        elif self.agg_dict:
            func_str = str(self.agg_dict)
        else:
            func_str = self.agg_func
        return f"GroupBy({self.groupby_cols}).{func_str}()"

    def transform_columns(self, columns: List[str]) -> List[str]:
        """
        The group keys followed by the aggregate outputs. The keys stay
        columns of the SQL result until execution moves them to the index;
        when the outputs aren't named (column-less ``count()``) the columns
        are unknown and passed through.
        """
        outputs = [name for name, _, _ in self.aggregate_outputs(columns)]
        if not outputs:
            return columns
        keys = [
            column
            for key, column in zip(self.groupby_cols, self.key_columns())
            if self.as_index or column == key
        ]
        return keys + outputs

    def key_columns(self) -> List[str]:
        """
        The SQL result column of each group key: the key's name, or a hidden
        name when an aggregate output takes it (``agg(g=col('v').sum())``
        grouped by ``g``). pandas then keeps the key in the index, or drops
        it with ``as_index=False``. A hidden name is unlike every key and
        output name.
        """
        from .utils import unique_name

        outputs = {name for name, _, _ in self.aggregate_outputs()}
        taken = set(self.groupby_cols) | outputs
        return [
            unique_name(f"__key_{key}__", taken) if key in outputs else key
            for key in self.groupby_cols
        ]

    def hidden_key_columns(self) -> List[str]:
        """Key columns under a hidden name; only execution reads them, to
        build the group index."""
        return [c for k, c in zip(self.groupby_cols, self.key_columns()) if c != k]

    def run_on(self, datastore: "DataStore") -> pd.DataFrame:
        """The aggregation of ``datastore``'s rows, indexed by the group keys
        unless ``as_index=False`` (also in performance mode)."""
        from copy import copy

        aggregated = copy(datastore)
        aggregated._groupby_fields = []
        aggregated._add_lazy_op(self)
        return self.set_group_index(aggregated._execute())

    def restore_input_dtypes(
        self,
        result: pd.DataFrame,
        source: pd.DataFrame,
        recomputed: Tuple[Optional[set], Optional[set]] = (set(), set()),
    ) -> pd.DataFrame:
        """
        Give outputs of type-preserving aggregates (sum, prod, min, max,
        first, last) the dtype pandas gives them. SQL computes sums and
        products of integers in 64 bits and returns a Nullable column without
        NULLs as the plain numpy dtype; pandas keeps the input dtype (float,
        nullable extension, or integer when the values fit, else 64 bits of
        the same signedness) and sums or multiplies booleans to int64.

        ``recomputed`` is ``(before, after)``: the columns the SQL steps of
        ``source -> result`` compute before the aggregation (its inputs are
        then not ``source``'s columns) and after it (the output is no longer
        the aggregate); None for every column. Only an output that is still
        the aggregate of a source column is restored.
        """
        before, after = recomputed
        if before is None or after is None:
            return result
        for name, func, col in self.aggregate_outputs(list(source.columns)):
            if (
                func not in ("sum", "prod", "min", "max", "first", "last")
                or (source.columns == col).sum() != 1
                or (result.columns == name).sum() != 1
                or col in before
                or name in after
            ):
                continue
            target = _aggregate_dtype(source[col].dtype, func, result[name])
            if target is not None and result[name].dtype != target:
                result[name] = result[name].astype(target)
        return result

    def set_group_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Move the group key columns of a SQL result to the index."""
        columns = self.key_columns()
        if not self.as_index or not all(c in df.columns for c in columns):
            return df
        df = df.set_index(columns)
        df.index.names = list(self.groupby_cols)
        return df

    def aggregate_outputs(
        self, all_columns: Optional[List[str]] = None
    ) -> List[Tuple[str, str, str]]:
        """
        ``(output_name, func, source_column)`` for every named aggregate output.

        ``size()`` is named ``size``, as pandas names it; the column-less
        ``count()`` fallback emits an unnamed ``count(*)`` and is not listed.
        ``all_columns`` is only needed when
        one function is applied to every non-key column; selected columns
        are all aggregated, a selected group key too, as in pandas
        (``groupby('g')['g'].sum()``). SQL expression aggregates have
        neither a function name nor a source column.
        """
        if self.expr_agg:
            return [(alias, None, None) for alias in self.expr_agg]
        if self.named_agg:
            return [(alias, func, col) for alias, (col, func) in self.named_agg.items()]
        if isinstance(self.agg_dict, dict):
            # pandas: agg({col: func}) -> col; agg({col: [funcs]}) ->
            # MultiIndex (col, func), flattened to col_func in SQL;
            # ColumnExpr.agg([funcs]) -> func.
            has_any_multi_func = any(
                isinstance(f, (list, tuple)) for f in self.agg_dict.values()
            )
            outputs = []
            for col, funcs in self.agg_dict.items():
                for func in [funcs] if isinstance(funcs, str) else funcs:
                    if self.single_column_agg:
                        name = func
                    elif has_any_multi_func:
                        name = f"{col}_{func}"
                    else:
                        name = col
                    outputs.append((name, func, col))
            return outputs
        if self.agg_func == "size":
            return [("size", "size", None)]
        if self.agg_func and self.selected_columns:
            return [(col, self.agg_func, col) for col in self.selected_columns]
        if self.agg_func and all_columns:
            return [
                (col, self.agg_func, col)
                for col in all_columns
                if col not in self.groupby_cols
            ]
        return []

    def can_push_to_sql(self) -> bool:
        """
        Check if this GroupByAgg can be pushed to SQL.

        Most aggregation modes can be pushed to SQL, except agg_dict as a
        list (e.g., ['sum', 'mean', 'count']), which needs pandas. An output
        named like a group key is emitted under that name while the key
        moves to a hidden column (see ``key_columns``).
        """
        # List format agg (e.g., agg(['sum', 'mean'])) needs pandas
        return not (self.agg_dict is not None and isinstance(self.agg_dict, list))

    def execution_engine(self) -> str:
        """Return which engine this operation should use.

        Returns 'chDB' when the aggregation can be pushed down to SQL,
        otherwise 'Pandas'. Returning the canonical literal lets
        DataStore.explain() label this op consistently with the segment
        it lives in.
        """
        return "chDB" if self.can_push_to_sql() else "Pandas"


class LazyDataFrameSource(LazyOp):
    """
    A lazy operation that provides a DataFrame as the data source.

    This is used when we need to wrap an existing DataFrame into the lazy pipeline,
    for example after executing SQL on a executed DataFrame.

    Note:
        If the DataFrame has a memory layout incompatible with chDB's Python() table
        function (e.g., created from a 2D numpy array with shared memory), it will
        be automatically copied to ensure correct behavior.
    """

    def __init__(self, df: pd.DataFrame):
        super().__init__()
        # Check for problematic memory layout that causes chDB Python() corruption
        if _needs_memory_copy(df):
            self._logger = get_logger()
            self._logger.debug(
                "DataFrame has shared memory layout incompatible with chDB; copying"
            )
            self._df = df.copy()
        else:
            self._df = df

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Return the stored DataFrame, ignoring the input."""
        self._log_execute("DataFrameSource", f"shape={self._df.shape}")
        return self._df

    def describe(self) -> str:
        return f"DataFrame source (shape: {self._df.shape})"


class LazySQLQuery(LazyOp):
    """
    Execute a SQL query on the current DataFrame using chDB's Python() table function.

    This enables true SQL-Pandas-SQL interleaving within the lazy pipeline.

    Supports three modes:
    1. Raw SQL (is_raw_query=True):
       - DataStore.run_sql("SELECT * FROM file('data.csv', 'CSVWithNames')")
       - Executes directly against chDB without a DataFrame

    2. Short form (auto-adds SELECT * FROM __df__):
       - ds.sql("doubled > 100")  -> SELECT * FROM __df__ WHERE doubled > 100
       - ds.sql("doubled > 100 ORDER BY id")  -> SELECT * FROM __df__ WHERE doubled > 100 ORDER BY id
       - ds.sql("ORDER BY id LIMIT 5")  -> SELECT * FROM __df__ ORDER BY id LIMIT 5

    3. Full SQL form (when query contains SELECT/FROM/GROUP BY):
       - ds.sql("SELECT id, SUM(value) FROM __df__ GROUP BY id")

    Example:
        ds = DataStore.from_file('users.csv')
        ds = ds.filter(ds.age > 20)
        ds['doubled'] = ds['age'] * 2
        ds = ds.sql("doubled > 50 ORDER BY age DESC LIMIT 10")  # Short form!
        ds = ds.add_prefix('result_')
    """

    def __init__(
        self,
        query: str,
        df_alias: str = "__df__",
        is_raw_query: bool = False,
    ):
        """
        Args:
            query: SQL query or condition. Can be:
                   - Full SQL: "SELECT * FROM __df__ WHERE x > 10"
                   - Short form: "x > 10" (auto-adds SELECT * FROM __df__ WHERE)
                   - Clauses only: "ORDER BY id LIMIT 5" (auto-adds SELECT * FROM __df__)
                   - Raw SQL: "SELECT * FROM file('data.csv', 'CSVWithNames')" (when is_raw_query=True)
            df_alias: Alias for the DataFrame in the query (default: '__df__')
            is_raw_query: If True, execute the query directly without a DataFrame
        """
        super().__init__()
        self.original_query = query.strip()
        self.df_alias = df_alias
        self.is_raw_query = is_raw_query

        # Process the query to determine if it needs boilerplate (only for non-raw queries)
        if is_raw_query:
            self.query = self.original_query
        else:
            self.query = self._process_query(self.original_query)

    def _process_query(self, query: str) -> str:
        """
        Process the query to add SELECT * FROM __df__ if needed.

        Rules:
        1. If query contains SELECT or FROM, use as-is (full SQL)
        2. If query starts with WHERE, ORDER BY, LIMIT, OFFSET, add SELECT * FROM __df__
        3. Otherwise, treat as WHERE condition and add SELECT * FROM __df__ WHERE
        """
        query_upper = query.upper().strip()

        # Check if it's already a full SQL statement
        if query_upper.startswith("SELECT") or "FROM" in query_upper:
            return query

        # Check if it starts with a clause (WHERE, ORDER BY, LIMIT, OFFSET, GROUP BY, HAVING)
        clause_starters = ("WHERE", "ORDER BY", "LIMIT", "OFFSET", "GROUP BY", "HAVING")
        for clause in clause_starters:
            if query_upper.startswith(clause):
                return f"SELECT * FROM __df__ {query}"

        # Otherwise, treat as a WHERE condition
        return f"SELECT * FROM __df__ WHERE {query}"

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute the SQL query using chDB via centralized Executor."""
        from .executor import get_executor

        if self.is_raw_query:
            # Raw query: execute directly without a DataFrame
            self._log_execute("Raw SQL Query", "", prefix="chDB")
            self._logger.debug("    [chDB] Raw query: %s", self.query)

            executor = get_executor()
            # Execute raw SQL directly
            result = executor.execute(self.query)
            # Convert QueryResult to DataFrame
            if hasattr(result, "to_df"):
                return result.to_df()
            if isinstance(result, pd.DataFrame):
                return result
            return pd.DataFrame(result) if result is not None else pd.DataFrame()
        else:
            # Query on existing DataFrame
            self._log_execute("SQL Query", f"rows={len(df)}", prefix="chDB")

            self._logger.debug("    [chDB] Original input: %s", self.original_query)
            self._logger.debug("    [chDB] Expanded query: %s", self.query)

            # Use centralized executor
            executor = get_executor()
            result = executor.query_dataframe(self.query, df, "__df__")
            return result

    def describe(self) -> str:
        # Show original query for brevity, but indicate if it was expanded
        if self.original_query != self.query:
            display = (
                self.original_query
                if len(self.original_query) <= 50
                else self.original_query[:47] + "..."
            )
            return f"SQL: {display} (expanded)"
        else:
            display = self.query if len(self.query) <= 60 else self.query[:57] + "..."
            return f"SQL Query: {display}"

    def can_push_to_sql(self) -> bool:
        # This is already a SQL operation, but executes via Python() table function
        return False

    def execution_engine(self) -> str:
        """LazySQLQuery always uses chDB."""
        return "chDB"


class LazyFilter(LazyOp):
    """
    Lazy groupby filter operation.

    Filters groups based on a callable that takes a group DataFrame and returns bool.
    This operation requires groupby_cols and cannot be pushed to SQL.

    Note: This is different from pandas DataFrame.filter() which is for column selection.
    For row filtering, use boolean indexing via DataStore.filter(condition).

    Example:
        ds.groupby('category').filter(lambda x: x['value'].mean() > 35)
    """

    def __init__(self, func, groupby_cols: List[str]):
        """
        Args:
            func: Callable that takes a group DataFrame and returns True/False
            groupby_cols: Column names to group by (required)
        """
        super().__init__()
        self.func = func
        self.groupby_cols = groupby_cols

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute groupby filter on DataFrame."""
        self._log_execute("Filter", f"groupby={self.groupby_cols}")
        rows_before = len(df)
        # Note: groupby_dropna should be passed from LazyGroupBy but is not available here
        # For filter operations on groups, we use the default dropna=True behavior
        result = df.groupby(self.groupby_cols, dropna=True).filter(self.func)
        self._logger.debug("      -> Filtered: %d -> %d rows", rows_before, len(result))
        return result

    def describe(self) -> str:
        func_name = getattr(self.func, "__name__", "<lambda>")
        return f"GroupBy({self.groupby_cols}).filter({func_name})"

    def can_push_to_sql(self) -> bool:
        # Python callable cannot be pushed to SQL
        return False

    def execution_engine(self) -> str:
        return "Pandas"


class LazyTransform(LazyOp):
    """
    Lazy transform operation with optional groupby support.

    When groupby_cols is provided, applies transform within each group.
    When groupby_cols is None, applies transform to entire DataFrame.

    Example:
        # With groupby
        ds.groupby('category').transform(lambda x: x / x.sum())

        # Without groupby
        ds.transform(lambda x: x * 2)  # Future use
    """

    def __init__(
        self,
        func,
        *args,
        groupby_cols: List[str] = None,
        columns: List[str] = None,
        **kwargs,
    ):
        """
        Args:
            func: Function to apply (callable or string like 'mean', 'sum')
            groupby_cols: Optional column names to group by
            columns: Specific columns to transform (None = all applicable)
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func
        """
        super().__init__()
        self.func = func
        self.groupby_cols = groupby_cols
        self.columns = columns
        self.args = args
        self.kwargs = kwargs

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute transform on DataFrame."""
        func_desc = (
            self.func
            if isinstance(self.func, str)
            else getattr(self.func, "__name__", "<callable>")
        )

        if self.groupby_cols:
            self._log_execute(
                "Transform", f"groupby={self.groupby_cols}, func={func_desc}"
            )
            # Note: groupby_dropna should be passed from LazyGroupBy but is not available here
            # For transform operations, we use the default dropna=True behavior
            grouped = df.groupby(self.groupby_cols, dropna=True)

            if self.columns:
                result = df.copy()
                for col in self.columns:
                    if col in df.columns:
                        result[col] = grouped[col].transform(
                            self.func, *self.args, **self.kwargs
                        )
            else:
                result = grouped.transform(self.func, *self.args, **self.kwargs)
        else:
            self._log_execute("Transform", f"func={func_desc}")
            if self.columns:
                result = df.copy()
                for col in self.columns:
                    if col in df.columns:
                        result[col] = df[col].transform(
                            self.func, *self.args, **self.kwargs
                        )
            else:
                result = df.transform(self.func, *self.args, **self.kwargs)

        self._logger.debug("      -> Transform result shape: %s", result.shape)
        return result

    def describe(self) -> str:
        func_name = (
            self.func
            if isinstance(self.func, str)
            else getattr(self.func, "__name__", "<callable>")
        )
        cols_desc = f"[{', '.join(self.columns)}]" if self.columns else "all"
        if self.groupby_cols:
            return f"GroupBy({self.groupby_cols}).transform({func_name}, columns={cols_desc})"
        return f"transform({func_name}, columns={cols_desc})"

    def can_push_to_sql(self) -> bool:
        return False

    def execution_engine(self) -> str:
        return "Pandas"


# Aggregation functions that can be pushed to SQL
SQL_PUSHABLE_AGGS = {
    "sum",
    "mean",
    "max",
    "min",
    "count",
    "std",
    "var",
    "first",
    "last",
}


class _AggregationProbe:
    """
    A probe object that records method calls to detect simple aggregation patterns.

    When a function like `lambda x: x.sum()` is called with this probe,
    the probe records that `sum` was called and returns a sentinel value.
    This allows us to detect the aggregation pattern without relying on bytecode
    which varies between Python versions.
    """

    def __init__(self):
        self._called_method = None
        self._call_count = 0
        self._has_args = False

    def _record_call(self, name, *args, **kwargs):
        """Record a method call."""
        self._call_count += 1
        self._called_method = name
        # If any args/kwargs are passed (beyond defaults), mark it
        if args or kwargs:
            self._has_args = True
        return _AggregationProbe()  # Return probe to allow chaining detection

    def __getattr__(self, name):
        """Intercept attribute access and return a callable that records the call."""
        if name.startswith("_"):
            raise AttributeError(name)

        def method_proxy(*args, **kwargs):
            return self._record_call(name, *args, **kwargs)

        return method_proxy

    # Prevent common magic method calls from being intercepted
    def __repr__(self):
        return f"_AggregationProbe(called={self._called_method})"

    def __str__(self):
        return repr(self)


def detect_simple_aggregation(func):
    """
    Detect if a function is a simple aggregation pattern like:
    - lambda x: x.sum()
    - lambda x: x.mean()
    - etc.

    This uses a probe object to detect what method is called on the argument.
    Unlike bytecode analysis, this approach is reliable across Python versions.

    Returns:
        Tuple of (is_simple_agg: bool, agg_func_name: str or None)
        - (True, 'sum') if it's a simple aggregation
        - (False, None) otherwise
    """
    if not callable(func):
        return False, None

    probe = _AggregationProbe()

    try:
        # Call the function with our probe to see what methods it calls
        result = func(probe)
    except Exception:
        # If the function fails (e.g., expects specific types), it's not simple
        return False, None

    # Check if exactly one method was called
    if probe._call_count != 1:
        return False, None

    # Check if any arguments were passed to the method
    if probe._has_args:
        return False, None

    # Check if the called method is a supported aggregation
    method_name = probe._called_method
    if method_name in SQL_PUSHABLE_AGGS:
        return True, method_name

    return False, None


class LazyApply(LazyOp):
    """
    Lazy apply operation with optional groupby support.

    When groupby_cols is provided, applies function to each group.
    When groupby_cols is None, applies function to entire DataFrame.

    SQL Pushdown:
        When the function is a simple aggregation pattern like `lambda x: x.sum()`,
        this operation can be converted to SQL for better performance.

    Example:
        # With groupby - simple aggregation (can be pushed to SQL)
        ds.groupby('category').apply(lambda x: x.sum())

        # With groupby - complex function (falls back to Pandas)
        ds.groupby('category').apply(lambda x: x.nlargest(3, 'value'))

        # Without groupby
        ds.apply(lambda df: df.describe())  # Future use
    """

    def __init__(self, func, *args, groupby_cols: List[str] = None, **kwargs):
        """
        Args:
            func: Function to apply
            groupby_cols: Optional column names to group by
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func
        """
        super().__init__()
        self.func = func
        self.groupby_cols = groupby_cols
        self.args = args
        self.kwargs = kwargs
        # Detect if this is a simple aggregation that can be pushed to SQL
        self._is_simple_agg, self._detected_agg_func = detect_simple_aggregation(func)

    def get_detected_agg_func(self) -> str:
        """Return the detected aggregation function name if this is a simple aggregation."""
        return self._detected_agg_func if self._is_simple_agg else None

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute apply on DataFrame."""
        func_name = getattr(self.func, "__name__", "<callable>")

        if self.groupby_cols:
            self._log_execute("Apply", f"groupby={self.groupby_cols}, func={func_name}")
            # Note: groupby_dropna should be passed from LazyGroupBy but is not available here
            # For apply operations, we use the default dropna=True behavior
            apply_kwargs = dict(self.kwargs)
            apply_kwargs["include_groups"] = False

            result = df.groupby(self.groupby_cols, dropna=True).apply(
                self.func, *self.args, **apply_kwargs
            )
            # Keep the MultiIndex result as-is to match pandas behavior exactly
            # Users can call .reset_index() if they need flat columns
        else:
            self._log_execute("Apply", f"func={func_name}")
            result = df.apply(self.func, *self.args, **self.kwargs)
            if isinstance(result, pd.Series):
                result = result.to_frame()

        self._logger.debug("      -> Apply result shape: %s", result.shape)
        return result

    def describe(self) -> str:
        func_name = getattr(self.func, "__name__", "<callable>")
        if self._is_simple_agg:
            func_name = f"{func_name} [SQL: {self._detected_agg_func}]"
        if self.groupby_cols:
            return f"GroupBy({self.groupby_cols}).apply({func_name})"
        return f"apply({func_name})"

    def can_push_to_sql(self) -> bool:
        """
        Check if this apply can be pushed to SQL.

        Apply operations can be pushed to SQL when:
        1. There are groupby columns (groupby.apply())
        2. The function is a simple aggregation pattern (lambda x: x.sum(), etc.)
        3. There are no extra args/kwargs that would modify behavior
        4. pandas has include_groups parameter (>= 2.1.0) - in older pandas,
           groupby.apply() includes groupby columns in result which SQL doesn't match
        """
        if not self.groupby_cols:
            return False
        if self.args or self.kwargs:
            return False
        return self._is_simple_agg

    def execution_engine(self) -> str:
        """Return which engine this operation should use.

        Returns the canonical 'chDB' / 'Pandas' literal so that
        DataStore.explain() can label this op consistently with the
        segment it lives in. Returning 'SQL' here previously caused
        pushed-down apply() ops to be mislabeled as Pandas in the plan.
        """
        if self.can_push_to_sql():
            return "chDB"
        return "Pandas"


# Aliases for backward compatibility
LazyGroupByFilter = LazyFilter
LazyGroupByTransform = LazyTransform
LazyGroupByApply = LazyApply


class LazyNth(LazyOp):
    """
    Lazy groupby nth operation.

    Returns the nth row from each group. Supports negative indexing.

    Example:
        ds.groupby('category').nth(0)   # First row from each group
        ds.groupby('category').nth(1)   # Second row from each group
        ds.groupby('category').nth(-1)  # Last row from each group
        ds.groupby('category').nth([0, 2])  # First and third rows from each group
    """

    def __init__(
        self, n: Union[int, List[int]], groupby_cols: List[str], dropna: str = None
    ):
        """
        Args:
            n: Integer or list of integers indicating which row(s) to select from each group.
               Negative values select from the end of each group.
            groupby_cols: Column names to group by
            dropna: Optional, how to handle NA values. Can be 'any', 'all', or None.
        """
        super().__init__()
        self.n = n
        self.groupby_cols = groupby_cols
        self.dropna = dropna

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute groupby nth on DataFrame."""
        n_desc = self.n if isinstance(self.n, int) else list(self.n)
        self._log_execute("Nth", f"groupby={self.groupby_cols}, n={n_desc}")

        # Note: groupby_dropna should be passed from LazyGroupBy but is not available here
        # For nth operations, we use the default dropna=True behavior for groupby
        grouped = df.groupby(self.groupby_cols, sort=False, dropna=True)

        # pandas nth() behavior:
        # - Returns rows with their original index preserved
        # - Supports negative indexing
        # - Supports list of indices
        if self.dropna is not None:
            result = grouped.nth(self.n, dropna=self.dropna)
        else:
            result = grouped.nth(self.n)

        self._logger.debug("      -> Nth result shape: %s", result.shape)
        return result

    def describe(self) -> str:
        n_desc = self.n if isinstance(self.n, int) else list(self.n)
        return f"GroupBy({self.groupby_cols}).nth({n_desc})"

    def can_push_to_sql(self) -> bool:
        # nth requires row ordering within groups, complex to push to SQL
        return False

    def execution_engine(self) -> str:
        return "Pandas"


class LazyHead(LazyOp):
    """
    Lazy groupby head operation.

    Returns the first n rows from each group, preserving original index.

    Example:
        ds.groupby('category').head(2)   # First 2 rows from each group
        ds.groupby('category').head()    # First 5 rows from each group (default)
    """

    def __init__(self, n: int, groupby_cols: List[str]):
        """
        Args:
            n: Number of rows to return from each group (default: 5)
            groupby_cols: Column names to group by
        """
        super().__init__()
        self.n = n
        self.groupby_cols = groupby_cols

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute groupby head on DataFrame."""
        self._log_execute("Head", f"groupby={self.groupby_cols}, n={self.n}")

        # Note: groupby_dropna should be passed from LazyGroupBy but is not available here
        # For nth operations, we use the default dropna=True behavior for groupby
        grouped = df.groupby(self.groupby_cols, sort=False, dropna=True)

        # pandas head() returns first n rows from each group with original index preserved
        result = grouped.head(self.n)

        self._logger.debug("      -> Head result shape: %s", result.shape)
        return result

    def describe(self) -> str:
        return f"GroupBy({self.groupby_cols}).head({self.n})"

    def can_push_to_sql(self) -> bool:
        # head requires row ordering within groups, complex to push to SQL
        return False

    def execution_engine(self) -> str:
        return "Pandas"


class LazyTail(LazyOp):
    """
    Lazy groupby tail operation.

    Returns the last n rows from each group, preserving original index.

    Example:
        ds.groupby('category').tail(2)   # Last 2 rows from each group
        ds.groupby('category').tail()    # Last 5 rows from each group (default)
    """

    def __init__(self, n: int, groupby_cols: List[str]):
        """
        Args:
            n: Number of rows to return from each group (default: 5)
            groupby_cols: Column names to group by
        """
        super().__init__()
        self.n = n
        self.groupby_cols = groupby_cols

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute groupby tail on DataFrame."""
        self._log_execute("Tail", f"groupby={self.groupby_cols}, n={self.n}")

        # Note: groupby_dropna should be passed from LazyGroupBy but is not available here
        # For nth operations, we use the default dropna=True behavior for groupby
        grouped = df.groupby(self.groupby_cols, sort=False, dropna=True)

        # pandas tail() returns last n rows from each group with original index preserved
        result = grouped.tail(self.n)

        self._logger.debug("      -> Tail result shape: %s", result.shape)
        return result

    def describe(self) -> str:
        return f"GroupBy({self.groupby_cols}).tail({self.n})"

    def can_push_to_sql(self) -> bool:
        # tail requires row ordering within groups, complex to push to SQL
        return False

    def execution_engine(self) -> str:
        return "Pandas"


class LazyWhere(LazyOp):
    """
    Lazy where operation: keep values where condition is True, replace with other where False.

    This is the pandas-style where (element-wise conditional replacement),
    NOT SQL WHERE (row filtering).

    SQL pushdown is possible when:
    1. Condition is SQL-compatible (Condition object)
    2. other is a scalar value
    3. All column names are known

    SQL equivalent:
        SELECT CASE WHEN cond THEN col ELSE other END AS col, ... FROM table

    Example:
        ds.where(ds['value'] > 100, 0)  # Keep where value > 100, else 0
    """

    def __init__(
        self, condition, other, columns: List[str] = None, alignment: str = None
    ):
        """
        Args:
            condition: Condition object or ColumnExpr containing condition
            other: Value to use where condition is False
            columns: Column names for SQL pushdown (optional, inferred at execution)
            alignment: None when the condition is evaluated on the frame's
                rows; otherwise it is evaluated on the state it was taken
                from and matched to the rows by "position" or "index" (see
                DataStore._mask_alignment).
        """
        super().__init__()
        self.condition = condition
        self.other = other
        self.columns = columns
        self.alignment = alignment
        # Columns the condition compares null-safely in SQL and the kinds of
        # the frame's values (set when the op is added, see
        # DataStore._nan_columns and DataStore._column_value_kinds).
        self.nan_columns: Optional[frozenset] = None
        self.value_kinds: Optional[dict] = None
        self._is_mask = False  # Subclass sets this to True

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute where operation on DataFrame."""
        from .expression_evaluator import ExpressionEvaluator
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .lazy_result import LazyCondition
        from .pandas_col_compat import PandasFallbackExpr

        op_name = "Mask" if self._is_mask else "Where"
        self._log_execute(op_name, f"other={self.other}")

        # Evaluate condition to boolean Series
        cond = self.condition
        if self.alignment is not None:
            bool_series = aligned_mask(cond._execute(), df, self.alignment)
        elif isinstance(cond, ColumnExpr):
            cond_expr = cond._expr
            evaluator = ExpressionEvaluator(df, context)
            bool_series = evaluator.evaluate(cond_expr)
        elif isinstance(cond, (Condition, LazyCondition)):
            if isinstance(cond, LazyCondition):
                cond = cond.condition
            evaluator = ExpressionEvaluator(df, context)
            bool_series = evaluator.evaluate(cond)
        elif isinstance(cond, PandasFallbackExpr):
            evaluator = ExpressionEvaluator(df, context)
            bool_series = evaluator.evaluate(cond)
        elif isinstance(cond, pd.Series):
            bool_series = cond
        else:
            # Try to use as-is (numpy array, etc.)
            bool_series = cond

        # Apply where or mask
        if self._is_mask:
            result = df.mask(bool_series, self.other)
        else:
            result = df.where(bool_series, self.other)

        self._logger.debug("      -> %s result shape: %s", op_name, result.shape)
        return result

    def describe(self) -> str:
        from .column_expr import ColumnExpr
        from .conditions import Condition

        op_name = "mask" if self._is_mask else "where"

        # Describe condition
        cond = self.condition
        if isinstance(cond, ColumnExpr):
            cond_str = str(cond._expr) if hasattr(cond, "_expr") else str(cond)
        elif isinstance(cond, Condition):
            try:
                cond_str = cond.to_sql(quote_char='"')
            except Exception:
                cond_str = str(cond)
        else:
            cond_str = str(type(cond).__name__)

        return f"{op_name}({cond_str}, other={self.other})"

    def can_push_to_sql(
        self, schema: Dict[str, str] = None, pending_computed_columns: set = None
    ) -> bool:
        """
        Check if this where can be pushed to SQL.

        SQL pushdown requires:
        1. function_config allows chDB for 'where'/'mask'
        2. Condition must be SQL-compatible
        3. other must be a scalar
        4. Type compatibility between other and columns (no NO_COMMON_TYPE errors)
        5. All referenced columns exist in schema (not computed columns)
           Note: where() referencing computed columns requires pandas execution
           because SQL generation needs the computed columns to be materialized first

        Args:
            schema: Optional dict mapping column names to types for type-aware checking
            pending_computed_columns: Set of column names that will be added by
                LazyColumnAssignment ops earlier in the current SQL segment.
                Currently NOT used - we fall back to pandas when referencing computed columns.
        """
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .function_executor import function_config

        # A condition evaluated on its own state is applied in pandas
        if self.alignment is not None:
            return False

        # Check function_config - respect user's engine preference
        func_name = "mask" if self._is_mask else "where"
        if not function_config.should_use_chdb(func_name):
            return False

        # Check if condition is SQL-compatible
        cond = self.condition
        if isinstance(cond, ColumnExpr):
            cond = cond._expr if hasattr(cond, "_expr") else None

        if not isinstance(cond, Condition):
            return False

        # Check if other is a scalar (not DataFrame/Series)
        if isinstance(self.other, (pd.DataFrame, pd.Series)):
            return False

        # A replacement of another kind than a column's values changes the
        # column's dtype as pandas does (e.g. to object), which SQL can't;
        # a missing one becomes NULL.
        if not (self.other is None or (isinstance(self.other, float) and pd.isna(self.other))):
            from .core import _sql_replacement_keeps_dtype

            kinds = self.value_kinds
            if kinds is None and getattr(self, "_datastore", None) is not None:
                kinds = self._datastore._column_value_kinds()
            kinds = kinds or {}
            columns = self.columns or list(kinds)
            if not kinds or not all(
                _sql_replacement_keeps_dtype(kinds.get(column), self.other, variant=True)
                for column in columns
            ):
                return False

        # Type compatibility check when schema is available
        if schema and not self._is_type_compatible_with_schema(schema):
            return False

        # Check if all columns referenced in condition exist in schema or pending computed columns
        # This prevents SQL errors when condition references columns that don't exist.
        # When pending_computed_columns is provided, we can push to SQL because SQLBuilder
        # will handle the computed columns via subquery wrapping (CTE-like pattern).
        if schema:
            referenced_cols = self._extract_condition_columns(cond)
            existing_cols = set(schema.keys())
            # Include pending computed columns in the available columns
            if pending_computed_columns:
                existing_cols = existing_cols | pending_computed_columns
            if referenced_cols and not referenced_cols.issubset(existing_cols):
                # Condition references a column that doesn't exist
                return False

        # Scalar other - can push to SQL
        return True

    def _is_type_compatible_with_schema(self, schema: Dict[str, str]) -> bool:
        """
        Check if 'other' type is compatible with all columns in the schema.

        ClickHouse SQL has strict type requirements. These combinations cause issues:
        1. String 'other' + numeric column (Int64/Float64) -> NO_COMMON_TYPE error
        2. Float 'other' + Int column (without explicit cast) -> NO_COMMON_TYPE error
        3. Int 'other' + String column -> handled by Variant type (OK)
        4. Numeric 'other' + Bool column -> ALWAYS fall back to Pandas
           - SQL CASE WHEN converts 0 to false, 1 to true (type change)
           - Pandas preserves the actual int value with object dtype
           - Type correctness is more important than performance

        Args:
            schema: Dict mapping column names to types

        Returns:
            True if type combination is SQL-compatible, False if should fall back to Pandas
        """
        other = self.other

        # None/NaN are always compatible (become NULL)
        if other is None or (isinstance(other, float) and pd.isna(other)):
            return True

        # Detect column types
        has_string_col = False
        has_int_col = False
        has_float_col = False
        has_bool_col = False

        for col_type in schema.values():
            col_type_lower = col_type.lower()
            # Include pandas 'object' dtype (pandas <3.0) and 'str' dtype (pandas 3.0+)
            if any(
                t in col_type_lower for t in ("string", "fixedstring", "enum", "uuid", "object", "str")
            ):
                has_string_col = True
            elif any(t in col_type_lower for t in ("float", "double", "decimal")):
                has_float_col = True
            elif any(t in col_type_lower for t in ("int", "uint")):
                has_int_col = True
            elif "bool" in col_type_lower:
                has_bool_col = True

        # Case 1: String 'other' - incompatible with numeric columns
        if isinstance(other, str):
            if has_int_col or has_float_col:
                return False  # Would cause NO_COMMON_TYPE

        # Case 2: Float 'other' + Int column - ClickHouse doesn't auto-convert
        if isinstance(other, float) and has_int_col:
            return False  # Would cause NO_COMMON_TYPE

        # Case 3: Int 'other' + String column - handled by Variant type

        # Case 4: Numeric 'other' + Bool column -> ALWAYS fall back to Pandas
        # SQL CASE WHEN converts numeric values to bool (0->false, 1->true),
        # which changes both the value and the dtype.
        # Pandas keeps the actual int value and uses object dtype for mixed types.
        # Type correctness is more important than performance.
        if (
            has_bool_col
            and isinstance(other, (int, float))
            and not isinstance(other, bool)
        ):
            return (
                False  # Always fall back to Pandas for bool columns with numeric other
            )

        return True

    def _extract_condition_columns(self, condition) -> set:
        """
        Extract column names referenced in a condition.

        Args:
            condition: Condition object to analyze

        Returns:
            Set of column names referenced in the condition
        """
        columns = set()

        if condition is None:
            return columns

        from .expressions import Field

        # Try to extract columns from condition
        if hasattr(condition, "left"):
            columns.update(self._extract_condition_columns(condition.left))
        if hasattr(condition, "right"):
            columns.update(self._extract_condition_columns(condition.right))
        if hasattr(condition, "field") and isinstance(condition.field, Field):
            columns.add(condition.field.name.strip("\"'"))
        if isinstance(condition, Field):
            columns.add(condition.name.strip("\"'"))

        # Handle nested conditions
        if hasattr(condition, "conditions"):
            for cond in condition.conditions:
                columns.update(self._extract_condition_columns(cond))

        return columns

    def get_sql_case_when(
        self, columns: List[str], quote_char: str = '"'
    ) -> Dict[str, str]:
        """
        Generate SQL CASE WHEN expressions for each column.

        Args:
            columns: List of column names to transform
            quote_char: Quote character for identifiers

        Returns:
            Dict mapping column names to CASE WHEN expressions
        """
        from .column_expr import ColumnExpr
        from .conditions import Condition

        # Get condition SQL
        cond = self.condition
        if isinstance(cond, ColumnExpr):
            cond = cond._expr if hasattr(cond, "_expr") else cond

        if isinstance(cond, Condition):
            cond_sql = cond.to_sql(quote_char=quote_char)
        else:
            raise ValueError("Cannot convert condition to SQL")

        # For mask, invert the condition
        if self._is_mask:
            cond_sql = f"NOT ({cond_sql})"

        # Format other value
        if isinstance(self.other, str):
            other_sql = f"'{self.other}'"
        elif self.other is None or (
            isinstance(self.other, float) and pd.isna(self.other)
        ):
            other_sql = "NULL"
        else:
            other_sql = str(self.other)

        # Generate CASE WHEN for each column
        result = {}
        for col in columns:
            col_quoted = f"{quote_char}{col}{quote_char}"
            result[col] = f"CASE WHEN {cond_sql} THEN {col_quoted} ELSE {other_sql} END"

        return result

    def execution_engine(self) -> str:
        """Return execution engine based on pushdown capability."""
        return "chDB" if self.can_push_to_sql() else "Pandas"


class LazyMask(LazyWhere):
    """
    Lazy mask operation: replace values where condition is True with other.

    This is the opposite of where:
    - where: keep where True, replace where False
    - mask: replace where True, keep where False

    Example:
        ds.mask(ds['value'] > 100, -1)  # Replace where value > 100 with -1
    """

    def __init__(
        self, condition, other, columns: List[str] = None, alignment: str = None
    ):
        super().__init__(condition, other, columns, alignment)
        self._is_mask = True


class LazyJoin(LazyOp):
    """
    Lazy join operation for DataFrame execution.

    Performs pandas merge on two DataFrames.

    Example:
        ds1.join(ds2, on='user_id', how='inner')
    """

    def __init__(
        self, right, on=None, how="inner", left_on=None, right_on=None, **merge_kwargs
    ):
        """
        Args:
            right: Right DataFrame or DataStore to join with (lazy - executed when needed)
            on: Column name(s) to join on
            how: Join type, as ``JoinType.parse()`` accepts it
            left_on: Column name in left DataFrame
            right_on: Column name in right DataFrame
            **merge_kwargs: Other pandas.merge() arguments (suffixes, left_index, ...)
        """
        from .enums import JoinType

        super().__init__()
        self.right = _operand_state(right)  # Can be DataFrame or DataStore
        self.on = on
        self.how = JoinType.parse(how).pandas_how
        self.left_on = left_on
        self.right_on = right_on
        self.merge_kwargs = merge_kwargs

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute pandas merge."""
        from .pandas_compat import _pandas_merge

        self._log_execute("Join", f"how='{self.how}', on={self.on}")
        left_rows = len(df)

        # Lazily execute the right side if it's a DataStore
        if hasattr(self.right, "_execute"):
            right_df = self.right._execute()
        else:
            right_df = self.right

        right_rows = len(right_df)

        result = _pandas_merge(
            df,
            right_df,
            on=self.on,
            how=self.how,
            left_on=self.left_on,
            right_on=self.right_on,
            **self.merge_kwargs,
        )

        self._logger.debug(
            "    [Pandas] -> Joined: left(%d) x right(%d) = %d rows",
            left_rows,
            right_rows,
            len(result),
        )
        return result

    def describe(self) -> str:
        on_desc = (
            self.on if self.on else f"left_on={self.left_on}, right_on={self.right_on}"
        )
        return f"Join (how='{self.how}', on={on_desc})"

    def transform_columns(self, columns: List[str]) -> List[str]:
        """Columns pandas.merge() returns, found by merging empty frames."""
        from .core import DataStore
        from .pandas_compat import _pandas_merge

        right = self.right
        try:
            if isinstance(right, DataStore):
                right_columns = right._get_current_columns()
            elif isinstance(right, pd.DataFrame):
                right_columns = list(right.columns)
            elif isinstance(right, pd.Series):
                right_columns = [right.name]
            else:
                return columns
            empty_index = pd.Index([], dtype=object)
            merged = _pandas_merge(
                pd.DataFrame(columns=columns, index=empty_index),
                pd.DataFrame(columns=right_columns, index=empty_index),
                on=self.on,
                how=self.how,
                left_on=self.left_on,
                right_on=self.right_on,
                **self.merge_kwargs,
            )
        except Exception:
            return columns
        return list(merged.columns)

    def can_push_to_sql(self) -> bool:
        # Join can be pushed to SQL when both sides have SQL sources
        return False

    def execution_engine(self) -> str:
        return "Pandas"


class LazyUnion(LazyOp):
    """
    Lazy union operation (vertical concatenation).

    Concatenates two DataFrames vertically.

    Example:
        ds1.union(ds2)
    """

    def __init__(self, other, all: bool = False):
        """
        Args:
            other: DataFrame or DataStore to union with (lazy - executed when needed)
            all: If True, keep all rows (UNION ALL). If False, remove duplicates (UNION).
        """
        super().__init__()
        self.other = _operand_state(other)  # Can be DataFrame or DataStore
        self.all = all

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute pandas concat."""
        self._log_execute("Union", f"all={self.all}")
        left_rows = len(df)

        # Lazily execute the other side if it's a DataStore
        if hasattr(self.other, "_execute"):
            other_df = self.other._execute()
        else:
            other_df = self.other

        right_rows = len(other_df)

        result = pd.concat([df, other_df], ignore_index=True)

        if not self.all:
            # UNION (without ALL) removes duplicates
            result = result.drop_duplicates()

        self._logger.debug(
            "    [Pandas] -> Union: %d + %d = %d rows",
            left_rows,
            right_rows,
            len(result),
        )
        return result

    def describe(self) -> str:
        return f"Union (all={self.all})"

    def can_push_to_sql(self) -> bool:
        return False

    def execution_engine(self) -> str:
        return "Pandas"


class LazyBooleanMask(LazyOp):
    """
    Lazy boolean mask filtering operation.

    Implements pandas-style boolean mask indexing: df[[True, False, True, ...]]
    This filters rows based on a list of boolean values.

    Examples:
        ds[[True, True, False]]  # Keep first two rows, drop third
        ds[[False, True, True, False]]  # Keep rows at indices 1 and 2
    """

    def __init__(self, mask: list):
        """
        Args:
            mask: List of boolean values. Length must match DataFrame row count.
        """
        super().__init__()
        self.mask = mask

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute boolean mask filtering using pandas loc."""
        self._log_execute("BooleanMask", f"mask length={len(self.mask)}")
        rows_before = len(df)

        # Use pandas boolean indexing (preserves original index like pandas)
        result = df[self.mask]

        self._logger.debug("      -> df[mask]: %d -> %d rows", rows_before, len(result))
        return result

    def describe(self) -> str:
        mask_len = len(self.mask)
        true_count = sum(self.mask)
        return f"Boolean mask filter ({true_count}/{mask_len} rows selected)"

    def can_push_to_sql(self) -> bool:
        """Boolean mask cannot be pushed to SQL."""
        return False


class LazySliceStep(LazyOp):
    """
    Lazy slice operation with step support.

    Implements pandas-style slice with step: df[start:stop:step]
    This is implemented via SQL using ROW_NUMBER() for efficiency.

    Examples:
        ds[::2]       # Every 2nd row (step=2, start=0)
        ds[1::2]      # Every 2nd row starting at index 1
        ds[::3]       # Every 3rd row
        ds[1:8:2]     # Rows 1,3,5,7 (from 1 to 8, step 2)
        ds[::-1]      # Reverse order (all rows, reversed)
        ds[8:2:-2]    # Rows 8,6,4 (reverse with step)
    """

    def __init__(self, start: int = None, stop: int = None, step: int = 1):
        """
        Args:
            start: Start index (0-based, inclusive). None means 0 for positive step, -1 for negative.
            stop: Stop index (0-based, exclusive). None means end for positive step, beginning for negative.
            step: Step size. Positive for forward, negative for reverse.
        """
        super().__init__()
        self.start = start
        self.stop = stop
        self.step = step

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute slice with step using pandas iloc."""
        self._log_execute(
            "SliceStep", f"start={self.start}, stop={self.stop}, step={self.step}"
        )
        rows_before = len(df)

        # Use pandas iloc for slicing with step
        result = df.iloc[self.start : self.stop : self.step]

        self._logger.debug(
            "      -> df.iloc[%s:%s:%s]: %d -> %d rows",
            self.start,
            self.stop,
            self.step,
            rows_before,
            len(result),
        )
        return result

    def describe(self) -> str:
        start_str = "" if self.start is None else str(self.start)
        stop_str = "" if self.stop is None else str(self.stop)
        step_str = "" if self.step is None or self.step == 1 else str(self.step)

        if step_str:
            return f"Slice [{start_str}:{stop_str}:{step_str}]"
        elif start_str or stop_str:
            return f"Slice [{start_str}:{stop_str}]"
        else:
            return "Slice [:]"

    def can_push_to_sql(self) -> bool:
        """
        Slice with step can be pushed to SQL using ROW_NUMBER().

        For positive step: WHERE (row_num - start) % step = 0 AND row_num >= start AND row_num < stop
        For negative step: More complex, requires reversing and then applying step
        """
        # Only push simple positive step to SQL for now
        # Negative step (reverse) is more complex and pandas handles it well
        return self.step is not None and self.step > 0

    def execution_engine(self) -> str:
        if self.can_push_to_sql():
            return "chDB"
        return "Pandas"

    def to_sql_condition(self, row_num_col: str = "__row_num__") -> str:
        """
        Generate SQL WHERE condition for step slicing.

        Args:
            row_num_col: Name of the row number column (0-based)

        Returns:
            SQL WHERE condition string
        """
        conditions = []
        step = self.step if self.step else 1

        if step > 0:
            # Forward slicing
            start = self.start if self.start is not None else 0

            # Rows where (row_num - start) % step = 0
            if step > 1:
                conditions.append(f"({row_num_col} - {start}) % {step} = 0")

            # row_num >= start
            if start > 0:
                conditions.append(f"{row_num_col} >= {start}")

            # row_num < stop
            if self.stop is not None:
                conditions.append(f"{row_num_col} < {self.stop}")

        else:
            # Negative step - handled by pandas execution
            # This method shouldn't be called for negative step
            pass

        return " AND ".join(conditions) if conditions else "1=1"


class LazyILoc(LazyOp):
    """
    Lazy positional row selection: df.iloc[rows].

    Holds the row part of ds.iloc[...] (a slice, a list of integer positions
    or a boolean mask) and applies it with pandas, so the selected rows keep
    their index like pandas.

    Examples:
        ds.iloc[1:3]       # Rows at positions 1 and 2
        ds.iloc[[0, 2]]    # Rows at positions 0 and 2
        ds.iloc[[True, False, True]]
    """

    def __init__(self, rows):
        """
        Args:
            rows: A slice, or a list of integer positions or booleans.
        """
        super().__init__()
        self.rows = rows

    def execute(self, df: pd.DataFrame, context: "DataStore") -> pd.DataFrame:
        """Execute the row selection using pandas iloc."""
        self._log_execute("ILoc", self.describe())
        rows_before = len(df)

        result = df.iloc[self.rows]

        self._logger.debug("      -> df.iloc[rows]: %d -> %d rows", rows_before, len(result))
        return result

    def describe(self) -> str:
        rows = self.rows
        if isinstance(rows, slice):
            parts = ["" if v is None else str(v) for v in (rows.start, rows.stop)]
            if rows.step is not None:
                parts.append(str(rows.step))
            return f"iloc rows [{':'.join(parts)}]"
        shown = ", ".join(str(v) for v in rows[:10])
        if len(rows) > 10:
            shown += ", ..."
        return f"iloc rows [{shown}]"

    def can_push_to_sql(self) -> bool:
        """Positional row selection runs on pandas."""
        return False
