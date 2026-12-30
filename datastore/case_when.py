"""
CASE WHEN expression builder for DataStore.

Provides a fluent API for building SQL CASE WHEN expressions:

    ds['grade'] = ds.when(ds['score'] >= 90, 'A') \\
                    .when(ds['score'] >= 80, 'B') \\
                    .when(ds['score'] >= 60, 'C') \\
                    .otherwise('F')

This compiles to SQL:
    CASE WHEN score >= 90 THEN 'A'
         WHEN score >= 80 THEN 'B'
         WHEN score >= 60 THEN 'C'
         ELSE 'F'
    END

Execution Engine:
- Default: SQL (chDB) for better performance
- Can be configured via function_config.use_pandas('when') to use pandas (np.select)
"""

from typing import Any, List, Tuple, Optional, TYPE_CHECKING, Union
import numpy as np
import pandas as pd

from .expressions import Expression, Literal, OpaqueValue
from .conditions import Condition
from .utils import dataframe_sql, format_identifier
from .config import get_logger

if TYPE_CHECKING:
    from .core import DataStore
    from .column_expr import ColumnExpr

__all__ = ['CaseWhenBuilder', 'CaseWhenExpr']

_logger = get_logger()


class CaseWhenExpr(Expression):
    """
    SQL CASE WHEN expression that can be assigned to a column.

    This is the final expression returned by CaseWhenBuilder.otherwise().
    It can:
    1. Generate SQL: CASE WHEN cond1 THEN val1 WHEN cond2 THEN val2 ... ELSE default END
    2. Execute via pandas: np.select(conditions, choices, default)

    Example:
        >>> expr = CaseWhenExpr(
        ...     cases=[(ds['score'] >= 90, 'A'), (ds['score'] >= 80, 'B')],
        ...     default='F',
        ...     datastore=ds
        ... )
        >>> ds['grade'] = expr
    """

    _context_attributes = frozenset({"_datastore"})

    def __init__(
        self,
        cases: List[Tuple[Any, Any]],
        default: Any,
        datastore: 'DataStore',
        alias: Optional[str] = None,
    ):
        """
        Initialize a CaseWhenExpr.

        Args:
            cases: List of (condition, value) tuples
            default: Default value when no condition matches (ELSE clause)
            datastore: Reference to the DataStore for context
            alias: Optional output column alias
        """
        from .column_expr import frozen_state

        super().__init__(alias=alias)
        self._cases = cases
        self._default = default
        self._datastore = frozen_state(datastore)

    def to_sql(self, quote_char: str = '"', **kwargs) -> str:
        """
        Generate SQL CASE WHEN expression.

        Returns:
            SQL string like: CASE WHEN score >= 90 THEN 'A' WHEN score >= 80 THEN 'B' ELSE 'F' END
        """
        if self.contains_pandas_fallback():
            raise NotImplementedError(
                "This CASE WHEN holds a value that is evaluated in pandas and has no SQL"
            )
        parts = ["CASE"]

        # ClickHouse types small integer literals as UInt8, so a CASE whose
        # branches are all integer literals comes back as uint8 and wraps on
        # later subtraction. pandas gives int64 (np.select / np.where).
        widen = self._all_integer_literals()

        for condition, value in self._cases:
            cond_sql = self._condition_to_sql(condition, quote_char)
            val_sql = self._value_to_sql(value, widen)
            parts.append(f"WHEN {cond_sql} THEN {val_sql}")

        parts.append(f"ELSE {self._value_to_sql(self._default, widen)}")
        parts.append("END")

        result = " ".join(parts)

        if self.alias:
            result = f"{result} AS {format_identifier(self.alias, quote_char)}"

        return result

    def _condition_to_sql(self, condition: Any, quote_char: str) -> str:
        """Convert a condition to SQL."""
        from .column_expr import ColumnExpr

        if isinstance(condition, Condition):
            return condition.to_sql(quote_char=quote_char)
        elif isinstance(condition, ColumnExpr):
            # ColumnExpr wrapping a condition
            if condition._expr is not None:
                if isinstance(condition._expr, Condition):
                    return condition._expr.to_sql(quote_char=quote_char)
                return condition._expr.to_sql(quote_char=quote_char)
            raise ValueError(f"ColumnExpr does not contain a valid condition: {condition}")
        elif hasattr(condition, 'to_sql'):
            return condition.to_sql(quote_char=quote_char)
        else:
            raise ValueError(f"Cannot convert {type(condition)} to SQL condition")

    def _all_integer_literals(self) -> bool:
        """True iff every THEN/ELSE value is a plain integer that fits Int64 (not bool, not NULL)."""
        values = [v for _, v in self._cases] + [self._default]
        return all(
            isinstance(v, (int, np.integer))
            and not isinstance(v, (bool, np.bool_))
            and -(2**63) <= int(v) < 2**63
            for v in values
        )

    def _value_to_sql(self, value: Any, widen_int: bool = False) -> str:
        """Convert a value to SQL literal.

        With ``widen_int`` an integer literal is cast to Int64 so the CASE
        result matches pandas' int64 instead of ClickHouse's UInt8.
        """
        from .column_expr import ColumnExpr

        if value is None:
            return "NULL"
        elif isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        elif isinstance(value, str):
            # Escape backslashes before single quotes in ClickHouse literals
            escaped = value.replace("\\", "\\\\").replace("'", "''")
            return f"'{escaped}'"
        elif isinstance(value, (int, float)):
            if pd.isna(value):
                return "NULL"
            if widen_int and isinstance(value, int):
                return f"toInt64({value})"
            return str(value)
        elif isinstance(value, np.integer) and widen_int:
            return f"toInt64({int(value)})"
        elif isinstance(value, Expression):
            return value.to_sql(quote_char='"')
        elif isinstance(value, ColumnExpr):
            if value._expr is not None:
                return value._expr.to_sql(quote_char='"')
            return f'"{value._column_name}"'
        else:
            # Try to convert to string
            return f"'{str(value)}'"

    def contains_pandas_fallback(self) -> bool:
        """True iff any condition / replacement / default in this CASE
        holds a value with no SQL (an ``OpaqueValue`` other than a
        subquery: a :class:`PandasFallbackExpr`, or a lazy value such as a
        window computed by its pandas method) — meaning the expression
        cannot be serialized to SQL and must be evaluated in pandas.

        Used by ``evaluate`` (force np.select) and by
        ``ColumnExpr.is_pandas_only`` (route the containing assign() /
        with_column() through the pandas segment, so the planner never
        tries to splice this CASE into a SELECT clause).
        """
        return any(
            isinstance(node, OpaqueValue) and not node.subquery for node in self.subtree()
        )

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        """
        Execute the CASE WHEN expression using the configured engine.

        Engine selection is based on function_config settings:
        - Default: SQL (chDB) for better performance
        - Can use pandas (np.select) if configured via function_config.use_pandas('when')
        - PandasFallbackExpr anywhere in the tree forces pandas (the SQL
          path has no way to serialize a fallback wrapper).

        Args:
            df: DataFrame to evaluate against

        Returns:
            pd.Series with the computed values
        """
        from .function_executor import function_config

        if self.contains_pandas_fallback():
            _logger.debug("[CaseWhenExpr] Contains pd.col fallback, using Pandas engine")
            return self._evaluate_via_pandas(df)

        if function_config.should_use_pandas('when'):
            _logger.debug("[CaseWhenExpr] Using Pandas engine (np.select)")
            return self._evaluate_via_pandas(df)
        else:
            _logger.debug("[CaseWhenExpr] Using SQL engine (chDB)")
            return self._evaluate_via_chdb(df)

    def _evaluate_via_chdb(self, df: pd.DataFrame) -> pd.Series:
        """
        Execute CASE WHEN via chDB SQL engine.

        Uses the SQL representation of the expression and executes it via chDB's
        Python() table function for potentially better performance on large datasets.

        Args:
            df: DataFrame to evaluate against

        Returns:
            pd.Series with the computed values
        """
        from .executor import get_executor

        # Handle empty DataFrame - chDB may not handle this well
        if len(df) == 0:
            _logger.debug("[CaseWhenExpr] Empty DataFrame, falling back to Pandas")
            return self._evaluate_via_pandas(df)

        # Generate SQL for the CASE WHEN expression
        sql_expr = dataframe_sql(self)
        _logger.debug("[CaseWhenExpr] SQL: %s", sql_expr)

        try:
            # Execute via chDB
            executor = get_executor()
            result = executor.execute_expression(sql_expr, df)

            # Ensure result has the correct index
            if isinstance(result, pd.Series):
                result.index = df.index

            return result
        except Exception as e:
            # Fallback to Pandas if chDB execution fails
            # (e.g., type incompatibility issues)
            _logger.debug("[CaseWhenExpr] chDB execution failed, falling back to Pandas: %s", e)
            return self._evaluate_via_pandas(df)

    def _evaluate_via_pandas(self, df: pd.DataFrame) -> pd.Series:
        """
        Execute CASE WHEN via pandas using np.select.

        This is the pandas fallback execution path.

        Args:
            df: DataFrame to evaluate against

        Returns:
            pd.Series with the computed values
        """
        from .expression_evaluator import ExpressionEvaluator
        from .column_expr import ColumnExpr

        # Build conditions list for np.select
        conditions = []
        choices = []

        evaluator = ExpressionEvaluator(df, self._datastore)

        def _evaluate_value(val):
            """Evaluate a value that could be Expression, ColumnExpr,
            PandasFallbackExpr (translated pd.col chain), or literal."""
            from .pandas_col_compat import PandasFallbackExpr

            if isinstance(val, ColumnExpr):
                # ColumnExpr - evaluate using evaluator
                result = evaluator.evaluate(val)
                if isinstance(result, pd.Series):
                    return result.values
                return result
            elif isinstance(val, Expression):
                result = evaluator.evaluate(val)
                if isinstance(result, pd.Series):
                    return result.values
                return result
            elif isinstance(val, PandasFallbackExpr):
                # Translated pd.col chain we couldn't push to SQL
                # (.astype, np.log, ...). The evaluator unwraps and runs
                # the original pandas Expression against ``df``.
                result = evaluator.evaluate(val)
                if isinstance(result, pd.Series):
                    return result.values
                return result
            else:
                # Literal value
                return val

        for condition, value in self._cases:
            # Evaluate condition to boolean Series
            cond_result = evaluator.evaluate(condition)
            if isinstance(cond_result, pd.Series):
                conditions.append(cond_result.values)
            else:
                conditions.append(cond_result)

            # Evaluate value (could be Expression, ColumnExpr, or literal)
            choices.append(_evaluate_value(value))

        # Evaluate default
        default_val = _evaluate_value(self._default)

        # Use np.select for efficient conditional selection
        result = np.select(conditions, choices, default=default_val)

        return pd.Series(result, index=df.index)

    def execution_engine(self) -> str:
        """
        Return which engine will execute this expression.

        Returns:
            'chDB' if using SQL engine (default)
            'Pandas' if configured to use pandas via function_config
        """
        from .function_executor import function_config

        if function_config.should_use_pandas('when'):
            return 'Pandas'
        return 'chDB'

    def __repr__(self) -> str:
        cases_repr = ", ".join(f"({c}, {v})" for c, v in self._cases)
        return f"CaseWhenExpr(cases=[{cases_repr}], default={self._default})"


class CaseWhenBuilder:
    """
    Builder for SQL CASE WHEN expressions.

    Provides a fluent API for building conditional expressions:

        ds['grade'] = ds.when(ds['score'] >= 90, 'A') \\
                        .when(ds['score'] >= 80, 'B') \\
                        .when(ds['score'] >= 60, 'C') \\
                        .otherwise('F')

    The builder collects (condition, value) pairs until .otherwise() is called,
    which returns the final CaseWhenExpr that can be assigned to a column.

    Note: .otherwise() MUST be called to complete the expression.
    """

    def __init__(self, datastore: 'DataStore'):
        """
        Initialize the builder.

        Args:
            datastore: Reference to the DataStore for context
        """
        self._datastore = datastore
        self._cases: List[Tuple[Any, Any]] = []

    def when(self, condition: Any, value: Any) -> 'CaseWhenBuilder':
        """
        Add a WHEN condition.

        Args:
            condition: Boolean condition (e.g., ds['score'] >= 90,
                       or a pandas 3.x ``pd.col(...)`` expression).
            value: Value to use when condition is True. May also be a
                   ``pd.col(...)`` expression.

        Returns:
            self for method chaining

        Example:
            >>> builder.when(ds['score'] >= 90, 'A')
            ...        .when(ds['score'] >= 80, 'B')
            >>> builder.when(pd.col('score') >= 90, 'A')   # pandas 3.x
        """
        from .pandas_col_compat import (
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        if is_pandas_col_expression(condition):
            condition = translate_pandas_expression(condition)
        if is_pandas_col_expression(value):
            value = translate_pandas_expression(value)
        self._cases.append((condition, value))
        return self

    def otherwise(self, default: Any) -> CaseWhenExpr:
        """
        Set the ELSE value and return the final expression.

        This method MUST be called to complete the CASE WHEN expression.

        Args:
            default: Default value when no condition matches. May be a
                pandas 3.x ``pd.col(...)`` expression.

        Returns:
            CaseWhenExpr that can be assigned to a column

        Example:
            >>> expr = ds.when(ds['score'] >= 90, 'A') \\
            ...          .when(ds['score'] >= 80, 'B') \\
            ...          .otherwise('F')
            >>> ds['grade'] = expr
        """
        if not self._cases:
            raise ValueError("CaseWhenBuilder requires at least one .when() condition before .otherwise()")

        from .pandas_col_compat import (
            is_pandas_col_expression,
            translate_pandas_expression,
        )

        if is_pandas_col_expression(default):
            default = translate_pandas_expression(default)

        return CaseWhenExpr(
            cases=self._cases.copy(),
            default=default,
            datastore=self._datastore,
        )

    def __repr__(self) -> str:
        cases_repr = ", ".join(f"({c}, {v})" for c, v in self._cases)
        return f"CaseWhenBuilder(cases=[{cases_repr}])"
