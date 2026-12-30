"""
SQL Execution Engine for DataStore.

This module encapsulates the SQL building and execution logic, extracting common
patterns from core.py to reduce code duplication and improve maintainability.

Key Classes:
- WhereMaskCaseExpr: SQL CASE WHEN expression for LazyWhere/LazyMask pushdown
- ExtractedClauses: Dataclass holding SQL clauses extracted from LazyOps
- SQLExecutionEngine: Main class for executing lazy operations via SQL

Design Goals:
1. Eliminate repeated LazyRelationalOp parsing code (6+ occurrences in core.py)
2. Centralize ascending_list normalization
3. Provide a clean interface for SQL building and execution
"""

from copy import copy
from contextlib import ExitStack
from dataclasses import dataclass, field
import functools
import re
from typing import List, Optional, Dict, Any, Set, Tuple, TYPE_CHECKING
import pandas as pd

from .expressions import (
    Field,
    Expression,
    Literal,
    Star,
    RowPosition,
    bind_projection_item,
    is_star_item,
    projection_name,
    resolve_computed_references,
)
from .lazy_ops import (
    LazyOp,
    LazyRelationalOp,
    LazyGroupByAgg,
    LazyColumnAssignment,
    LazyJoin,
    LazyWhere,
    LazyMask,
    LazyDistinct,
)
from .functions import window_reads_row_number
from .sql_builder import SQLBuilder
from .utils import (
    normalize_ascending,
    map_agg_func,
    build_orderby_clause,
    merge_orderby_fields,
    is_stable_sort,
    format_identifier,
    compose_slice,
    current_row_position_scope,
    row_position_scope,
    row_position_sql,
    DEFAULT_ROW_POSITION,
    unique_name,
    SKIPNA_AGG_FUNCS,
)
from .config import get_logger

if TYPE_CHECKING:
    from .core import DataStore
    from .query_planner import QueryPlan


class WhereMaskCaseExpr(Expression):
    """
    SQL CASE WHEN expression for LazyWhere/LazyMask pushdown.

    This is different from case_when.CaseWhenExpr which is for the general
    CASE WHEN API (ds.when(...).otherwise(...)). This class specifically
    handles the SQL pushdown for pandas-style df.where() and df.mask().

    Generates: CASE WHEN cond THEN col ELSE other END AS col

    For mask (opposite of where):
    CASE WHEN NOT(cond) THEN col ELSE other END AS col

    Type handling:
    - For numeric columns: uses the literal other value
    - For string columns with numeric other: uses Variant type to preserve mixed types
    - NULL is used as a safe fallback for type mismatches
    """

    def __init__(
        self,
        column: str,
        where_ops: List,
        quote_char: str = '"',
        col_type: str = None,
        alias: str = None,
    ):
        """
        Args:
            column: Column name to transform
            where_ops: List of LazyWhere/LazyMask operations
            quote_char: Quote character for identifiers
            col_type: Column type (for type-aware other value formatting)
            alias: Optional output alias (defaults to column name)
        """
        self.column = column
        self.where_ops = where_ops
        self.quote_char = quote_char
        self.col_type = col_type or "Unknown"
        self.alias = alias or column

    def _is_numeric_type(self) -> bool:
        """Check if column is a numeric type."""
        col_type_lower = self.col_type.lower()
        numeric_types = ("int", "float", "double", "decimal", "uint", "number")
        return any(t in col_type_lower for t in numeric_types)

    def _is_string_type(self) -> bool:
        """Check if column is a string type."""
        col_type_lower = self.col_type.lower()
        # Include pandas 'object' dtype (pandas <3.0) and 'str' dtype (pandas 3.0+)
        # which are typically used for strings
        string_types = ("string", "fixedstring", "enum", "uuid", "object", "str")
        return any(t in col_type_lower for t in string_types)

    def _is_date_type(self) -> bool:
        """Check if column is a date/datetime type."""
        col_type_lower = self.col_type.lower()
        date_types = ("date", "datetime", "datetime64")
        return any(t in col_type_lower for t in date_types)

    def _is_bool_type(self) -> bool:
        """Check if column is a boolean type."""
        col_type_lower = self.col_type.lower()
        return "bool" in col_type_lower

    def _needs_variant_type(self, other) -> bool:
        """Check if we need to use Variant type to preserve mixed types."""
        if other is None or (isinstance(other, float) and pd.isna(other)):
            return False
        return self._is_string_type() and isinstance(other, (int, float))

    def _get_variant_type(self, other) -> str:
        """Get the Variant type string for mixed type scenarios."""
        if isinstance(other, float):
            return "Variant(String, Float64)"
        else:
            return "Variant(String, Int64)"

    def _format_other_value(self, other, use_variant: bool = False) -> str:
        """Format the 'other' value for SQL, considering column type."""
        # None or NaN -> NULL
        if other is None or (isinstance(other, float) and pd.isna(other)):
            return "NULL"

        # Date/DateTime columns: numeric 'other' is incompatible, use NULL
        if self._is_date_type() and isinstance(other, (int, float)):
            return "NULL"

        # Boolean columns: preserve boolean semantics
        if self._is_bool_type() and isinstance(other, (int, float)):
            if other == 0:
                return "false"
            elif other == 1:
                return "true"
            else:
                return "NULL"

        # String value
        if isinstance(other, str):
            escaped = other.replace("\\", "\\\\").replace("'", "''")
            base_val = f"'{escaped}'"
            if use_variant:
                return f"{base_val}::{self._get_variant_type(other)}"
            return base_val

        # Numeric value
        if isinstance(other, (int, float)):
            base_val = str(other)
            if use_variant:
                return f"{base_val}::{self._get_variant_type(other)}"
            elif self._is_string_type():
                return f"'{other}'"
            else:
                return base_val

        # Boolean
        if isinstance(other, bool):
            return "1" if other else "0"

        # Default: try string conversion
        return f"'{other}'"

    def to_sql(self, quote_char: str = None, **kwargs) -> str:
        """Generate SQL CASE WHEN expression."""
        from .column_expr import ColumnExpr
        from .conditions import Condition
        from .config import is_performance_mode
        from .lazy_ops import _null_safe_comparisons

        qc = quote_char or self.quote_char
        col_quoted = f"{qc}{self.column}{qc}"

        # Check if any operation needs Variant type
        use_variant = any(self._needs_variant_type(op.other) for op in self.where_ops)

        # Start with the column itself, optionally cast to Variant
        if use_variant:
            variant_type = None
            for op in self.where_ops:
                if self._needs_variant_type(op.other):
                    variant_type = self._get_variant_type(op.other)
                    break
            current_expr = f"{col_quoted}::{variant_type}"
        else:
            current_expr = col_quoted

        # Apply each where/mask operation in order
        for op in self.where_ops:
            cond = op.condition
            if isinstance(cond, ColumnExpr):
                cond = cond._expr if hasattr(cond, "_expr") else cond

            if isinstance(cond, Condition):
                if not is_performance_mode():
                    # NaN compares as pandas does; a NULL left stands for
                    # pandas NA, which the ELSE branch replaces as pandas does.
                    cond = _null_safe_comparisons(cond, op.nan_columns or frozenset())
                cond_sql = cond.to_sql(quote_char=qc)
            else:
                raise ValueError(f"Cannot convert condition to SQL: {type(cond)}")

            # For mask, invert the condition
            if op._is_mask:
                cond_sql = f"NOT ({cond_sql})"

            # Format other value with type awareness
            other_sql = self._format_other_value(op.other, use_variant=use_variant)

            # Build CASE WHEN
            current_expr = (
                f"CASE WHEN {cond_sql} THEN {current_expr} ELSE {other_sql} END"
            )

        # Use alias
        alias_quoted = f"{qc}{self.alias}{qc}"
        return f"{current_expr} AS {alias_quoted}"

    def __repr__(self) -> str:
        return f"WhereMaskCaseExpr({self.column}, {len(self.where_ops)} ops, type={self.col_type})"


# Backward compatibility alias
CaseWhenExpr = WhereMaskCaseExpr


@dataclass
class ExtractedClauses:
    """
    Holds SQL clauses extracted from a list of LazyRelationalOps.

    This eliminates the repeated pattern of iterating through ops and
    checking op_type == 'WHERE', 'ORDER BY', 'LIMIT', 'OFFSET'.
    """

    where_conditions: List[Any] = field(default_factory=list)
    orderby_fields: List[Tuple[Any, bool]] = field(default_factory=list)
    orderby_kind: str = "quicksort"
    limit_value: Optional[int] = None
    offset_value: Optional[int] = None
    select_fields: List[Expression] = field(default_factory=list)
    empty_column_select: bool = False
    explicit_column_selection: bool = (
        False  # True if SELECT explicitly listed columns (without *)
    )

    def has_orderby(self) -> bool:
        """Check if ORDER BY is present."""
        return len(self.orderby_fields) > 0

    def has_where(self) -> bool:
        """Check if WHERE is present."""
        return len(self.where_conditions) > 0

    def needs_row_order(self, has_groupby: bool = False) -> bool:
        """
        Check if we need rowNumberInAllBlocks() for row order preservation.

        chDB may return rows in different order due to parallel processing.
        We need ORDER BY rowNumberInAllBlocks() when:
        - Not in performance mode
        - No explicit ORDER BY is specified
        - No GROUP BY aggregation (which has its own ordering)
        """
        from .config import is_performance_mode

        if is_performance_mode():
            return False
        return not self.has_orderby() and not has_groupby


def extract_clauses_from_ops(
    ops: List[LazyOp], quote_char: str = '"'
) -> ExtractedClauses:
    """
    Extract SQL clauses from a list of LazyOps.

    This is the unified replacement for the repeated pattern:
        for op in ops:
            if isinstance(op, LazyRelationalOp):
                if op.op_type == 'WHERE' and op.condition is not None:
                    ...
                elif op.op_type == 'ORDER BY' and op.fields:
                    ...
                elif op.op_type == 'LIMIT':
                    ...
                elif op.op_type == 'OFFSET':
                    ...

    Args:
        ops: List of LazyOps to process
        quote_char: Quote character for identifiers

    Returns:
        ExtractedClauses with all SQL components
    """
    result = ExtractedClauses()

    for op in ops:
        if isinstance(op, LazyColumnAssignment):
            if op.can_push_to_sql():
                bind_projection_item(result.select_fields, op.get_sql_expression())
            continue

        if not isinstance(op, LazyRelationalOp):
            continue

        if op.op_type == "WHERE" and op.condition is not None:
            result.where_conditions.append(op.condition)

        elif op.op_type == "ORDER BY" and op.fields:
            # A later ORDER BY sorts the rows an earlier one sorted: the
            # earlier keys break its ties (pandas semantics)
            result.orderby_kind = getattr(op, "kind", "quicksort")

            orderby_fields = []
            ascending_list = normalize_ascending(op.ascending, len(op.fields))
            for i, f in enumerate(op.fields):
                asc = ascending_list[i] if i < len(ascending_list) else True
                if isinstance(f, str):
                    orderby_fields.append((Field(f), asc))
                else:
                    orderby_fields.append((f, asc))
            result.orderby_fields = merge_orderby_fields(
                result.orderby_fields, orderby_fields
            )

        elif op.op_type in ("LIMIT", "OFFSET"):
            n = op.limit_value if op.op_type == "LIMIT" else op.offset_value
            if n is not None:
                result.offset_value, result.limit_value = compose_slice(
                    result.offset_value, result.limit_value, op.op_type, n
                )

        elif op.op_type == "SELECT":
            # Handle empty column selection (fields=[]) - return empty DataFrame
            if op.fields is not None and len(op.fields) == 0:
                result.select_fields = []  # Empty select
                result.empty_column_select = True
                continue

            if not op.fields:
                continue
            # SELECT with '*' (``assign()``) binds its other fields into the
            # current projection; an explicit SELECT re-projects it.
            if any(is_star_item(f) for f in op.fields):
                for f in op.fields:
                    if not is_star_item(f):
                        bind_projection_item(
                            result.select_fields,
                            Field(f) if isinstance(f, str) else f,
                        )
            else:
                # A selected name that is computed in this projection keeps
                # its expression.
                computed_by_alias = {
                    prev.alias: prev
                    for prev in result.select_fields
                    if getattr(prev, "alias", None)
                }

                new_select_fields = []
                for f in op.fields:
                    is_reference = isinstance(f, str) or (
                        isinstance(f, Field) and not f.alias
                    )
                    col_name = projection_name(f) if is_reference else None
                    if col_name in computed_by_alias:
                        new_select_fields.append(computed_by_alias[col_name])
                    elif isinstance(f, str):
                        new_select_fields.append(Field(f))
                    else:
                        new_select_fields.append(f)

                result.select_fields = new_select_fields
                result.explicit_column_selection = (
                    True  # Mark that explicit columns were selected
                )

    return result


class _SQLText(Expression):
    """Already-rendered SQL, e.g. an ORDER BY list inside OVER (...)."""

    def __init__(self, sql: str):
        super().__init__()
        self.sql = sql

    def to_sql(self, quote_char: str = '"', **kwargs) -> str:
        return self.sql


def layer_computed_columns(
    ops: List[LazyOp], quote_char: str = '"'
) -> Dict[str, Expression]:
    """
    Columns computed by one SQL layer before its GROUP BY, as expressions
    over the layer's input columns.

    A GROUP BY SELECT holds only keys and aggregates, so computed columns it
    reads must be inlined. Columns computed by an inner layer or an earlier
    segment are real input columns and are not expanded. The planner gives
    each name at most one definition per layer, so references between the
    layer's computed columns resolve to those definitions.
    """
    before_agg = []
    for op in ops:
        if isinstance(op, LazyGroupByAgg):
            break
        before_agg.append(op)
    definitions: Dict[str, Expression] = {}
    for f in extract_clauses_from_ops(before_agg, quote_char).select_fields:
        alias = getattr(f, "alias", None)
        if alias:
            expr = copy(f)
            expr.alias = None
            definitions[alias] = expr
    return {
        name: resolve_computed_references(expr, definitions, {name})
        for name, expr in definitions.items()
    }


_QUOTED_IDENTIFIER = re.compile(r'"((?:[^"]|"")*)"')


def _referenced_identifiers(expr: Any) -> Set[str]:
    """Every double-quoted identifier in ``expr``'s SQL (column references)."""
    try:
        sql = expr.to_sql(quote_char='"')
    except Exception:
        return set()
    return {m.replace('""', '"') for m in _QUOTED_IDENTIFIER.findall(sql)}


def _sql_type_of(expr: Expression, column_types: Dict[str, str]) -> Optional[str]:
    """
    ClickHouse type of ``expr`` over columns of ``column_types``, or None
    when a column it reads has no known type. A column's type is read
    directly; an expression's is asked of ClickHouse over the columns'
    default values, so no data is read.
    """
    if isinstance(expr, Field):
        return column_types.get(expr.name)
    names = _referenced_identifiers(expr)
    if not names or not names <= set(column_types):
        return None
    return _type_of_expression_sql(
        expr.to_sql(quote_char='"'),
        tuple(sorted((name, column_types[name]) for name in names)),
    )


@functools.lru_cache(maxsize=256)
def _type_of_expression_sql(expr_sql: str, typed_columns: Tuple[Tuple[str, str], ...]) -> Optional[str]:
    import chdb

    columns = ", ".join(
        "defaultValueOfTypeName('{}') AS {}".format(
            column_type.replace("\\", "\\\\").replace("'", "\\'"),
            format_identifier(name, '"'),
        )
        for name, column_type in typed_columns
    )
    try:
        result = chdb.query(f"SELECT toTypeName({expr_sql}) FROM (SELECT {columns})", "CSV")
    except Exception:
        return None
    return result.bytes().decode().strip().strip('"') or None


def null_if_any_missing(agg: Expression, col_expr: Expression) -> Expression:
    """
    ``agg``, or NULL for a group holding a NULL or NaN in ``col_expr``: a
    pandas reduction with ``skipna=False`` gives NaN there. Plain aggregates
    skip NULL, and min/max skip NaN too.
    """
    from .functions import AggregateFunction, Function

    missing = Function(
        'or', Function('isNull', col_expr), Function('notEquals', col_expr, col_expr)
    )
    has_missing = Function('greater', AggregateFunction('countIf', missing), Literal(0))
    return Function('if', has_missing, Literal(None), agg)


def build_groupby_select_fields(
    groupby_agg: LazyGroupByAgg,
    reserved_names: Optional[Set[str]] = None,
    all_columns: List[str] = None,
    computed_columns: Dict[str, Expression] = None,
    column_types: Optional[Dict[str, str]] = None,
) -> Tuple[List[Field], List[Expression], Dict[str, str]]:
    """
    Build GROUP BY and SELECT fields from a LazyGroupByAgg operation.

    Every named aggregate output is emitted under a temp alias: ClickHouse
    aliases are visible across the whole SELECT scope, so ``sum(v) AS v``
    would capture ``v`` in the WHERE, in other aggregate arguments or in a
    computed group key. The caller renames the temp aliases back with an
    outer projection. A temp alias never equals a name in
    ``reserved_names``, a column the aggregation references, or an output
    name.

    Pure function: does NOT mutate any argument.

    Args:
        groupby_agg: LazyGroupByAgg operation
        reserved_names: Column names the caller's WHERE / HAVING reference.
        all_columns: All column names (needed for count() to generate
            COUNT(col) per column)
        computed_columns: Dict mapping computed column names to their
            expressions (for expanding assign() columns in aggregations)
        column_types: ClickHouse types of the input columns, if known

    Returns:
        Tuple of (groupby_fields, select_fields, emitted_renames).
        ``emitted_renames`` maps ``temp_alias -> original_alias`` for
        every temp alias this layer's SELECT clause emits.
    """
    from .functions import AggregateFunction, Function

    emitted_renames: Dict[str, str] = {}
    computed_columns = computed_columns or {}
    column_types = column_types or {}

    def resolve_column(col_name: str) -> Expression:
        """Resolve column name - return expression if computed column, else Field."""
        if col_name in computed_columns:
            return computed_columns[col_name]
        return Field(col_name)

    min_count = groupby_agg.kwargs.get("min_count") or 0
    skipna = groupby_agg.kwargs.get("skipna", True)
    nunique_dropna = groupby_agg.kwargs.get("nunique_dropna", True)

    def with_min_count(func: str, col_expr: Expression) -> Expression:
        """
        sum() / prod() with pandas' min_count: a group with fewer than
        min_count values is NULL, otherwise the values' sum (0 without
        values) or product (1 without values). SQL's sum() of no values is
        NULL, and SQL has no product aggregate: the values are folded from 1.

        arrayFold needs ``acc * v`` to keep the accumulator's type. The seed
        is 1 in the type multiplication widens the values' type to (64-bit
        integers of their signedness, Float64), which ``* 1`` reaches from
        any narrower one. It is built from the type's default value, never
        from a value (inf * 0 is NaN). A Decimal's scale grows with every
        product, so a Decimal expression is multiplied as Float64; ClickHouse
        has no exact product aggregate (arrayProduct is Float64 for every
        type, and 0 for no values).
        """
        from .config import is_performance_mode

        if func == 'sum':
            expr = AggregateFunction('sum', col_expr)
            if min_count <= 0 and not is_performance_mode():
                expr = Function('ifNull', expr, Literal(0))
        else:
            value = col_expr
            if "Decimal" in (_sql_type_of(col_expr, column_types) or ""):
                value = Function('toFloat64', col_expr)
            one = Function(
                'multiply',
                Function(
                    'ifNull',
                    Function(
                        'plus',
                        Function(
                            'multiply',
                            Function('defaultValueOfArgumentType', value),
                            Literal(0),
                        ),
                        Literal(1),
                    ),
                    Literal(1),
                ),
                Literal(1),
            )
            expr = Function(
                'arrayFold',
                _SQLText('(acc, v) -> acc * v'),
                AggregateFunction('groupArray', value),
                one,
            )
        if min_count > 0:
            enough = Function(
                'greaterOrEquals',
                AggregateFunction('count', col_expr),
                Literal(min_count),
            )
            expr = Function('if', enough, expr, Literal(None))
        return expr

    def create_agg_expr(func: str, col_expr: Expression) -> Expression:
        """Create aggregation expression (first/last in row order, see ``aggregate``)."""
        from .functions import aggregate

        if func in ('first', 'last'):
            return aggregate(func, col_expr)
        elif func == 'size':
            # size() counts ALL rows including NULL
            return AggregateFunction('count', Star())
        elif func in ('sum', 'prod'):
            expr = with_min_count(func, col_expr)
        elif func == 'nunique' and not nunique_dropna:
            # dropna=False: a missing value (NULL, or NaN, which isn't equal
            # to itself) counts as one more distinct value
            present = Function('ifNull', Function('equals', col_expr, col_expr), Literal(0))
            missing = Function('or', Function('isNull', col_expr), Function('not', present))
            expr = Function(
                'toInt64',
                Function(
                    'plus',
                    AggregateFunction('uniqExactIf', col_expr, present),
                    Function('greater', AggregateFunction('countIf', missing), Literal(0)),
                ),
            )
        else:
            expr = AggregateFunction(map_agg_func(func), col_expr)
        if skipna or func not in SKIPNA_AGG_FUNCS:
            return expr
        return null_if_any_missing(expr, col_expr)

    # Group keys, expanded when computed, with their result columns
    keys = [
        (resolve_column(col), column, col in computed_columns)
        for col, column in zip(groupby_agg.groupby_cols, groupby_agg.key_columns())
    ]

    outputs = groupby_agg.aggregate_outputs(all_columns)
    if groupby_agg.expr_agg:
        agg_exprs = [
            resolve_computed_references(expr, computed_columns).with_attrs(alias=None)
            for expr in groupby_agg.expr_agg.values()
        ]
    else:
        agg_exprs = [
            create_agg_expr(func, None if col is None else resolve_column(col))
            for _, func, col in outputs
        ]
    taken = (
        set(reserved_names or ())
        | {name for name, _, _ in outputs}
        | {column for _, column, _ in keys}
    )
    for expr in [expr for expr, _, _ in keys] + agg_exprs:
        taken |= _referenced_identifiers(expr)

    def temp_alias_for(stem: str, name: str) -> str:
        temp_alias = unique_name(f"__{stem}_{name}__", taken)
        emitted_renames[temp_alias] = name
        return temp_alias

    # A computed key, and a key under a hidden result column (an aggregate
    # output takes its name), are also emitted under a temp alias: an alias
    # equal to an input column, as in ``upper(k) AS k`` or
    # ``g AS __key_g__`` next to ``sum(__key_g__)``, would make the
    # aggregation's references to that column resolve to the alias.
    groupby_fields = []
    for expr, column, computed in keys:
        if computed or column != expr.name:
            expr = expr.as_(temp_alias_for("key", column))
        groupby_fields.append(expr)

    select_fields = list(groupby_fields)
    for (name, _, _), agg_expr in zip(outputs, agg_exprs):
        agg_expr.alias = temp_alias_for("agg", name)
        select_fields.append(agg_expr)

    if (
        not groupby_agg.named_agg
        and not isinstance(groupby_agg.agg_dict, dict)
        and groupby_agg.agg_func == "count"
        and not all_columns
    ):
        # Without known columns count() falls back to COUNT(*)
        select_fields.append(AggregateFunction("count", Star()))

    return groupby_fields, select_fields, emitted_renames


# Base name of the hidden column a labelled file source's row positions
# are read into; a source column of that name gets a numbered variant.
ROW_LABEL_BASE = "__row_label__"

# Base name of the hidden columns a SQL JOIN reads each side's row
# positions into, to order the joined rows as pandas merge does.
JOIN_POSITION_BASE = "__join_pos__"

# Ops after which the rows are not a contiguous run of the source in
# source order, so pandas' labels are their source positions.
_ROW_SELECTING_OPS = ("WHERE", "ORDER BY")


def _plan_ops(plan) -> List[LazyOp]:
    return [op for layer in (plan.layers or [plan.sql_ops]) for op in layer]


def _plan_keeps_source_rows(plan, ds) -> bool:
    """
    Whether the plan's result rows are source rows other than a
    contiguous run of the source: rows filtered, sorted or deduplicated,
    not aggregated. pandas labels such rows by their source positions.
    """
    if _plan_aggregates(plan):
        return False
    return any(
        isinstance(op, LazyDistinct)
        or (isinstance(op, LazyRelationalOp) and op.op_type in _ROW_SELECTING_OPS)
        for op in _plan_ops(plan)
    )


def _plan_aggregates(plan) -> bool:
    """Whether the plan's result rows are groups rather than source rows."""
    return plan.groupby_agg is not None or any(
        isinstance(op, LazyGroupByAgg) for op in _plan_ops(plan)
    )


def _plan_row_offset(plan) -> int:
    """
    Position of the first row of a plan that only offsets and limits the
    source rows: the sum of the OFFSETs its layers' SQL applies, each to
    the rows of the layer below (a LIMIT only trims the end).
    """
    return sum(
        extract_clauses_from_ops(layer).offset_value or 0
        for layer in (plan.layers or [plan.sql_ops])
    )



def _plan_sorts(plan) -> bool:
    """Whether the plan sorts its rows."""
    return any(
        isinstance(op, LazyRelationalOp) and op.op_type == "ORDER BY"
        for op in _plan_ops(plan)
    )


_INTEGER_TYPE = re.compile(r"(U?)Int(8|16|32|64)")


def _outer_key_cast(left_type: str, right_type: str) -> Optional[str]:
    """
    The function that gives two JOIN key columns of these ClickHouse types
    a common type, so ``if()`` can pick between them: "" when they have one,
    ``toInt128`` for integers that only a wider type holds both of (Int64
    and UInt64), None for other types (``if()`` over them is a Variant,
    which ORDER BY rejects).
    """
    types = []
    for ch_type in (left_type, right_type):
        ch_type = ch_type.strip()
        for wrapper in ("LowCardinality(", "Nullable("):
            if ch_type.startswith(wrapper) and ch_type.endswith(")"):
                ch_type = ch_type[len(wrapper) : -1]
        types.append(ch_type)
    if types[0] == types[1] or all(t.startswith("Float") for t in types):
        return ""
    ints = [_INTEGER_TYPE.fullmatch(t) for t in types]
    if not all(ints):
        return None
    if ints[0].group(1) == ints[1].group(1):
        return ""
    signed, unsigned = sorted(ints, key=lambda m: bool(m.group(1)))
    # ClickHouse widens to a signed type twice the unsigned one's size
    if max(int(signed.group(2)), 2 * int(unsigned.group(2))) <= 64:
        return ""
    return "toInt128"


@dataclass
class JoinPositions:
    """
    Each side of a SQL JOIN read with its row positions, and the ORDER BY
    that puts the joined rows in pandas merge order
    (``SQLExecutionEngine._join_positions``).
    """

    # Hidden position column of the left source, then of each JOIN operand
    columns: List[str]
    # The FROM source, then each JOIN source, reading it with that column
    sources: List[str]
    # ORDER BY terms
    order: List[str]
    # Settings the query reading the sources needs at its top level
    settings: List[str]


@dataclass
class SQLBuildResult:
    """
    Result of SQL building from a QueryPlan.

    Encapsulates both the SQL string and metadata needed for post-processing
    (like index setting for GroupBy).
    """

    sql: str
    groupby_agg: Optional[LazyGroupByAgg] = None
    # True when ``sql`` already carries the DataStore's format settings; a
    # second SETTINGS clause is only accepted at the top level, so callers
    # must not append another one.
    has_settings: bool = False
    # Column of the result holding the rows' source positions: the caller
    # makes it the index (see SQLExecutionEngine.build_sql_from_plan).
    row_label_column: Optional[str] = None
    # Whether the SQL sorts the rows; otherwise they come in source order.
    rows_sorted: bool = False
    # Source position of the first result row, for a result that is a
    # contiguous run of a labelled source's rows (labels count from it).
    row_label_start: int = 0
    # Hidden column the SQL reads the source's row positions into, if any
    position_column: Optional[str] = None


@dataclass
class LayerBuildResult:
    """
    Result of building SQL for a single subquery layer.

    Returned by :meth:`SQLExecutionEngine._build_layer`. The ``renames_introduced``
    map records temp aliases used inside this layer (``temp_alias ->
    original_name``). The layer's own outer projection renames them back, so
    its output columns always carry the user-visible names.
    """

    sql: str
    renames_introduced: Dict[str, str] = field(default_factory=dict)


class SQLExecutionEngine:
    """
    Engine for building and executing SQL from lazy operations.

    This class encapsulates the complex SQL building logic that was previously
    duplicated in _execute() and _build_execution_sql() methods.
    """

    def __init__(
        self,
        datastore: "DataStore",
        row_labels: bool = False,
        quote_char: Optional[str] = None,
    ):
        self.ds = datastore
        # The quote character of identifiers in the SQL built (to_sql() may
        # ask for another one than the DataStore's)
        self.quote_char = quote_char or datastore.quote_char
        self._logger = get_logger()
        # The LazyDistinct of the layer being built and the columns entering
        # it, when known (see _build_layer)
        self._layer_distinct = None
        self._layer_columns = None
        # An execution build: the result rows get their source positions
        # as labels where the source has them (see build_sql_from_plan).
        self.row_labels = row_labels
        # Hidden column the source is read with its row positions into
        self.position_column: Optional[str] = None
        # Read a file source with its rows in file order
        self.ordered_read = False
        # The sides of the SQL JOINs read with their row positions, when the
        # SQL orders the joined rows by them (see _join_positions)
        self.join_positions: Optional[JoinPositions] = None
        # The source's columns, while build_sql_from_plan runs
        self._build_schema: Dict[str, str] = {}
        # The SQL reads a DataFrame (Python(__df__)), whose rows' positions
        # are its virtual _row_id column
        self.reads_dataframe = False

    def is_python_table_function(self) -> bool:
        """Check if the data source is a Python() table function.

        Python() table function requires special handling for row order preservation:
        - rowNumberInAllBlocks() is non-deterministic with Python() table function
        - _row_id is a built-in deterministic virtual column in chDB v4.0.0b5+
        """
        from .table_functions import PythonTableFunction

        return isinstance(self.ds._table_function, PythonTableFunction)

    def get_row_number_expr(self) -> str:
        """SQL for a row's position in the source of the SQL being built."""
        return row_position_sql()

    def _row_order_alias(self) -> str:
        """Alias for the injected row number, distinct from user columns."""
        getter = getattr(self.ds, "_get_all_column_names", None)
        taken = set(getter() or []) if getter is not None else set()
        return unique_name("__orig_row_num__", taken)

    def source_preserves_row_order(self) -> bool:
        """
        Check if the data source inherently preserves row order.

        This is used to skip adding ORDER BY rowNumberInAllBlocks() when the source
        already guarantees row order (e.g., Parquet files with preserve_order setting).

        For Python() table function, _row_id is still used but via connection.query_df,
        so we return False here to maintain existing behavior.

        Returns:
            True if the source preserves row order without explicit ORDER BY
        """
        # Python() table function uses _row_id via connection.query_df
        if self.is_python_table_function():
            return False

        # The labelled source reads the file in order
        if self.position_column is not None:
            return True

        # Check if table function supports row order preservation
        if self.ds._table_function:
            return self.ds._table_function.preserves_row_order(self.ds._format_settings)

        return False

    def get_table_source(self) -> str:
        """Get the SQL table source (table function or table name)."""
        if self.position_column is not None:
            return self.ds._table_function.row_position_source(
                self.position_column, self.quote_char
            )
        if self.ordered_read:
            return self.ds._table_function.ordered_source(self.quote_char)
        if self.ds._table_function:
            return self.ds._table_function.to_sql()
        elif self.ds.table_name:
            return format_identifier(self.ds.table_name, self.quote_char)
        return ""

    def _build_limit_by_clause(self) -> Optional[str]:
        """Build LIMIT 1 BY clause for drop_duplicates(subset=...).

        Returns the clause string (e.g. 'LIMIT 1 BY "a", "b"') or None.
        """
        subset = self._distinct_subset()
        if not subset:
            return None
        limit_by_cols = ", ".join(format_identifier(c, self.quote_char) for c in subset)
        return f"LIMIT 1 BY {limit_by_cols}"

    def _build_layer(self, layer_ops: List[LazyOp], **kwargs) -> "LayerBuildResult":
        """
        Build SQL for one layer (see ``_build_layer_sql``), deduplicating its
        rows when it holds a ``LazyDistinct``: ``SELECT DISTINCT`` for all
        columns, ``LIMIT 1 BY`` a subset. The planner places the op so the
        layer's other clauses run in SQL's order around it.
        """
        distinct = next((op for op in layer_ops if isinstance(op, LazyDistinct)), None)
        outer = self._layer_distinct, self._layer_columns
        self._layer_distinct = distinct
        # A deduplicating layer only filters, sorts and limits its input
        self._layer_columns = kwargs.get("input_columns")
        try:
            return self._build_layer_sql(layer_ops, **kwargs)
        finally:
            self._layer_distinct, self._layer_columns = outer

    def _distinct_all(self) -> bool:
        """Whether the layer being built drops duplicate rows over all columns."""
        return self._layer_distinct is not None and self._distinct_subset() is None

    def _distinct_subset(self) -> Optional[List[str]]:
        """Columns the layer being built drops duplicate rows by, if a subset."""
        if self._layer_distinct is None or self._layer_distinct.subset is None:
            return None
        subset = self._layer_distinct.subset
        return [subset] if isinstance(subset, str) else list(subset)

    @staticmethod
    def _split_wheres_by_case_when_position(
        layer_ops: List[LazyOp],
    ) -> Tuple[List[Any], List[Any]]:
        """
        Split WHERE conditions in a layer by the position of its first
        LazyWhere/LazyMask: WHEREs before it filter the source rows, WHEREs
        after it read the replaced values.

        Returns:
            (pre_case_conditions, post_case_conditions)
        """
        pre_case: List[Any] = []
        post_case: List[Any] = []
        seen_case = False
        for op in layer_ops:
            if isinstance(op, (LazyWhere, LazyMask)):
                seen_case = True
            elif (
                isinstance(op, LazyRelationalOp)
                and op.op_type == "WHERE"
                and op.condition is not None
            ):
                (post_case if seen_case else pre_case).append(op.condition)
        return pre_case, post_case

    def _build_layer_sql(
        self,
        layer_ops: List[LazyOp],
        *,
        from_source: Optional[str] = None,
        is_first_layer: bool,
        schema: Optional[Dict[str, str]] = None,
        sql_select_fields: Optional[List[Expression]] = None,
        has_column_assignments: bool = False,
        preserved_orderby: Optional[List[Tuple[Any, bool]]] = None,
        preserved_orderby_kind: Optional[str] = None,
        star_except: Optional[List[str]] = None,
        group_position: Optional[str] = None,
        expose_group_position: bool = False,
        input_position: Optional[Expression] = None,
        orderby_tiebreak: Optional[List[Tuple[Any, bool]]] = None,
        keep_hidden_keys: bool = True,
        input_columns: Optional[List[str]] = None,
        passthrough_columns: Optional[List[str]] = None,
    ) -> "LayerBuildResult":
        """
        Build SQL for a single nested-subquery layer (unified entry point).

        This is the *only* per-layer SQL builder. It handles every kind of
        op a layer can contain and is parameterised by ``from_source`` /
        ``is_first_layer`` so the same function works for:

        - the innermost layer reading from a table function / table name,
        - subsequent wrapper layers reading ``(inner_sql) AS __subqN__``,
        - layers reading from a Python() DataFrame source (``__df__``).

        Op-type dispatch (all ops are kept in their natural position in
        ``layer_ops``):

        - LazyRelationalOp -> WHERE / ORDER BY / LIMIT / OFFSET / SELECT
        - LazyColumnAssignment (pushable) -> additional SELECT expression
        - LazyGroupByAgg -> GROUP BY + aggregations; WHEREs in this layer
          are split by position (before -> WHERE clause, after -> HAVING).
          Temp aggregate aliases are renamed back by an outer projection
          (``_wrap_agg_temp_aliases``), so the layer's output always uses
          the user-visible column names.
        - LazyWhere / LazyMask -> CASE WHEN over every column with temp
          aliases.

        Args:
            layer_ops: Ops in this layer (relational + special).
            from_source: Explicit FROM source SQL fragment. ``None`` means
                "this is the source layer, derive FROM from self.ds" (only
                valid when ``is_first_layer`` is True).
            is_first_layer: True for the innermost layer (gets row-order
                preservation, JOINs, DISTINCT). False for wrapper layers.
            schema: Column schema for type-aware CASE WHEN.
            sql_select_fields: Pre-computed SELECT exprs from the caller
                (column assignments etc.). Only used for the first layer.
            has_column_assignments: Pass-through flag for first-layer
                ``SELECT *, computed_col`` semantics.
            preserved_orderby: ORDER BY from a previous layer to keep when
                this layer has no explicit ORDER BY (wrapper layers only).
            preserved_orderby_kind: Sort kind for stable sort detection.
            star_except: Inherited columns a ``*`` of this layer leaves out
                (wrapper layers only).
            group_position: Name of the aggregation's group position: the
                rank of each group in the aggregation's row order (by key
                when ``sort=True``, by first appearance in the input when
                ``sort=False``).
            expose_group_position: Whether the layer outputs the group
                position, so outer layers can keep the aggregation's order.
            input_position: Position of each input row in the input's order;
                the first appearance of a group is its smallest position.
            orderby_tiebreak: Sort keys appended to this layer's ORDER BY so
                ties keep the input's order (a stable sort).
            keep_hidden_keys: Whether the aggregation outputs its hidden key
                columns (``LazyGroupByAgg.hidden_key_columns``), which only
                execution reads to build the group index.
            input_columns: Columns the layer reads, in order, if known. The
                CASE WHEN of a where/mask and an aggregation over every
                column cover the columns entering that op.
            passthrough_columns: Input columns a where/mask leaves as they
                are: the index keys of an aggregation result, which pandas
                does not mask, and hidden columns.

        Returns:
            LayerBuildResult containing the SQL text and every temp alias
            this layer used internally (``temp_alias -> original_alias``).
        """
        schema = schema or {}
        sql_select_fields = sql_select_fields or []

        groupby_agg_op, where_ops = self._extract_special_ops_from_layer(layer_ops)
        clauses = extract_clauses_from_ops(layer_ops, self.quote_char)
        if orderby_tiebreak and clauses.orderby_fields:
            clauses.orderby_fields = list(clauses.orderby_fields) + list(
                orderby_tiebreak
            )
            clauses.orderby_kind = None

        # 1) An aggregation is the last op of its layer, so every WHERE of
        # the layer filters the aggregation's input rows.
        having_conditions: List[Any] = []
        agg_outer_clauses: Optional[ExtractedClauses] = None
        if groupby_agg_op is not None:
            # pandas default ``dropna=True`` excludes NULL group keys; SQL
            # ``GROUP BY`` would group them. Emit ``col IS NOT NULL``
            # filters as pre-agg WHEREs unless the user opted out via
            # ``dropna=False`` or the global performance mode.
            from .config import is_performance_mode as _is_perf_mode

            if (
                not _is_perf_mode()
                and getattr(groupby_agg_op, "dropna", True)
                and groupby_agg_op.groupby_cols
            ):
                clauses.where_conditions = clauses.where_conditions + [
                    Field(col).notnull() for col in groupby_agg_op.groupby_cols
                ]

        # 2) Build SELECT / GROUP BY / WHERE CASE-WHEN tooling.
        select_fields_for_sql: List[Expression] = sql_select_fields
        groupby_fields_for_sql: List[Expression] = (
            self.ds._groupby_fields if is_first_layer else []
        )
        where_needs_subquery = False
        where_needs_temp_alias = False
        where_temp_alias_columns: List[Tuple[str, str]] = []

        if where_ops:
            # LazyWhere/LazyMask CASE WHEN: emit a temp-alias SELECT over
            # every column then rename back on the outer wrapper.
            all_columns = self._columns_entering(
                layer_ops, input_columns, (LazyWhere, LazyMask)
            )
            if all_columns is None:
                all_columns = (
                    self.ds._get_all_column_names() if is_first_layer else []
                )
            if not all_columns and not is_first_layer:
                # Wrapper-layer CASE WHEN falls back to schema-driven cols if
                # the source-bound helper has no schema (rare path).
                all_columns = list(schema.keys())
            if all_columns:
                where_needs_temp_alias = True
                # Index keys and hidden columns pass through unmasked; the
                # last layer leaves the hidden ones out
                passthrough = [
                    c for c in passthrough_columns or [] if c not in (star_except or [])
                ]
                select_fields_for_sql = []
                # An alias equal to any column would be read in its place
                taken = set(all_columns) | set(passthrough_columns or ())
                for col in list(all_columns) + [
                    c for c in passthrough_columns or [] if c not in all_columns
                ]:
                    if col in (passthrough_columns or []):
                        if col in passthrough:
                            where_temp_alias_columns.append((col, col))
                        select_fields_for_sql.append(Field(col))
                        continue
                    temp_alias = unique_name(f"__tmp_{col}__", taken)
                    where_temp_alias_columns.append((temp_alias, col))
                    select_fields_for_sql.append(
                        CaseWhenExpr(
                            col,
                            where_ops,
                            self.quote_char,
                            schema.get(col, "Unknown"),
                            alias=temp_alias,
                        )
                    )
                if clauses.where_conditions:
                    where_needs_subquery = True

        if groupby_agg_op is not None:
            # Determine target columns for aggregation: none for SQL
            # expression aggregates, which name their own outputs; the columns
            # the aggregation reads when the layer's input is known; otherwise
            # (priority) explicit SELECT in clauses > caller-supplied select
            # fields > agg spec > source schema.
            if groupby_agg_op.expr_agg:
                all_cols = []
            else:
                all_cols = self._columns_entering(
                    layer_ops, input_columns, LazyGroupByAgg
                )
            if all_cols is None:
                if clauses.select_fields:
                    all_cols = self._infer_column_names(clauses.select_fields)
                elif sql_select_fields:
                    all_cols = self._infer_column_names(sql_select_fields)
                elif (
                    groupby_agg_op.agg_dict is not None
                    and isinstance(groupby_agg_op.agg_dict, dict)
                ):
                    all_cols = list(groupby_agg_op.agg_dict.keys())
                elif groupby_agg_op.selected_columns:
                    all_cols = list(groupby_agg_op.selected_columns)
                else:
                    all_cols = (
                        self.ds._get_all_column_names()
                        if hasattr(self.ds, "_get_all_column_names")
                        else None
                    ) or []

            computed_cols = layer_computed_columns(layer_ops, self.quote_char)
            # The pre-aggregation WHERE filters the layer's input rows, where
            # its computed columns don't exist (the GROUP BY SELECT holds only
            # keys and aggregates), so they are inlined as in the aggregates.
            clauses.where_conditions = [
                resolve_computed_references(cond, computed_cols)
                for cond in clauses.where_conditions
            ]
            reserved_names = set(all_cols)
            scope_conditions = list(clauses.where_conditions)
            if is_first_layer and self.ds._having_condition is not None:
                scope_conditions = scope_conditions + [self.ds._having_condition]
            for cond in scope_conditions:
                reserved_names |= _referenced_identifiers(cond)
            (
                groupby_fields_for_sql,
                select_fields_for_sql,
                emitted_renames,
            ) = build_groupby_select_fields(
                groupby_agg_op,
                reserved_names=reserved_names,
                all_columns=all_cols,
                computed_columns=computed_cols,
                column_types=schema,
            )

            from .functions import AggregateFunction, Function, WindowFunction

            key_columns = groupby_agg_op.key_columns()
            # Inside the GROUP BY query a renamed key has its temp alias; the
            # renaming projection reads that name too, also for a key it
            # leaves out
            inner_name = {visible: temp for temp, visible in emitted_renames.items()}
            inner_key_order = [
                (Field(inner_name.get(col, col)), True) for col in key_columns
            ]
            if group_position is not None:
                if groupby_agg_op.sort:
                    position_expr = WindowFunction(
                        "row_number", alias=group_position
                    ).over(
                        order_by=[
                            _SQLText(
                                build_orderby_clause(inner_key_order, self.quote_char)
                            )
                        ]
                    )
                else:
                    position_expr = AggregateFunction(
                        "min",
                        input_position
                        if input_position is not None
                        else RowPosition(),
                        alias=group_position,
                    )
                select_fields_for_sql = select_fields_for_sql + [position_expr]
            if not clauses.orderby_fields:
                if groupby_agg_op.sort:
                    clauses.orderby_fields = inner_key_order
                elif group_position is not None:
                    clauses.orderby_fields = [(Field(group_position), True)]
            # GROUP BY reshapes rows; inner-layer ORDER BY no longer applies.
            preserved_orderby = None
            preserved_orderby_kind = None

            # A key whose name an output takes is dropped with as_index=False,
            # and from results read outside execution
            dropped_keys = (
                set()
                if groupby_agg_op.as_index and keep_hidden_keys
                else set(groupby_agg_op.hidden_key_columns())
            )
            # ORDER BY / LIMIT / OFFSET bind to user-visible names, so they
            # move to the outer projection that renames the temp aliases.
            if emitted_renames or group_position is not None:
                agg_outer_clauses = ExtractedClauses(
                    orderby_fields=clauses.orderby_fields,
                    orderby_kind=clauses.orderby_kind,
                    limit_value=clauses.limit_value,
                    offset_value=clauses.offset_value,
                )
                clauses.orderby_fields = []
                clauses.limit_value = None
                clauses.offset_value = None

        # 3) Render SQL. Two render modes:
        # - Source-bound first layer (``from_source is None`` and
        #   ``is_first_layer=True``): full source-bound complexity (JOINs,
        #   row-order subquery, CASE WHEN subquery, DISTINCT) via
        #   ``_render_first_layer_sql``.
        # - Explicit ``from_source`` (wrapper layer OR DataFrame ``__df__``
        #   source): simple wrap over the given source via
        #   ``_render_wrapper_layer_sql``. When this is the first layer of
        #   the DataFrame path, ``add_row_order_fallback`` ensures
        #   ``ORDER BY _row_id`` is added for deterministic ordering.
        if from_source is None:
            assert is_first_layer, "non-first layer must supply from_source"
            sql = self._render_first_layer_sql(
                clauses,
                select_fields_for_sql,
                groupby_fields_for_sql,
                having_conditions,
                where_ops,
                where_needs_subquery,
                where_needs_temp_alias,
                where_temp_alias_columns,
                groupby_agg_op,
                has_column_assignments,
            )
        else:
            # Wrapper / DataFrame layer: surface column assignments and
            # explicit column selections from extract_clauses_from_ops so
            # SELECT emits ``SELECT *, expr AS alias`` (or explicit cols).
            wrapper_select_fields = select_fields_for_sql
            include_star = has_column_assignments
            if (
                not wrapper_select_fields
                and clauses.select_fields
                and groupby_agg_op is None
                and not where_ops
            ):
                wrapper_select_fields = clauses.select_fields
                # When explicit_column_selection is set we want SELECT col1, col2;
                # otherwise these are pure column assignments and we need
                # ``SELECT *, expr AS alias`` to preserve inherited columns.
                include_star = not clauses.explicit_column_selection
            if groupby_agg_op is not None or where_needs_temp_alias:
                # ``SELECT *`` is invalid alongside GROUP BY and would
                # double-emit columns when CASE-WHEN temp aliases already
                # cover every source column. The fully enumerated
                # select_fields_for_sql already includes group keys /
                # aggregations / temp aliases.
                include_star = False
            post_case_conditions: List[Any] = []
            if where_needs_temp_alias and groupby_agg_op is None:
                clauses.where_conditions, post_case_conditions = (
                    self._split_wheres_by_case_when_position(layer_ops)
                )
            sql = self._render_wrapper_layer_sql(
                from_source,
                clauses,
                wrapper_select_fields,
                groupby_fields_for_sql,
                having_conditions,
                preserved_orderby,
                preserved_orderby_kind,
                add_row_order_fallback=is_first_layer and groupby_agg_op is None,
                include_star=include_star,
                where_temp_alias_columns=(
                    where_temp_alias_columns if where_needs_temp_alias else None
                ),
                post_case_conditions=post_case_conditions,
                star_except=star_except,
            )

        if agg_outer_clauses is not None:
            sql = self._wrap_agg_temp_aliases(
                sql,
                select_fields_for_sql,
                emitted_renames,
                agg_outer_clauses,
                hidden=dropped_keys
                | (
                    {group_position}
                    if group_position is not None and not expose_group_position
                    else set()
                ),
            )

        # Temp aliases this layer used internally. Empty when the layer has
        # no LazyGroupByAgg.
        introduced: Dict[str, str] = {}
        if groupby_agg_op is not None:
            introduced.update(emitted_renames)
        return LayerBuildResult(sql=sql, renames_introduced=introduced)

    def _wrap_agg_temp_aliases(
        self,
        inner_sql: str,
        select_fields: List[Expression],
        temp_to_visible: Dict[str, str],
        outer_clauses: ExtractedClauses,
        hidden: Set[str] = frozenset(),
    ) -> str:
        """
        Project an aggregation layer's temp aliases back to their visible names.

        ClickHouse aliases are visible across the whole SELECT scope, so
        ``sum(price) AS price`` would capture ``price`` in the pre-aggregation
        WHERE or in other aggregate arguments. The aggregation therefore emits
        ``AS __agg_price__`` and this projection restores ``price`` in SQL,
        so execution, ``to_sql()``, explain and server-side writeback all see
        the same columns. ``hidden`` outputs are left out of the projection;
        the ORDER BY may still read them.
        """
        qc = self.quote_char
        projection = []
        for f in select_fields:
            name = getattr(f, "alias", None) or getattr(f, "name", None)
            if not name:
                raise ValueError(
                    f"Cannot project unnamed aggregation output: {f!r}"
                )
            name = name.strip(qc)
            visible = temp_to_visible.get(name)
            if name in hidden or visible in hidden:
                continue
            if visible is None:
                projection.append(format_identifier(name, qc))
            else:
                projection.append(
                    f"{format_identifier(name, qc)} AS {format_identifier(visible, qc)}"
                )

        parts = [
            f"SELECT {', '.join(projection)}",
            f"FROM ({inner_sql}) AS __rename_subq__",
        ]
        if outer_clauses.orderby_fields:
            # Aggregated rows have no source positions
            with row_position_scope(DEFAULT_ROW_POSITION):
                orderby_sql = build_orderby_clause(
                    outer_clauses.orderby_fields,
                    qc,
                    stable=is_stable_sort(outer_clauses.orderby_kind),
                )
            parts.append(f"ORDER BY {orderby_sql}")
        if outer_clauses.limit_value is not None:
            parts.append(f"LIMIT {outer_clauses.limit_value}")
        if outer_clauses.offset_value is not None:
            parts.append(f"OFFSET {outer_clauses.offset_value}")
        return " ".join(parts)

    def _infer_column_names(
        self, fields: List[Expression]
    ) -> List[str]:
        """Best-effort extraction of column names from a SELECT field list."""
        cols: List[str] = []
        for f in fields:
            if isinstance(f, Field):
                cols.append(f.name)
            elif hasattr(f, "alias") and f.alias:
                cols.append(f.alias)
            else:
                cols.append(str(f))
        return cols

    def _render_first_layer_sql(
        self,
        clauses: ExtractedClauses,
        select_fields: List[Expression],
        groupby_fields: List[Expression],
        having_conditions: List[Any],
        where_ops: List[Any],
        where_needs_subquery: bool,
        where_needs_temp_alias: bool,
        where_temp_alias_columns: List[Tuple[str, str]],
        groupby_agg_op: Optional[LazyGroupByAgg],
        has_column_assignments: bool,
    ) -> str:
        """
        Emit SQL for the innermost layer (bound to the table source).

        Routes to one of three subquery wrappers if needed:
        - ``build_sql_with_case_when_subquery``: WHERE under CASE WHEN
        - ``_build_temp_alias_query``: CASE WHEN with row-order capture
        - ``build_sql_with_row_order_subquery``: row order with WHERE

        Otherwise falls through to ``assemble_sql`` which handles JOINs,
        DISTINCT, HAVING, stable-sort subqueries and the standard clause
        layout.
        """
        self.join_positions = None
        needs_row_order = (
            clauses.needs_row_order(has_groupby=groupby_agg_op is not None)
            and not self.source_preserves_row_order()
        )

        # Post-aggregation WHEREs become HAVING. Combine the planner-derived
        # ``having_conditions`` list with any existing ``self.ds._having_condition``
        # via boolean AND so user-level ``ds.having(...)`` still composes.
        effective_having = self.ds._having_condition
        if having_conditions:
            combined_having = having_conditions[0]
            for cond in having_conditions[1:]:
                combined_having = combined_having & cond
            effective_having = (
                combined_having
                if effective_having is None
                else (effective_having & combined_having)
            )

        if where_needs_subquery:
            return self.build_sql_with_case_when_subquery(
                clauses, select_fields, where_temp_alias_columns
            )
        if where_needs_temp_alias and where_temp_alias_columns:
            return self._build_temp_alias_query(
                clauses, select_fields, where_temp_alias_columns, needs_row_order
            )
        if needs_row_order and clauses.where_conditions and not self.ds._joins:
            return self.build_sql_with_row_order_subquery(
                clauses,
                select_fields,
                groupby_fields,
                include_star=has_column_assignments,
            )

        effective_orderby = clauses.orderby_fields
        if not clauses.orderby_fields and (
            (needs_row_order and (clauses.where_conditions or self.ds._joins))
            or (
                not groupby_fields
                and any(window_reads_row_number(f) for f in select_fields)
            )
        ):
            effective_orderby = [("__rowNumberInAllBlocks__", True)]

        # Row-wise JOIN results take pandas merge order, unless sorted
        if (
            self.ds._joins
            and not clauses.orderby_fields
            and not groupby_fields
            and groupby_agg_op is None
            and effective_having is None
            and not self._distinct_all()
            and not self._distinct_subset()
            and not any(window_reads_row_number(f) for f in select_fields)
        ):
            self.join_positions = self._join_positions()
            if self.join_positions is not None:
                effective_orderby = []

        # When DISTINCT is active, don't use include_star because it would
        # expand * to all source columns (defeating column selection +
        # DISTINCT). Column assignments are already in select_fields.
        use_include_star = None if self._distinct_all() else has_column_assignments

        return self.assemble_sql(
            select_fields,
            clauses.where_conditions,
            effective_orderby,
            clauses.limit_value,
            clauses.offset_value,
            joins=self.ds._joins,
            distinct=self._distinct_all(),
            groupby_fields=groupby_fields,
            having_condition=effective_having,
            include_star=use_include_star,
            join_positions=self.join_positions,
        )

    def _render_wrapper_layer_sql(
        self,
        from_source: str,
        clauses: ExtractedClauses,
        select_fields: List[Expression],
        groupby_fields: List[Expression],
        having_conditions: List[Any],
        preserved_orderby: Optional[List[Tuple[Any, bool]]],
        preserved_orderby_kind: Optional[str],
        add_row_order_fallback: bool = False,
        include_star: bool = False,
        where_temp_alias_columns: Optional[List[Tuple[str, str]]] = None,
        post_case_conditions: Optional[List[Any]] = None,
        star_except: Optional[List[str]] = None,
    ) -> str:
        """
        Emit SQL for a layer that reads from an explicit FROM source:
        ``SELECT ... FROM {from_source} [WHERE] [GROUP BY] [HAVING]
        [ORDER BY] [LIMIT] [OFFSET]``.

        Used for both wrapper layers (``(inner_sql) AS __subqN__``) and the
        DataFrame execution path (``__df__``). No source-level JOINs,
        DISTINCT or row-order subqueries here - those are exclusive to the
        table-bound first layer (``_render_first_layer_sql``).

        ``preserved_orderby`` propagates the previous layer's ORDER BY
        through filter-only wrappers so
        ``df.sort_values(...).head(10)[df.col > X]`` keeps its sort order.

        ``add_row_order_fallback`` enables ``ORDER BY _row_id`` when the
        layer has no other ORDER BY but still needs deterministic ordering.
        Used for the Python() DataFrame first layer where ``_row_id`` is the
        built-in virtual column carrying source row order.

        ``include_star`` enables ``SELECT *, expr AS alias`` style for
        column-assignment scenarios where we want to keep all inherited
        columns plus add the computed ones.

        ``where_temp_alias_columns`` (list of ``(temp_alias, orig_name)``)
        opts in to LazyWhere/LazyMask CASE-WHEN temp-alias wrapping: the
        inner SELECT emits ``... AS __tmp_col__`` and we wrap with an outer
        ``SELECT __tmp_col__ AS col, ...`` so the final result keeps the
        user-visible column names. ORDER BY / LIMIT / OFFSET are pushed to
        the outer layer so they bind to the user-visible names.

        ``post_case_conditions`` are the layer's WHEREs that come after its
        where/mask; they go on the outer layer to filter the replaced
        values, while ``clauses.where_conditions`` filter the source rows.

        ``star_except`` lists inherited columns ``*`` leaves out.
        """
        wrap_temp_aliases = bool(where_temp_alias_columns)
        star = "*"
        if star_except:
            excluded = ", ".join(
                format_identifier(c, self.quote_char) for c in star_except
            )
            star = f"* EXCEPT ({excluded})"
        if select_fields:
            fields_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char, with_alias=True)
                for f in select_fields
            )
            select_sql = f"{star}, {fields_sql}" if include_star else fields_sql
        else:
            select_sql = star

        # Rows are deduplicated by the layer's columns, not by the hidden
        # columns an inner layer passes through ``*``
        limit_by = self._build_limit_by_clause()
        distinct_keyword = ""
        if self._distinct_all():
            if self._layer_columns:
                limit_by = "LIMIT 1 BY " + ", ".join(
                    format_identifier(c, self.quote_char) for c in self._layer_columns
                )
            else:
                distinct_keyword = "DISTINCT "

        parts = [f"SELECT {distinct_keyword}{select_sql}", f"FROM {from_source}"]

        # A WHERE before the layer's where/mask filters the source rows, so
        # it stays inline on the source columns. ``mask(...)[filter]``
        # filters the MASKED values instead: those conditions arrive in
        # ``post_case_conditions`` and go on the OUTER (post-rename) layer,
        # where they bind to the user-visible column names.
        if clauses.where_conditions:
            combined = clauses.where_conditions[0]
            for c in clauses.where_conditions[1:]:
                combined = combined & c
            parts.append(f"WHERE {combined.to_sql(quote_char=self.quote_char)}")

        if groupby_fields:
            gb_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char) for f in groupby_fields
            )
            parts.append(f"GROUP BY {gb_sql}")

        if having_conditions:
            combined = having_conditions[0]
            for c in having_conditions[1:]:
                combined = combined & c
            parts.append(f"HAVING {combined.to_sql(quote_char=self.quote_char)}")

        orderby_to_use = (
            clauses.orderby_fields if clauses.orderby_fields else preserved_orderby
        )
        orderby_kind_to_use = (
            clauses.orderby_kind if clauses.orderby_fields else preserved_orderby_kind
        )

        # ``ORDER BY _row_id`` only makes sense pre-GROUP-BY: SQL doesn't
        # let us reference an ungrouped, non-aggregate column after GROUP BY,
        # and post-aggregation row order is already determined by the agg
        # itself (or by an explicit ORDER BY on the agg output).
        row_order_fallback_allowed = add_row_order_fallback and not groupby_fields

        if wrap_temp_aliases:
            # When CASE-WHEN temp aliases are present, postpone the
            # post-case WHERE / ORDER BY / LIMIT / OFFSET to the outer rename
            # layer so they reference user-visible column names (= the
            # masked values).
            inner_sql = " ".join(parts)
            outer_select = ", ".join(
                f"{self.quote_char}{temp}{self.quote_char} AS {self.quote_char}{orig}{self.quote_char}"
                for temp, orig in where_temp_alias_columns
            )
            outer_parts = [
                f"SELECT {outer_select}",
                f"FROM ({inner_sql}) AS __case_subq__",
            ]
            if post_case_conditions:
                combined = post_case_conditions[0]
                for c in post_case_conditions[1:]:
                    combined = combined & c
                outer_parts.append(
                    f"WHERE {combined.to_sql(quote_char=self.quote_char)}"
                )
            if orderby_to_use:
                orderby_sql = build_orderby_clause(
                    orderby_to_use,
                    self.quote_char,
                    stable=is_stable_sort(orderby_kind_to_use),
                )
                outer_parts.append(f"ORDER BY {orderby_sql}")
            # ``ORDER BY _row_id`` is intentionally skipped when wrapping
            # in ``__case_subq__``: the virtual ``_row_id`` from
            # ``Python(__df__)`` is not propagated through the inner
            # CASE-WHEN SELECT, so referencing it on the outer rename
            # layer would fail with UNKNOWN_IDENTIFIER. CASE-WHEN is
            # row-preserving, so the source order naturally flows up
            # through the wrapper.
            if clauses.limit_value is not None:
                outer_parts.append(f"LIMIT {clauses.limit_value}")
            if clauses.offset_value is not None:
                outer_parts.append(f"OFFSET {clauses.offset_value}")
            return " ".join(outer_parts)

        if orderby_to_use:
            orderby_sql = build_orderby_clause(
                orderby_to_use,
                self.quote_char,
                stable=is_stable_sort(orderby_kind_to_use),
            )
            parts.append(f"ORDER BY {orderby_sql}")
        elif row_order_fallback_allowed:
            # Preserve pandas-like row order for the DataFrame source; _row_id
            # is chDB's deterministic virtual column for Python() sources.
            parts.append("ORDER BY _row_id")
        elif not groupby_fields and any(
            window_reads_row_number(f) for f in select_fields
        ):
            parts.append(f"ORDER BY {self.get_row_number_expr()}")

        if limit_by:
            parts.append(limit_by)
        if clauses.limit_value is not None:
            parts.append(f"LIMIT {clauses.limit_value}")
        if clauses.offset_value is not None:
            parts.append(f"OFFSET {clauses.offset_value}")

        return " ".join(parts)

    def _build_join_clause(
        self,
        other_ds: "DataStore",
        join_type,
        join_condition,
        source: Optional[str] = None,
    ) -> str:
        """Build a JOIN clause; ``source`` replaces the joined table's SQL."""
        from .enums import JoinType

        # Generate JOIN keyword
        join_keyword = (
            join_type.value if hasattr(join_type, "value") and join_type.value else ""
        )
        if join_keyword:
            join_clause = f"{join_keyword} JOIN"
        else:
            join_clause = "JOIN"

        # Handle subquery joins
        if source is None and hasattr(other_ds, "_is_subquery") and other_ds._is_subquery:
            other_table = other_ds.to_sql(quote_char=self.quote_char, as_subquery=True)
        elif source is not None or (
            hasattr(other_ds, "_table_function") and other_ds._table_function
        ):
            table_func_sql = source or other_ds._table_function.to_sql(
                quote_char=self.quote_char
            )
            alias = other_ds._get_table_alias()
            other_table = (
                f"{table_func_sql} AS {format_identifier(alias, self.quote_char)}"
            )
        else:
            other_table = format_identifier(other_ds.table_name, self.quote_char)

        # Handle USING vs ON syntax
        if isinstance(join_condition, tuple) and join_condition[0] == "USING":
            columns = join_condition[1]
            using_cols = ", ".join(
                format_identifier(c, self.quote_char) for c in columns
            )
            return f"{join_clause} {other_table} USING ({using_cols})"
        else:
            condition_sql = join_condition.to_sql(quote_char=self.quote_char)
            return f"{join_clause} {other_table} ON {condition_sql}"

    def build_sql_with_row_order_subquery(
        self,
        clauses: ExtractedClauses,
        select_fields: List[Expression] = None,
        groupby_fields: List[Expression] = None,
        include_star: bool = False,
    ) -> str:
        """
        Build SQL with subquery for row order preservation.

        When we have WHERE conditions and need to preserve row order,
        rowNumberInAllBlocks() must be computed BEFORE filtering.

        Args:
            clauses: Extracted SQL clauses
            select_fields: Fields to select
            groupby_fields: GROUP BY fields
            include_star: If True and select_fields present, use SELECT *, fields

        Returns:
            SQL query string with row order subquery
        """
        table_source = self.get_table_source()
        row_num_expr = self.get_row_number_expr()
        alias = self._row_order_alias()

        # Build base query with row number expression
        base_sql = f"SELECT *, {row_num_expr} AS {alias} FROM {table_source}"

        # Build outer query with WHERE and ORDER BY the internal row number
        sql_parts = []
        if select_fields:
            fields_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char, with_alias=True)
                for f in select_fields
            )
            if include_star:
                # For computed columns, need to include all original columns plus computed
                sql_parts.append(f"SELECT * EXCEPT({alias}), {fields_sql}")
            else:
                sql_parts.append(f"SELECT {fields_sql}")
        else:
            sql_parts.append(f"SELECT * EXCEPT({alias})")

        sql_parts.append(f"FROM ({base_sql}) AS __row_num_subq__")

        if clauses.where_conditions:
            combined = clauses.where_conditions[0]
            for cond in clauses.where_conditions[1:]:
                combined = combined & cond
            sql_parts.append(f"WHERE {combined.to_sql(quote_char=self.quote_char)}")

        if groupby_fields:
            groupby_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char) for f in groupby_fields
            )
            sql_parts.append(f"GROUP BY {groupby_sql}")

        sql_parts.append(f"ORDER BY {alias}")

        limit_by = self._build_limit_by_clause()
        if self._distinct_all():
            # The first row of each distinct output row, in source order
            names = [projection_name(f) for f in select_fields or []]
            if names and not include_star and all(names):
                by = ", ".join(format_identifier(n, self.quote_char) for n in names)
            else:
                by = f"* EXCEPT({alias})"
            limit_by = f"LIMIT 1 BY {by}"
        if limit_by:
            sql_parts.append(limit_by)

        if clauses.limit_value is not None:
            sql_parts.append(f"LIMIT {clauses.limit_value}")

        if clauses.offset_value is not None:
            sql_parts.append(f"OFFSET {clauses.offset_value}")

        return " ".join(sql_parts)

    def build_sql_with_case_when_subquery(
        self,
        clauses: ExtractedClauses,
        case_when_select: List[Expression],
        temp_alias_columns: List[Tuple[str, str]],
    ) -> str:
        """
        Build SQL with CASE WHEN subquery for LazyWhere/LazyMask.

        ClickHouse has alias conflict quirks, so we use multi-layer subquery:
        1. Innermost: Capture original row order BEFORE filtering
        2. Inner: WHERE conditions (filters data)
        3. Middle: CASE WHEN with temp aliases
        4. Outer: Rename temp aliases back to original, ORDER BY original row number

        This ensures row order is preserved even when WHERE filters rows,
        because rowNumberInAllBlocks() is captured before filtering.

        Args:
            clauses: Extracted SQL clauses
            case_when_select: CASE WHEN expressions with temp aliases
            temp_alias_columns: List of (temp_alias, original_col) tuples

        Returns:
            SQL query string
        """
        table_source = self.get_table_source()
        needs_row_order = (
            clauses.needs_row_order() and not self.source_preserves_row_order()
        )
        row_num_expr = self.get_row_number_expr()
        alias = self._row_order_alias()

        # Build SQL based on whether we need WHERE subquery
        if clauses.where_conditions:
            if needs_row_order:
                # Step 0: Capture original row number BEFORE filtering
                # This is critical for stable row order - row number expression must be
                # called on the source table, not after WHERE filtering
                innermost_sql = (
                    f"SELECT *, {row_num_expr} AS {alias} FROM {table_source}"
                )

                # Step 1: Build query with WHERE (no CASE WHEN yet)
                combined = clauses.where_conditions[0]
                for cond in clauses.where_conditions[1:]:
                    combined = combined & cond
                inner_sql = f"SELECT * FROM ({innermost_sql}) AS __rownum_subq__ WHERE {combined.to_sql(quote_char=self.quote_char)}"

                # Step 2: Build middle query with CASE WHEN using temp aliases
                # Need to include the internal row number in the select
                middle_select = ", ".join(
                    f.to_sql(quote_char=self.quote_char) for f in case_when_select
                )
                middle_sql = f"SELECT {middle_select}, {alias} FROM ({inner_sql}) AS __filter_subq__"
            else:
                # No row order needed - simpler structure
                inner_sql = f"SELECT * FROM {table_source}"
                combined = clauses.where_conditions[0]
                for cond in clauses.where_conditions[1:]:
                    combined = combined & cond
                inner_sql += f" WHERE {combined.to_sql(quote_char=self.quote_char)}"

                middle_select = ", ".join(
                    f.to_sql(quote_char=self.quote_char) for f in case_when_select
                )
                middle_sql = (
                    f"SELECT {middle_select} FROM ({inner_sql}) AS __filter_subq__"
                )
        else:
            # No WHERE - just CASE WHEN on source table
            if needs_row_order:
                # Still need to capture row order
                innermost_sql = (
                    f"SELECT *, {row_num_expr} AS {alias} FROM {table_source}"
                )
                inner_select = ", ".join(
                    f.to_sql(quote_char=self.quote_char) for f in case_when_select
                )
                middle_sql = f"SELECT {inner_select}, {alias} FROM ({innermost_sql}) AS __rownum_subq__"
            else:
                inner_select = ", ".join(
                    f.to_sql(quote_char=self.quote_char) for f in case_when_select
                )
                middle_sql = f"SELECT {inner_select} FROM {table_source}"

        # Step 3: Build outer query to rename temp aliases back
        outer_select = ", ".join(
            f"{self.quote_char}{temp}{self.quote_char} AS {self.quote_char}{orig}{self.quote_char}"
            for temp, orig in temp_alias_columns
        )

        if needs_row_order:
            # Drop the internal row number from the final output. The user's
            # column of the same name, if any, is in outer_select and stays.
            sql_parts = [f"SELECT {outer_select}"]
            sql_parts.append(f"FROM ({middle_sql}) AS __case_subq__")

            # Order by original row number (captured before WHERE)
            if clauses.orderby_fields:
                orderby_sql = build_orderby_clause(
                    clauses.orderby_fields, self.quote_char, stable=False
                )
                sql_parts.append(f"ORDER BY {orderby_sql}, {alias} ASC")
            else:
                sql_parts.append(f"ORDER BY {alias} ASC")
        else:
            sql_parts = [f"SELECT {outer_select}"]
            sql_parts.append(f"FROM ({middle_sql}) AS __case_subq__")

            if clauses.orderby_fields:
                orderby_sql = build_orderby_clause(
                    clauses.orderby_fields,
                    self.quote_char,
                    stable=is_stable_sort(clauses.orderby_kind),
                )
                sql_parts.append(f"ORDER BY {orderby_sql}")

        if clauses.limit_value is not None:
            sql_parts.append(f"LIMIT {clauses.limit_value}")

        if clauses.offset_value is not None:
            sql_parts.append(f"OFFSET {clauses.offset_value}")

        return "\n".join(sql_parts)

    def build_sql_with_stable_sort_subquery(
        self,
        clauses: ExtractedClauses,
        select_fields: List[Expression] = None,
        distinct: bool = False,
        include_star: bool = False,
    ) -> str:
        """
        Build SQL with subquery for stable sort when WHERE is present.

        When we have both WHERE and stable ORDER BY, rowNumberInAllBlocks() would give
        post-filter row numbers. To preserve original row order as tie-breaker, we use:

        SELECT * EXCEPT(__orig_row_num__) FROM (
            SELECT *, rowNumberInAllBlocks() AS __orig_row_num__
            FROM source
        ) WHERE conditions
        ORDER BY col1 ASC/DESC, __orig_row_num__ ASC
        LIMIT N

        Args:
            clauses: Extracted SQL clauses
            select_fields: Fields to select
            distinct: Whether to use DISTINCT

        Returns:
            SQL query string
        """
        table_source = self.get_table_source()
        row_num_expr = self.get_row_number_expr()
        alias = self._row_order_alias()

        # Build the inner query
        inner_sql = f"SELECT *, {row_num_expr} AS {alias} FROM {table_source}"

        # Build middle query with columns and WHERE
        middle_parts = []
        distinct_keyword = "DISTINCT " if distinct else ""

        if select_fields:
            fields_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char, with_alias=True)
                for f in select_fields
            )
            if include_star:
                middle_parts.append(
                    f"SELECT {distinct_keyword}*, {fields_sql}, {alias}"
                )
            else:
                middle_parts.append(
                    f"SELECT {distinct_keyword}{fields_sql}, {alias}"
                )
        else:
            middle_parts.append(f"SELECT {distinct_keyword}*, {alias}")

        middle_parts.append(f"FROM ({inner_sql}) AS __subq_with_rownum__")

        if clauses.where_conditions:
            combined = clauses.where_conditions[0]
            for cond in clauses.where_conditions[1:]:
                combined = combined & cond
            middle_parts.append(f"WHERE {combined.to_sql(quote_char=self.quote_char)}")

        middle_sql = " ".join(middle_parts)

        # Build outer query with ORDER BY using the internal row number as tie-breaker
        outer_parts = []
        outer_parts.append(f"SELECT * EXCEPT({alias})")
        outer_parts.append(f"FROM ({middle_sql}) AS __subq_for_stable_sort__")

        if clauses.orderby_fields:
            orderby_sql = build_orderby_clause(
                clauses.orderby_fields,
                self.quote_char,
                stable=False,  # Don't add rowNumberInAllBlocks()
            )
            outer_parts.append(f"ORDER BY {orderby_sql}, {alias} ASC")

        if clauses.limit_value is not None:
            outer_parts.append(f"LIMIT {clauses.limit_value}")

        if clauses.offset_value is not None:
            outer_parts.append(f"OFFSET {clauses.offset_value}")

        return " ".join(outer_parts)

    def build_sql_from_plan(
        self,
        plan: "QueryPlan",
        schema: Dict[str, str] = None,
        for_execution: bool = False,
    ) -> SQLBuildResult:
        """
        Build SQL from a QueryPlan.

        This is the unified entry point for SQL building, used by both
        _execute() and _build_execution_sql() to eliminate code duplication.

        A row's source position (``row_position_sql``) is ``_row_id`` for a
        DataFrame source. For a file whose reader numbers its rows, an
        execution build (``row_labels``) reads the source with its position
        as a hidden column when the result is labelled by it (rows are
        filtered, sorted, deduplicated or offset) or the SQL reads positions
        (first()/last(), tie-breakers, windows); the column then reaches the
        result as ``row_label_column``. Other sources use
        ``DEFAULT_ROW_POSITION``.

        Args:
            plan: QueryPlan from QueryPlanner
            schema: Column schema for type-aware SQL building
            for_execution: True for the SQL _execute() runs, which also
                outputs the hidden group key columns it builds the index
                from. Every other reader (to_sql(), writeback, views, schema
                probes) gets the result columns only.

        Returns:
            SQLBuildResult containing the SQL string and metadata
        """
        from .config import is_performance_mode

        schema = schema or {}
        renames = dict(plan.alias_renames)
        # Row-wise results of a file keep its row order, as pandas reads it
        self.ordered_read = (
            self.row_labels
            and getattr(self.ds._table_function, "reads_files", False)
            and not self.ds._joins
            and not is_performance_mode()
            and not _plan_aggregates(plan)
        )
        self._build_schema = schema
        column = self._position_column_for(schema)
        labelled = column is not None and _plan_keeps_source_rows(plan, self.ds)
        self.position_column = column if labelled else None
        with row_position_scope(self._source_row_position()) as scope:
            result = self._build_sql(plan, schema, for_execution)
        if column is not None and not labelled and scope.used:
            # The SQL reads positions: read them from the file. Row-wise
            # result rows are then labelled by them too.
            plan.alias_renames.clear()
            plan.alias_renames.update(renames)
            self.position_column = column
            labelled = not _plan_aggregates(plan)
            with row_position_scope(self._source_row_position()):
                result = self._build_sql(plan, schema, for_execution)
        if self.position_column is not None:
            self._add_query_settings(
                result, self.ds._table_function.row_position_query_settings()
            )
        if self.join_positions is not None:
            self._add_query_settings(result, self.join_positions.settings)
        # A subquery source or JOIN operand may need settings at the top level
        self._add_query_settings(
            result,
            [
                setting
                for ds in [self.ds] + [other for other, _, _ in self.ds._joins]
                for setting in getattr(ds._table_function, "query_settings", ())
            ],
        )
        result.position_column = self.position_column
        if labelled:
            result.sql, carried = self._carry_position_column(result.sql)
            if carried:
                result.row_label_column = column
                result.rows_sorted = _plan_sorts(plan)
        elif column is not None and plan.groupby_agg is None:
            # A contiguous run of the source: labels count from its start
            result.row_label_start = _plan_row_offset(plan)
        return result

    def _position_column_for(self, schema: Dict[str, str]) -> Optional[str]:
        """
        Name of the hidden column an execution build reads this source's
        row positions into, or None when it doesn't label rows: not an
        execution build, a JOIN, performance mode, or a source without row
        positions (see ``TableFunction.has_row_positions``).
        """
        from .config import is_performance_mode

        has_row_positions = getattr(self.ds._table_function, "has_row_positions", None)
        if (
            not self.row_labels
            or has_row_positions is None
            or self.ds._joins
            or is_performance_mode()
            or not schema
            or not has_row_positions(list(schema))
        ):
            return None
        return unique_name(ROW_LABEL_BASE, set(schema))

    def _join_positions(self) -> Optional[JoinPositions]:
        """
        Read each side of the SQL JOINs with its row positions, to order the
        joined rows as pandas merge does: an inner or left join by the left
        rows, then the right rows; a right join by the right rows, then the
        left rows; an outer join by its keys (pandas sorts them), then the
        left rows, then the right rows. A JOIN's left rows are the rows of
        the source and the JOINs before it, in their order.

        None in performance mode, and when a side has no row positions
        (``TableFunction.has_row_positions``: a subquery, a glob, a
        database) or an outer join has no keys to sort by
        (``_outer_join_keys``); the rows then come in the order the engine
        returns them, which for large files varies between runs.
        """
        from .config import is_performance_mode

        if is_performance_mode():
            return None
        sides = [self.ds] + [other for other, _, _ in self.ds._joins]
        schemas = []
        for i, ds in enumerate(sides):
            table_function = ds._table_function
            if table_function is None or getattr(ds, "_is_subquery", False):
                return None
            try:
                schema = dict(self._build_schema) if i == 0 else dict(ds.schema())
            except Exception:
                return None
            if not schema or not table_function.has_row_positions(list(schema)):
                return None
            schemas.append(schema)

        taken = {c for schema in schemas for c in schema}
        names = [unique_name(JOIN_POSITION_BASE, taken) for _ in sides]
        positions = [format_identifier(n, self.quote_char) for n in names]
        order = [positions[0]]
        for i, (_, join_type, condition) in enumerate(self.ds._joins, 1):
            how = join_type.pandas_how
            if how in ("inner", "left"):
                order = order + [positions[i]]
            elif how == "right":
                order = [positions[i]] + order
            elif how == "outer":
                keys = self._outer_join_keys(i, condition, sides, schemas, positions)
                if keys is None:
                    return None
                order = keys + order + [positions[i]]
            else:
                return None

        settings = []
        for ds in sides:
            settings.extend(ds._table_function.row_position_query_settings())
        return JoinPositions(
            columns=names,
            sources=[
                ds._table_function.row_position_source(
                    name, self.quote_char, nullable=True
                )
                for ds, name in zip(sides, names)
            ],
            order=order,
            settings=settings,
        )

    def _outer_join_keys(
        self,
        i: int,
        condition,
        sides: List["DataStore"],
        schemas: List[Dict[str, str]],
        positions: List[str],
    ) -> Optional[List[str]]:
        """
        SQL for the keys of the ``i``-th JOIN, an outer join, to sort its
        rows by: per key, the left column where the row has a left side,
        else the right column. A USING column's left column is that of the
        first side before the JOIN that has the column and a row there; for
        ``left.a = right.b`` pairs it is ``left.a``. The columns are named
        with their table's alias, so a result column of the key's name
        (``assign(k=...)``) doesn't take their place in ORDER BY.

        None for any other condition, when two sides share an alias, and for
        a pair of columns without a common type (``_outer_key_cast``).
        """
        aliases = [ds._get_table_alias() for ds in sides[: i + 1]]
        if len(set(aliases)) != len(aliases):
            return None

        def column(name, side):
            return Field(name, table=aliases[side]).to_sql(quote_char=self.quote_char)

        if isinstance(condition, tuple) and condition[0] == "USING":
            # USING gives the key columns of both sides a common type
            keys = []
            for name in condition[1]:
                branches = [
                    f"isNotNull({positions[j]}), {column(name, j)}"
                    for j in range(i)
                    if name in schemas[j]
                ]
                if not branches or name not in schemas[i]:
                    return None
                keys.append(f"multiIf({', '.join(branches)}, {column(name, i)})")
            return keys

        from .conditions import BinaryCondition, CompoundCondition

        pairs = []
        pending = [condition]
        while pending:
            cond = pending.pop()
            if isinstance(cond, CompoundCondition) and cond.operator == "AND":
                pending.extend([cond.right, cond.left])
            elif (
                isinstance(cond, BinaryCondition)
                and cond.operator == "="
                and isinstance(cond.left, Field)
                and isinstance(cond.right, Field)
            ):
                pairs.append((cond.left, cond.right))
            else:
                return None

        has_left = f"isNotNull(coalesce({', '.join(positions[:i])}))"
        keys = []
        for a, b in pairs:
            if b.table == aliases[i] and a.table != aliases[i]:
                left_field, right_field = a, b
            elif a.table == aliases[i] and b.table != aliases[i]:
                left_field, right_field = b, a
            else:
                return None
            # The side before the JOIN the left column is from
            left_side = next(
                (
                    j
                    for j in range(i)
                    if left_field.table == aliases[j]
                    or (left_field.table is None and left_field.name in schemas[j])
                ),
                None,
            )
            if left_side is None:
                return None
            left_type = schemas[left_side].get(left_field.name)
            right_type = schemas[i].get(right_field.name)
            if left_type is None or right_type is None:
                return None
            cast = _outer_key_cast(left_type, right_type)
            if cast is None:
                return None
            left_sql = column(left_field.name, left_side)
            right_sql = column(right_field.name, i)
            if cast:
                left_sql, right_sql = f"{cast}({left_sql})", f"{cast}({right_sql})"
            keys.append(f"if({has_left}, {left_sql}, {right_sql})")
        return keys

    def _add_query_settings(self, result: SQLBuildResult, settings: List[str]) -> None:
        """Add ``settings`` to the top-level SETTINGS clause of ``result``."""
        settings = list(dict.fromkeys(settings))
        if not settings:
            return
        if result.has_settings:
            # The SQL ends with its SETTINGS clause
            result.sql = f"{result.sql}, {', '.join(settings)}"
        else:
            result.sql = f"{self._append_settings(result.sql)}, {', '.join(settings)}"
            result.has_settings = True

    def _source_row_position(self) -> str:
        """SQL for a row's position in this engine's source."""
        if self.position_column is not None:
            return format_identifier(self.position_column, self.quote_char)
        if self.reads_dataframe or self.is_python_table_function():
            return "_row_id"
        return DEFAULT_ROW_POSITION

    def _carry_position_column(self, sql: str) -> Tuple[str, bool]:
        """
        Make every SELECT of ``sql`` output the position column, and break
        ties of the outer ORDER BY by it. Return ``(sql, carried)``;
        ``carried`` is False when the result rows aren't source rows (GROUP
        BY, aggregates) and ``sql`` is unchanged.
        """
        from .connection import Connection, _mask_quoted

        masked = _mask_quoted(sql).upper()
        if "GROUP BY" in masked or Connection._is_aggregate_query(masked.strip()):
            return sql, False
        column = format_identifier(self.position_column, self.quote_char)
        if Connection._has_outer_order_by(masked.strip()):
            sql = Connection._append_row_id_tiebreaker(sql, column)
        return Connection._add_row_id_to_all_selects(sql, column, star_carries=True), True

    def _build_sql(
        self, plan: "QueryPlan", schema: Dict[str, str], for_execution: bool
    ) -> SQLBuildResult:
        """Build SQL from ``plan`` with this engine's source and position
        (``for_execution``: see ``build_sql_from_plan``)."""
        layers = plan.layers
        groupby_agg_op = plan.groupby_agg
        where_ops = plan.where_ops
        alias_renames = plan.alias_renames

        # Collect LazyColumnAssignments for potential SQLBuilder handling
        column_assignments = [
            op
            for op in plan.sql_ops
            if isinstance(op, LazyColumnAssignment) and op.can_push_to_sql()
        ]

        # Check if we need SQLBuilder for complex column assignment scenarios
        # SQLBuilder is needed when:
        # 1. Multiple assignments to the same column (override scenario)
        # 2. Computed column is referenced in subsequent operations (WHERE, ORDER BY)
        # Skip SQLBuilder if there is a groupby or where/mask operation
        # (SQLBuilder renders neither GROUP BY nor the CASE WHEN of where/mask)
        if (
            column_assignments
            and not groupby_agg_op
            and not where_ops
            # SQLBuilder doesn't place drop_duplicates()
            and not any(
                isinstance(op, LazyDistinct)
                for layer in (plan.layers or [plan.sql_ops])
                for op in layer
            )
            and self._needs_sql_builder(plan.sql_ops, column_assignments, schema)
        ):
            sql = self._build_sql_with_builder(plan, schema)
            return SQLBuildResult(
                sql=sql, groupby_agg=groupby_agg_op, has_settings=True
            )

        # JOINs add columns the schema does not list.
        source_columns = list(schema) if schema and not self.ds._joins else None
        sql_select_fields, has_column_assignments = (
            self._collect_select_fields_from_sql_ops(
                layers[0] if layers else plan.sql_ops, source_columns
            )
        )

        # Unified layer loop: layer 0 reads from the table source,
        # subsequent layers wrap "(inner_sql) AS __subqN__". Each layer
        # emits user-visible column names.
        sql = self._build_layered_sql(
            layers if layers else [[]],
            sql_select_fields,
            alias_renames,
            schema,
            has_column_assignments,
            source_columns=source_columns,
            keep_hidden_keys=for_execution,
        )

        return SQLBuildResult(sql=sql, groupby_agg=groupby_agg_op)

    def _needs_sql_builder(
        self,
        sql_ops: List[LazyOp],
        column_assignments: List[LazyColumnAssignment],
        schema: Dict[str, str],
    ) -> bool:
        """
        Check if we need to use SQLBuilder for complex column assignment scenarios.

        SQLBuilder is needed when:
        1. Multiple assignments to the same column name (override scenario)
        2. A WHERE/ORDER BY references a computed column
        3. A computed column expression references another computed column
        4. Single assignment overrides an existing column (needs EXCEPT)
        5. Column selection with computed columns (needs subquery)

        SQLBuilder is NOT used when:
        - There are JOIN operations (SQLBuilder doesn't handle JOINs yet)

        Args:
            sql_ops: All SQL operations in the plan
            column_assignments: LazyColumnAssignment operations
            schema: Column schema

        Returns:
            True if SQLBuilder should be used
        """
        if not column_assignments:
            return False

        # Don't use SQLBuilder if there are JOIN operations (not supported yet)
        if self.ds._joins:
            return False

        # Don't use SQLBuilder if there are GROUP BY operations (not supported yet)
        if self.ds._groupby_fields:
            return False

        # Get existing column names from schema
        existing_columns = set(schema.keys()) if schema else set()

        # Check for duplicate column names (override scenario)
        assigned_columns = set()
        for op in column_assignments:
            if op.column in assigned_columns:
                return True
            assigned_columns.add(op.column)

        # Check if any assignment overrides an existing column (needs EXCEPT)
        if assigned_columns & existing_columns:
            return True

        # Check if any computed column is referenced in WHERE, ORDER BY, or where()/mask() conditions
        for op in sql_ops:
            if isinstance(op, LazyRelationalOp):
                if op.op_type == "WHERE" and op.condition:
                    referenced = self._extract_column_references(op.condition)
                    if referenced & assigned_columns:
                        return True
                elif op.op_type == "ORDER BY" and op.fields:
                    for f in op.fields:
                        if isinstance(f, Field):
                            col_name = f.name.strip("\"'")
                            if col_name in assigned_columns:
                                return True
                        elif isinstance(f, str):
                            if f.strip("\"'") in assigned_columns:
                                return True
            # Check LazyWhere/LazyMask conditions for computed column references
            elif isinstance(op, (LazyWhere, LazyMask)):
                referenced = self._extract_column_references(op.condition)
                if referenced & assigned_columns:
                    return True

        # Check if any computed column references another computed column
        for op in column_assignments:
            expr_refs = self._extract_column_references(op.expr)
            # Remove self-reference (for override detection)
            other_computed = assigned_columns - {op.column}
            if expr_refs & other_computed:
                return True

        # Check if there's a column selection (SELECT) with computed columns
        # This requires a subquery to first materialize computed columns
        for op in sql_ops:
            if isinstance(op, LazyRelationalOp) and op.op_type == "SELECT":
                if op.fields:
                    # Has explicit column selection with computed columns - need subquery
                    return True

        return False

    def _extract_column_references(self, expr) -> set:
        """
        Extract column names referenced in an expression.

        Args:
            expr: Expression to analyze

        Returns:
            Set of column names
        """
        columns = set()

        if expr is None:
            return columns

        if isinstance(expr, Field):
            name = expr.name.strip("\"'")
            columns.add(name)

        elif hasattr(expr, "left") and hasattr(expr, "right"):
            columns.update(self._extract_column_references(expr.left))
            columns.update(self._extract_column_references(expr.right))

        elif hasattr(expr, "condition"):
            columns.update(self._extract_column_references(expr.condition))

        elif hasattr(expr, "expression"):
            columns.update(self._extract_column_references(expr.expression))

        elif hasattr(expr, "args"):
            for arg in expr.args:
                columns.update(self._extract_column_references(arg))

        elif hasattr(expr, "_expr"):
            # ColumnExpr
            columns.update(self._extract_column_references(expr._expr))

        elif hasattr(expr, "nodes"):
            # Expression with nodes() method
            for node in expr.nodes():
                if isinstance(node, Field):
                    name = node.name.strip("\"'")
                    columns.add(name)

        return columns

    def _build_sql_with_builder(self, plan: "QueryPlan", schema: Dict[str, str]) -> str:
        """
        Build SQL using SQLBuilder for complex column assignment scenarios.

        SQLBuilder handles:
        - Automatic subquery wrapping when computed columns are referenced
        - Column override with EXCEPT syntax
        - Proper ordering of operations

        Args:
            plan: QueryPlan
            schema: Column schema

        Returns:
            SQL string
        """
        table_source = self.get_table_source()
        known_columns = list(schema.keys()) if schema else None

        builder = SQLBuilder(table_source, known_columns)

        # Determine if row order preservation is needed
        has_explicit_orderby = False

        # Process operations in order, one builder layer per planner layer
        ops_by_layer = plan.layers or [plan.sql_ops]
        for layer_idx, layer_ops in enumerate(ops_by_layer):
            if layer_idx:
                builder.wrap_layer()
            self._add_ops_to_builder(builder, layer_ops)
            if any(
                isinstance(op, LazyRelationalOp)
                and op.op_type == "ORDER BY"
                and op.fields
                for op in layer_ops
            ):
                has_explicit_orderby = True

        # Set row order preservation if no explicit ORDER BY and source doesn't preserve order
        if not has_explicit_orderby and not self.source_preserves_row_order():
            builder.set_preserve_row_order(True)

        sql = builder.build(self.quote_char)

        # SQLBuilder never emits a top-level SETTINGS clause itself.
        sql = self._append_settings(sql)

        return sql

    def _add_ops_to_builder(self, builder: SQLBuilder, ops: List[LazyOp]) -> None:
        """Feed one planner layer's relational and assignment ops to ``builder``."""
        for op in ops:
            if isinstance(op, LazyColumnAssignment) and op.can_push_to_sql():
                # Get the expression from ColumnAssignment
                expr = op.get_sql_expression()
                # Remove alias from expression (SQLBuilder will add it)
                if hasattr(expr, "alias"):
                    expr.alias = None
                builder.add_computed_column(op.column, expr)

            elif isinstance(op, LazyRelationalOp):
                if op.op_type == "WHERE" and op.condition:
                    builder.add_filter(op.condition)
                elif op.op_type == "ORDER BY" and op.fields:
                    orderby_fields = []
                    ascending_list = normalize_ascending(
                        op.ascending if hasattr(op, "ascending") else True,
                        len(op.fields),
                    )
                    for f, asc in zip(op.fields, ascending_list):
                        if isinstance(f, str):
                            orderby_fields.append((Field(f), asc))
                        else:
                            orderby_fields.append((f, asc))
                    builder.add_orderby(orderby_fields)
                elif op.op_type == "LIMIT" and hasattr(op, "limit_value"):
                    builder.add_limit(op.limit_value)
                elif op.op_type == "OFFSET" and hasattr(op, "offset_value"):
                    builder.add_offset(op.offset_value)
                elif op.op_type == "SELECT" and op.fields:
                    # Aliased expressions are computed columns; a SELECT
                    # without '*' then projects to its fields' names.
                    for f in op.fields:
                        if is_star_item(f) or isinstance(f, str):
                            continue
                        if getattr(f, "alias", None):
                            expr = copy(f)
                            expr.alias = None
                            builder.add_computed_column(f.alias, expr)
                    if not any(is_star_item(f) for f in op.fields):
                        columns = [
                            name
                            for name in map(projection_name, op.fields)
                            if name is not None
                        ]
                        if columns:
                            builder.select_columns(columns)

    def _append_settings(self, sql: str) -> str:
        """Append the timezone and the DataStore's format settings as SETTINGS."""
        settings = {"session_timezone": "UTC", **self.ds._format_settings}
        settings_sql = ", ".join(
            f"{key}='{value.replace(chr(92), chr(92) * 2).replace(chr(39), chr(39) * 2)}'"
            if isinstance(value, str)
            else f"{key}={value}"
            for key, value in settings.items()
        )
        return f"{sql} SETTINGS {settings_sql}"

    def _extract_special_ops_from_layer(
        self, layer_ops: List[LazyOp]
    ) -> Tuple[Optional[LazyGroupByAgg], List[Any]]:
        """
        Pull the LazyGroupByAgg (if any) and LazyWhere/LazyMask ops out of a
        layer's op list, returning them separately for SQL dispatch.

        Returns:
            (groupby_agg_op, where_ops)
        """
        groupby_agg_op: Optional[LazyGroupByAgg] = None
        where_ops: List[Any] = []
        for op in layer_ops:
            if isinstance(op, LazyGroupByAgg) and groupby_agg_op is None:
                groupby_agg_op = op
            elif isinstance(op, (LazyWhere, LazyMask)):
                where_ops.append(op)
        return groupby_agg_op, where_ops

    def _collect_select_fields_from_sql_ops(
        self, sql_ops: List[LazyOp], input_columns: Optional[List[str]] = None
    ) -> Tuple[List[Expression], bool]:
        """
        Extract the SELECT field list of one SQL layer's ops.

        Returns ``(sql_select_fields, include_star)``: the layer's projection
        as folded by :func:`extract_clauses_from_ops`, and whether it must be
        rendered as ``SELECT *, <fields>`` (computed columns added to the
        inherited columns, with no explicit column selection).

        When the layer's ``input_columns`` are known and a computed column
        overwrites one of them, ``*`` is expanded so the column is replaced
        in place instead of being emitted twice.
        """
        clauses = extract_clauses_from_ops(sql_ops, self.quote_char)
        adds_columns = any(
            (isinstance(op, LazyColumnAssignment) and op.can_push_to_sql())
            or (
                isinstance(op, LazyRelationalOp)
                and op.op_type == "SELECT"
                and op.fields
                and any(is_star_item(f) for f in op.fields)
            )
            for op in sql_ops
        )
        include_star = (
            adds_columns
            and bool(clauses.select_fields)
            and not clauses.explicit_column_selection
        )
        if (
            include_star
            and input_columns
            and all(isinstance(c, str) for c in input_columns)
        ):
            overwritten = {
                projection_name(f) for f in clauses.select_fields
            } & set(input_columns)
            if overwritten:
                fields = [Field(c) for c in input_columns]
                for f in clauses.select_fields:
                    bind_projection_item(fields, f)
                return fields, False
        return clauses.select_fields, include_star

    @staticmethod
    def _layer_output_columns(
        layer_ops: List[LazyOp], input_columns: Optional[List[str]]
    ) -> Optional[List[str]]:
        """Columns a layer outputs, if known. An aggregation outputs its key
        columns and named outputs, also when its input is not known."""
        columns = None if input_columns is None else list(input_columns)
        for op in layer_ops:
            if isinstance(op, LazyGroupByAgg):
                columns = op.transform_columns(columns)
            elif columns is not None:
                columns = op.transform_columns(columns)
        return columns

    @staticmethod
    def _columns_entering(
        layer_ops: List[LazyOp], input_columns: Optional[List[str]], op_types
    ) -> Optional[List[str]]:
        """Columns entering the layer's first op of ``op_types``, if known."""
        if input_columns is None:
            return None
        columns = list(input_columns)
        for op in layer_ops:
            if isinstance(op, op_types):
                break
            columns = op.transform_columns(columns)
        return columns

    def _build_layered_sql(
        self,
        layers: List[List[LazyOp]],
        sql_select_fields: List[Expression],
        alias_renames: Dict[str, str],
        schema: Dict[str, str],
        has_column_assignments: bool,
        first_layer_from_source: Optional[str] = None,
        source_columns: Optional[List[str]] = None,
        keep_hidden_keys: bool = True,
    ) -> str:
        """
        Build SQL for ``layers`` (see ``_build_layers``). A layer that reads
        the rows' source position (``RowPosition``: first()/last(), group
        order of first appearance, windows, tie-breakers) reads it as a
        column of its input, so every layer below it outputs the position
        column; the layers are built a second time to carry it when the
        first build shows an outer layer reads it.
        """
        renames = dict(alias_renames)
        args = (layers, sql_select_fields, alias_renames, schema, has_column_assignments)
        kwargs = dict(
            first_layer_from_source=first_layer_from_source,
            source_columns=source_columns,
            keep_hidden_keys=keep_hidden_keys,
        )
        sql, reads = self._build_layers(*args, **kwargs)
        carry_below = max(reads, default=0)
        if carry_below and self._carried_position() is not None:
            alias_renames.clear()
            alias_renames.update(renames)
            sql, _ = self._build_layers(*args, carry_below=carry_below, **kwargs)
        return sql

    def _carried_position(self) -> Optional[Tuple[str, bool]]:
        """
        ``(name, virtual)`` of the column an outer layer reads the source
        position from: the labelled file source's hidden column, or a
        DataFrame source's ``_row_id`` (virtual: ``SELECT *`` leaves it out).
        None when the position is not a column of the source.
        """
        if self.position_column is not None:
            return self.position_column, False
        if self.reads_dataframe or self.is_python_table_function():
            return "_row_id", True
        return None

    def _build_layers(
        self,
        layers: List[List[LazyOp]],
        sql_select_fields: List[Expression],
        alias_renames: Dict[str, str],
        schema: Dict[str, str],
        has_column_assignments: bool,
        first_layer_from_source: Optional[str] = None,
        source_columns: Optional[List[str]] = None,
        keep_hidden_keys: bool = True,
        carry_below: int = 0,
    ) -> Tuple[str, List[int]]:
        """
        Build SQL by chaining ``_build_layer`` calls, one per nested
        subquery layer. This is the canonical implementation of the
        "compile a QueryPlan to SQL" pipeline.

        Layer 0 reads from the table source (or ``first_layer_from_source``
        when supplied - used by the Python() DataFrame execution path with
        ``"__df__"``). Each subsequent layer reads ``(inner_sql) AS
        __subqN__``. Every layer emits user-visible column names, so outer
        layers reference inner columns by those names directly.

        Args:
            layers: List of per-layer op lists (innermost first). At least
                one (possibly empty) layer must be supplied.
            sql_select_fields: SELECT fields of the first layer's ops
                (``plan.sql_ops`` when the plan has no layers); only used
                for the first source-bound layer.
            alias_renames: ``plan.alias_renames`` - mutated to record any
                temp aliases this build uses inside a layer.
            schema: Column schema for type-aware CASE WHEN.
            has_column_assignments: First-layer ``SELECT *, computed_col``
                semantics flag.
            first_layer_from_source: Optional explicit FROM source for layer
                0 (e.g. ``"__df__"`` for Python() execution). When ``None``,
                ``_build_layer`` derives FROM from ``self.ds``.
            source_columns: Columns of the layer 0 source, if known; used to
                overwrite inherited columns in place.
            keep_hidden_keys: Whether the last layer outputs the hidden group
                key columns (``LazyGroupByAgg.hidden_key_columns``); only
                execution outside performance mode reads them.

        Returns:
            The full nested SQL string.
        """
        sql = ""
        preserved_orderby: Optional[List[Tuple[Any, bool]]] = None
        preserved_orderby_kind: Optional[str] = None
        input_columns = list(source_columns) if source_columns else None
        # A sort key names a column of the layer that sorted. Outer layers
        # may overwrite or drop that column, so a layer whose order the
        # next layer keeps also outputs the sorted row position under a
        # hidden alias, and outer layers order by that position. Hidden
        # columns in the current output; the last layer leaves them out.
        # An aggregation orders its groups by key, or by first appearance
        # with ``sort=False``, and outputs that rank as a hidden group
        # position when outer layers follow: they keep the order by it and a
        # sort breaks ties with it. Its group keys become the index, so outer
        # projections keep them.
        from .functions import Function, WindowFunction

        hidden_columns: List[str] = []
        taken_names: set = set(source_columns or [])
        last_idx = len(layers) - 1
        index_keys: List[str] = []
        # Index keys under a hidden name; outside execution the result leaves
        # them out, and so does execution in performance mode, which keeps
        # group keys as columns instead of building the index
        from .config import is_performance_mode

        keep_hidden_keys = keep_hidden_keys and not is_performance_mode()
        hidden_keys: List[str] = []
        aggs = [self._extract_special_ops_from_layer(l)[0] for l in layers]

        aggregated = False
        # Layers (before any aggregation) whose SQL reads the source position
        reads: List[int] = []
        with ExitStack() as after_aggregation:
            for layer_idx, layer_ops in enumerate(layers):
                position_scope = None if aggregated else current_row_position_scope()
                position_uses = position_scope.uses if position_scope else 0
                is_first = layer_idx == 0
                incoming_hidden = list(hidden_columns)
                from_source = (
                    first_layer_from_source
                    if is_first
                    else f"({sql}) AS __subq{layer_idx}__"
                )
                layer_agg = aggs[layer_idx]
                layer_has_agg = layer_agg is not None
                layer_orderby, layer_orderby_kind = (
                    (None, None)
                    if layer_has_agg
                    else self._layer_orderby(layer_ops)
                )
                # The input's order, when an inner layer outputs it as a position.
                input_position = None
                if (
                    preserved_orderby
                    and len(preserved_orderby) == 1
                    and isinstance(preserved_orderby[0][0], Field)
                    and preserved_orderby[0][0].name in hidden_columns
                ):
                    input_position = Field(preserved_orderby[0][0].name)
                orderby_tiebreak = None
                if layer_orderby and input_position is not None:
                    orderby_tiebreak = [(input_position, True)]
                    layer_orderby = list(layer_orderby) + orderby_tiebreak
                    layer_orderby_kind = None

                # Derive per-layer select fields so each layer only emits its
                # own projection. The caller-supplied ``sql_select_fields``
                # (passed by ``build_sql_from_plan``) is only used for the
                # first source-bound layer.
                (
                    layer_sql_select_fields,
                    layer_has_column_assignments,
                ) = self._collect_select_fields_from_sql_ops(layer_ops, input_columns)
                layer_input_columns = input_columns
                input_columns = self._layer_output_columns(layer_ops, input_columns)
                if is_first and first_layer_from_source is None:
                    effective_select_fields = sql_select_fields
                    effective_has_assignments = has_column_assignments
                else:
                    effective_select_fields = layer_sql_select_fields
                    effective_has_assignments = layer_has_column_assignments
                effective_select_fields = list(effective_select_fields or [])
                taken_names.update(input_columns or [])
                taken_names.update(
                    name
                    for name in (projection_name(f) for f in effective_select_fields)
                    if name
                )
                projects = bool(effective_select_fields) and not effective_has_assignments
                is_last = layer_idx == last_idx

                # The preserved order's position column, carried through an
                # explicit projection of an inner layer.
                carried = [
                    name
                    for name, _ in (preserved_orderby or [])
                    if isinstance(name, Field) and name.name in hidden_columns
                ]
                group_position = None
                if layer_has_agg:
                    hidden_columns = []
                    if not is_last or not layer_agg.sort:
                        group_position = unique_name(
                            "__group_pos__", taken_names
                        )
                        if not is_last:
                            hidden_columns.append(group_position)
                elif projects:
                    hidden_columns = []
                    if not is_last and not layer_orderby:
                        for f in carried:
                            effective_select_fields.append(Field(f.name))
                            hidden_columns.append(f.name)
                    projected = {projection_name(f) for f in effective_select_fields}
                    effective_select_fields.extend(
                        Field(key)
                        for key in index_keys
                        if key not in projected
                        and (keep_hidden_keys or not is_last or key not in hidden_keys)
                    )

                sort_position = None
                if (
                    layer_orderby
                    and not is_last
                    and self._keeps_inner_order(layers[layer_idx + 1])
                ):
                    sort_position = unique_name("__sort_pos__", taken_names)
                    order_sql = build_orderby_clause(
                        layer_orderby,
                        self.quote_char,
                        stable=is_stable_sort(layer_orderby_kind),
                    )
                    effective_select_fields.append(
                        WindowFunction("row_number", alias=sort_position).over(
                            order_by=[_SQLText(order_sql)]
                        )
                    )
                    if not projects:
                        effective_has_assignments = True
                    hidden_columns.append(sort_position)

                carried_position = (
                    self._carried_position()
                    if layer_idx < carry_below and not layer_has_agg
                    else None
                )
                if carried_position is not None:
                    # An outer layer reads the source position from this output
                    name, virtual = carried_position
                    if projects:
                        projected = {projection_name(f) for f in effective_select_fields}
                        if name not in projected:
                            effective_select_fields.append(Field(name))
                    elif virtual and is_first:
                        effective_select_fields.append(Field(name))
                        effective_has_assignments = True

                star_except = None
                if is_last and not projects and not layer_has_agg:
                    excluded = list(hidden_columns)
                    if not keep_hidden_keys:
                        excluded += [key for key in hidden_keys if key not in excluded]
                    if excluded:
                        star_except = excluded
                    hidden_columns = []

                result = self._build_layer(
                    layer_ops,
                    from_source=from_source,
                    is_first_layer=is_first,
                    schema=schema,
                    sql_select_fields=effective_select_fields,
                    has_column_assignments=effective_has_assignments,
                    preserved_orderby=preserved_orderby if not is_first else None,
                    preserved_orderby_kind=(
                        preserved_orderby_kind if not is_first else None
                    ),
                    star_except=star_except,
                    group_position=group_position,
                    expose_group_position=not is_last,
                    input_position=input_position,
                    orderby_tiebreak=orderby_tiebreak,
                    keep_hidden_keys=keep_hidden_keys or not is_last,
                    input_columns=layer_input_columns,
                    passthrough_columns=index_keys + incoming_hidden,
                )
                sql = result.sql
                alias_renames.update(result.renames_introduced)
                if position_scope is not None and position_scope.uses > position_uses:
                    reads.append(layer_idx)

                if layer_has_agg:
                    preserved_orderby = (
                        [(Field(group_position), True)] if not is_last else None
                    )
                    preserved_orderby_kind = None
                    index_keys = layer_agg.key_columns() if layer_agg.as_index else []
                    if not aggregated:
                        # Aggregated rows have no source positions
                        aggregated = True
                        after_aggregation.enter_context(
                            row_position_scope(DEFAULT_ROW_POSITION)
                        )
                    hidden_keys = (
                        layer_agg.hidden_key_columns() if layer_agg.as_index else []
                    )
                elif sort_position is not None:
                    preserved_orderby = [(Field(sort_position), True)]
                    preserved_orderby_kind = None
                elif layer_orderby:
                    preserved_orderby = layer_orderby
                    preserved_orderby_kind = layer_orderby_kind


        return sql, reads

    def _layer_orderby(
        self, layer_ops: List[LazyOp]
    ) -> Tuple[List[Tuple[Any, bool]], Optional[str]]:
        """ORDER BY of a non-aggregating layer and its sort kind."""
        layer_clauses = extract_clauses_from_ops(layer_ops, self.quote_char)
        return layer_clauses.orderby_fields, layer_clauses.orderby_kind

    def _keeps_inner_order(self, layer_ops: List[LazyOp]) -> bool:
        """Whether a layer reads its input's order: it keeps it, breaks sort
        ties by it, or aggregates in order of first appearance."""
        agg = self._extract_special_ops_from_layer(layer_ops)[0]
        if agg is not None:
            return not agg.sort
        return True

    def _build_temp_alias_query(
        self,
        clauses: ExtractedClauses,
        select_fields: List[Expression],
        temp_alias_columns: List[Tuple[str, str]],
        needs_row_order: bool,
    ) -> str:
        """Build SQL with temp alias wrapping (no WHERE subquery needed).

        When row order preservation is needed, we must capture row number
        at the source level, even if there are no WHERE conditions.
        """
        table_source = self.get_table_source()
        row_num_expr = self.get_row_number_expr()
        alias = self._row_order_alias()
        inner_select = ", ".join(
            f.to_sql(quote_char=self.quote_char) for f in select_fields
        )

        if needs_row_order:
            if clauses.where_conditions:
                # Capture row number before WHERE filtering
                rownum_sql = (
                    f"SELECT *, {row_num_expr} AS {alias} FROM {table_source}"
                )

                # Build WHERE on top of row number subquery
                combined = clauses.where_conditions[0]
                for cond in clauses.where_conditions[1:]:
                    combined = combined & cond

                inner_sql = f"SELECT {inner_select}, {alias} FROM ({rownum_sql}) AS __rownum_subq__ WHERE {combined.to_sql(quote_char=self.quote_char)}"
            else:
                # No WHERE but still need row order - simpler structure
                rownum_sql = (
                    f"SELECT *, {row_num_expr} AS {alias} FROM {table_source}"
                )
                inner_sql = f"SELECT {inner_select}, {alias} FROM ({rownum_sql}) AS __rownum_subq__"
        else:
            # No row order needed - use original simple structure
            inner_sql = self.assemble_sql(
                [],
                clauses.where_conditions,
                [],
                None,
                None,
                joins=self.ds._joins,
                distinct=False,
                groupby_fields=[],
                having_condition=None,
            )

            if "SELECT *" in inner_sql:
                inner_sql = inner_sql.replace("SELECT *", f"SELECT {inner_select}", 1)
            else:
                inner_sql = f"SELECT {inner_select} FROM {table_source}"

        # Build outer query to rename temp aliases back
        outer_select = ", ".join(
            f"{self.quote_char}{temp}{self.quote_char} AS {self.quote_char}{orig}{self.quote_char}"
            for temp, orig in temp_alias_columns
        )

        sql_parts = [f"SELECT {outer_select}"]
        sql_parts.append(f"FROM ({inner_sql}) AS __case_subq__")

        if clauses.orderby_fields:
            if needs_row_order:
                # Use the internal row number as tie-breaker (no need for rowNumberInAllBlocks())
                orderby_sql = build_orderby_clause(
                    clauses.orderby_fields, self.quote_char, stable=False
                )
                sql_parts.append(f"ORDER BY {orderby_sql}, {alias} ASC")
            else:
                # Respect user's stable sort setting
                orderby_sql = build_orderby_clause(
                    clauses.orderby_fields,
                    self.quote_char,
                    stable=is_stable_sort(clauses.orderby_kind),
                )
                sql_parts.append(f"ORDER BY {orderby_sql}")
        elif needs_row_order:
            sql_parts.append(f"ORDER BY {alias} ASC")

        if clauses.limit_value is not None:
            sql_parts.append(f"LIMIT {clauses.limit_value}")

        if clauses.offset_value is not None:
            sql_parts.append(f"OFFSET {clauses.offset_value}")

        return "\n".join(sql_parts)

    def assemble_sql(
        self,
        select_fields,
        where_conditions,
        orderby_fields,
        limit_value,
        offset_value,
        joins=None,
        distinct=False,
        groupby_fields=None,
        having_condition=None,
        include_star=None,
        from_source: Optional[str] = None,
        join_positions: Optional[JoinPositions] = None,
    ) -> str:
        """
        Assemble SQL query from given components.

        This is the core SQL assembly method that centralizes SQL building
        logic.

        Args:
            select_fields: Fields to select
            where_conditions: List of WHERE conditions
            orderby_fields: List of (field, ascending) tuples
            limit_value: LIMIT value
            offset_value: OFFSET value
            joins: List of JOIN tuples (ignored when ``from_source`` is set -
                wrapper layers don't carry source-level JOINs)
            distinct: Whether to use DISTINCT
            groupby_fields: GROUP BY fields
            having_condition: HAVING condition
            include_star: If True, use SELECT *, computed_cols. If None, use self.ds._select_star
            from_source: Optional explicit FROM source SQL fragment (e.g.
                ``"(__inner_sql__) AS __subq1__"`` or ``"__df__"``). When ``None``
                the FROM clause is derived from ``self.ds._table_function`` /
                ``self.ds.table_name`` (legacy source-bound behaviour).
            join_positions: The JOIN sides read with their row positions;
                the rows are ordered by them in place of ``orderby_fields``,
                and ``*`` leaves them out.

        Returns:
            SQL query string
        """
        # Check if we need a subquery for stable sort with WHERE
        # When both WHERE and stable ORDER BY exist, rowNumberInAllBlocks() would give
        # post-filter row numbers, not original row numbers. We need a subquery to preserve
        # the original row order.
        needs_stable_sort = orderby_fields and is_stable_sort(self.ds._orderby_kind)
        # A labelled source's positions are taken before the WHERE already.
        needs_subquery_for_stable = (
            needs_stable_sort
            and where_conditions
            and not groupby_fields
            and not joins
            and self.position_column is None
        )
        use_star = include_star if include_star is not None else self.ds._select_star
        # DISTINCT would compare the position column too; keep each row's
        # first occurrence in position order instead, as pandas does.
        dedupe_by_position = (
            distinct and self.position_column is not None and not groupby_fields
        )
        if dedupe_by_position:
            distinct = False

        if needs_subquery_for_stable:
            # Use stable sort subquery
            clauses = ExtractedClauses(
                where_conditions=where_conditions,
                orderby_fields=orderby_fields,
                orderby_kind=self.ds._orderby_kind,
                limit_value=limit_value,
                offset_value=offset_value,
            )
            return self.build_sql_with_stable_sort_subquery(
                clauses, select_fields, distinct, include_star=use_star
            )

        parts = []
        if from_source is not None or not joins:
            join_positions = None
        star = "*"
        if join_positions is not None:
            hidden = ", ".join(
                format_identifier(c, self.quote_char) for c in join_positions.columns
            )
            star = f"* EXCEPT ({hidden})"

        # SELECT (with optional DISTINCT)
        distinct_keyword = "DISTINCT " if distinct else ""
        if select_fields:
            fields_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char, with_alias=True)
                for f in select_fields
            )
            # Don't use SELECT * with GROUP BY - only groupby columns and aggregates are valid
            if use_star and not groupby_fields:
                parts.append(f"SELECT {distinct_keyword}{star}, {fields_sql}")
            else:
                parts.append(f"SELECT {distinct_keyword}{fields_sql}")
        else:
            parts.append(f"SELECT {distinct_keyword}{star}")

        # FROM clause
        if from_source is not None:
            # Caller supplied an explicit source (wrapper layer or DataFrame
            # source). JOINs are NOT propagated through wrappers - they only
            # belong to the original table reference.
            parts.append(f"FROM {from_source}")
        elif self.ds._table_function:
            # Handle table function objects
            if not hasattr(self.ds._table_function, "to_sql"):
                table_sql = str(self.ds._table_function)
            elif join_positions is not None:
                table_sql = join_positions.sources[0]
            elif joins:
                table_sql = self.ds._table_function.to_sql()
            else:
                table_sql = self.get_table_source()
            # Add alias when joins are present (required by ClickHouse for disambiguation)
            if joins:
                alias = self.ds._get_table_alias()
                parts.append(
                    f"FROM {table_sql} AS {format_identifier(alias, self.quote_char)}"
                )
            else:
                parts.append(f"FROM {table_sql}")
        elif self.ds.table_name:
            parts.append(f"FROM {self.quote_char}{self.ds.table_name}{self.quote_char}")

        # JOIN clauses (only when using the source-bound FROM path)
        if joins and from_source is None:
            for i, (other_ds, join_type, join_condition) in enumerate(joins, 1):
                source = join_positions.sources[i] if join_positions else None
                parts.append(
                    self._build_join_clause(
                        other_ds, join_type, join_condition, source=source
                    )
                )

        # WHERE
        if where_conditions:
            combined = where_conditions[0]
            for cond in where_conditions[1:]:
                combined = combined & cond
            parts.append(f"WHERE {combined.to_sql(quote_char=self.quote_char)}")

        # GROUP BY
        if groupby_fields:
            groupby_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char) for f in groupby_fields
            )
            parts.append(f"GROUP BY {groupby_sql}")

        # HAVING
        if having_condition:
            having_sql = having_condition.to_sql(quote_char=self.quote_char)
            parts.append(f"HAVING {having_sql}")

        # ORDER BY (stable sort if kind='stable' or 'mergesort', matching pandas behavior)
        if join_positions is not None:
            parts.append(f"ORDER BY {', '.join(join_positions.order)}")
        elif orderby_fields:
            # Check for special row order marker (must be a string, not a Field object)
            first_field = orderby_fields[0][0]
            if (
                len(orderby_fields) == 1
                and isinstance(first_field, str)
                and first_field == "__rowNumberInAllBlocks__"
            ):
                # Special case: use appropriate row number expression for row order preservation
                row_num_expr = self.get_row_number_expr()
                parts.append(f"ORDER BY {row_num_expr}")
            else:
                orderby_sql = build_orderby_clause(
                    orderby_fields,
                    self.quote_char,
                    stable=is_stable_sort(self.ds._orderby_kind),
                )
                parts.append(f"ORDER BY {orderby_sql}")

        limit_by = self._build_limit_by_clause()
        if dedupe_by_position:
            if select_fields and not use_star:
                by = ", ".join(
                    format_identifier(projection_name(f), self.quote_char)
                    if projection_name(f)
                    else f.to_sql(quote_char=self.quote_char)
                    for f in select_fields
                )
            else:
                position = format_identifier(self.position_column, self.quote_char)
                by = f"* EXCEPT ({position})"
            limit_by = f"LIMIT 1 BY {by}"
        if limit_by and not orderby_fields and self.position_column is not None:
            # The first occurrence of each key is the first in source order
            parts.append(f"ORDER BY {self.get_row_number_expr()}")
        if limit_by:
            parts.append(limit_by)

        # LIMIT
        if limit_value is not None:
            parts.append(f"LIMIT {limit_value}")

        # OFFSET
        if offset_value is not None:
            parts.append(f"OFFSET {offset_value}")

        return " ".join(parts)

    def build_dataframe_sql(
        self,
        df: pd.DataFrame,
        plan: "QueryPlan",
        schema: Dict[str, str] = None,
    ) -> str:
        """Build SQL with the frame bound as __df__ and _row_id for row position."""
        self.reads_dataframe = True
        with row_position_scope("_row_id"):
            return self._build_sql_for_dataframe(df, plan, schema)

    def execute_sql_on_dataframe(
        self,
        df: pd.DataFrame,
        plan: "QueryPlan",
        schema: Dict[str, str] = None,
    ) -> pd.DataFrame:
        """
        Execute a SQL segment on an existing DataFrame using chDB's Python() table function.

        This enables SQL execution on intermediate DataFrames in the pipeline,
        supporting true SQL-Pandas-SQL interleaving.

        Args:
            df: Input DataFrame to query
            plan: QueryPlan for this SQL segment
            schema: Column schema for type-aware SQL generation

        Returns:
            Result DataFrame after SQL execution
        """
        from .executor import get_executor

        sql = self.build_dataframe_sql(df, plan, schema)

        self._logger.debug(
            "  [SQL on DataFrame] Executing: %s",
            sql[:200] + "..." if len(sql) > 200 else sql,
        )

        # Determine if row order preservation is needed
        # Only preserve order when there are WHERE conditions (filter) or explicit ORDER BY
        # For LIMIT-only operations, source provides natural row order
        clauses = extract_clauses_from_ops(plan.sql_ops, self.quote_char)
        # Also need preserve_order for nested queries (plan.layers) since they use _row_id in nested ORDER BY
        has_nested_queries = bool(plan.layers and len(plan.layers) > 1)
        # For SQL on DataFrame, always preserve order unless its a simple LIMIT-only operation
        # Column assignments, select operations, etc. all need deterministic row order
        has_column_assignments = any(
            isinstance(op, LazyColumnAssignment) for op in plan.sql_ops
        )
        is_simple_limit_only = bool(
            clauses.limit_value
            and not clauses.offset_value
            and not clauses.where_conditions
            and not clauses.orderby_fields
            and not plan.groupby_agg
            and not has_column_assignments
            and not has_nested_queries
        )
        needs_order_preservation = not is_simple_limit_only
        # In performance mode, skip order preservation for throughput
        from .config import is_performance_mode as _is_perf_exec

        if _is_perf_exec():
            needs_order_preservation = False
        # Execute via chDB using Python() table function
        executor = get_executor()
        result_df = executor.query_dataframe(
            sql, df, "__df__", preserve_order=needs_order_preservation
        )

        # Without order preservation there is no _row_id to restore the index
        # from. A plain LIMIT keeps the first rows in order, so take their
        # labels from the input (e.g. ds.iloc[1:5].head(2) keeps 1 and 2).
        if (
            is_simple_limit_only
            and not _is_perf_exec()
            and all(
                isinstance(op, LazyRelationalOp) and op.op_type in ("LIMIT", "SELECT")
                for op in plan.sql_ops
            )
        ):
            result_df.index = df.index[: len(result_df)]

        # Handle empty column selection: return DataFrame with 0 columns but correct row count
        if getattr(plan, "_empty_column_select", False):
            # Remove _row_id and return empty column DataFrame
            result_df = result_df.drop(columns=["_row_id"], errors="ignore")
            # Return DataFrame with correct index but no columns
            return result_df[[]]

        # Handle GroupBy SQL pushdown: set group keys as index
        # Exception: when as_index=False, keep columns as regular columns (matching Pandas behavior)
        # In performance mode, skip set_index -- group keys stay as columns
        from .config import is_performance_mode as _is_perf

        if plan.groupby_agg and not _is_perf():
            result_df = plan.groupby_agg.restore_input_dtypes(
                result_df, df, plan.columns_recomputed_around_aggregation()
            )
            if plan.groupby_agg.groupby_cols:
                result_df = plan.groupby_agg.set_group_index(result_df)

        # Convert flat column names to MultiIndex for pandas compatibility
        # Only needed when ANY column has multiple aggregation functions (e.g., agg({'col': ['sum', 'mean']}))
        # When each column has single func, pandas returns flat column names, so we should too
        # In performance mode, skip MultiIndex conversion -- keep flat column names
        if (
            not _is_perf()
            and plan.groupby_agg
            and plan.groupby_agg.agg_dict is not None
            and isinstance(plan.groupby_agg.agg_dict, dict)
        ):
            is_single_col_agg = getattr(plan.groupby_agg, "single_column_agg", False)
            has_any_multi_func = any(
                isinstance(f, (list, tuple)) for f in plan.groupby_agg.agg_dict.values()
            )

            # Only convert to MultiIndex when there are multiple funcs per column
            if not is_single_col_agg and has_any_multi_func:
                col_rename_map = {}
                for col, funcs in plan.groupby_agg.agg_dict.items():
                    if isinstance(funcs, str):
                        funcs = [funcs]
                    for func in funcs:
                        flat_name = f"{col}_{func}"
                        if flat_name in result_df.columns:
                            col_rename_map[flat_name] = (col, func)

                if col_rename_map:
                    new_columns = []
                    for c in result_df.columns:
                        if c in col_rename_map:
                            new_columns.append(col_rename_map[c])
                        else:
                            new_columns.append((c, ""))
                    result_df.columns = pd.MultiIndex.from_tuples(new_columns)
                    self._logger.debug("  Converted flat columns to MultiIndex")

        # Apply dtype corrections for SQL results (e.g., abs() on signed integers)
        # In performance mode, skip dtype corrections -- let SQL return native dtypes
        if not _is_perf():
            result_df = self._apply_sql_dtype_corrections(result_df, df, plan)

        # Fix where/mask with other=None dtype: pandas converts non-nullable int to float64
        # when NaN is introduced, but chDB SQL returns nullable Int64 with <NA>.
        # Only convert if the original input column was non-nullable integer (numpy int64).
        # If the input was already nullable Int64, keep it as Int64 (it can hold NA natively).
        if plan.where_ops:
            has_null_where = any(op.other is None for op in plan.where_ops)
            if has_null_where:
                for col in result_df.columns:
                    if col in df.columns and result_df[col].isna().any():
                        input_dtype = df[col].dtype
                        result_dtype = result_df[col].dtype
                        # Only convert if input was non-nullable int and result is nullable Int
                        if (not pd.api.types.is_extension_array_dtype(input_dtype)
                                and pd.api.types.is_integer_dtype(input_dtype)
                                and pd.api.types.is_integer_dtype(result_dtype)):
                            result_df[col] = result_df[col].astype('float64')

        return result_df

    def _apply_sql_dtype_corrections(
        self,
        result_df: pd.DataFrame,
        input_df: pd.DataFrame,
        plan: "QueryPlan",
    ) -> pd.DataFrame:
        """
        Apply dtype corrections for SQL results where chDB returns different types than pandas.

        Uses the centralized DtypeCorrectionRegistry to apply corrections based on
        configurable rules. This handles various dtype mismatches:
        - abs(): unsigned → signed for signed int input
        - sign(): int8 → preserve input type
        - pow(): float64 → int for integer input
        - arithmetic ops: type width preservation
        - And more...

        Args:
            result_df: Result DataFrame from SQL execution
            input_df: Input DataFrame (for dtype lookup)
            plan: QueryPlan with operation metadata

        Returns:
            DataFrame with corrected dtypes
        """
        from .dtype_correction import dtype_registry

        # Extract operations that may need correction from the plan
        operations = dtype_registry.extract_operations_from_plan(plan, input_df)

        if not operations:
            return result_df

        # Apply corrections using the registry
        return dtype_registry.apply_corrections_to_dataframe(
            result_df, input_df, operations
        )

    def _build_sql_for_dataframe(
        self,
        df: pd.DataFrame,
        plan: "QueryPlan",
        schema: Dict[str, str] = None,
    ) -> str:
        """
        Build SQL query for executing on a DataFrame via Python() table function.

        Row order preservation is handled by connection.query_df with preserve_order=True,
        so this method builds simple SQL without explicit row ordering logic.

        Handles nested LIMIT-WHERE patterns: When we have patterns like
        [:50][>60][:10][>75], we need nested subqueries to maintain Pandas semantics.

        Args:
            df: Input DataFrame (used for schema info)
            plan: QueryPlan for this SQL segment
            schema: Column schema

        Returns:
            SQL query string using Python() table function
        """
        schema = schema or {}

        # Plans that contain LazyGroupByAgg / LazyWhere / LazyMask (or have
        # >1 layer) go through the unified ``_build_layered_sql`` pipeline
        # with ``__df__`` as the FROM source. ``_build_layer`` correctly
        # splits WHEREs by GROUP BY position (pre-agg -> WHERE, post-agg
        # -> HAVING) and renames aggregation temp aliases back in SQL,
        # neither of which the legacy single-layer inline path below does.
        needs_layered_pipeline = plan.groupby_agg is not None or (
            bool(plan.layers)
            and (len(plan.layers) > 1 or bool(plan.where_ops))
        )
        if needs_layered_pipeline:
            assert plan.layers, "a GROUP BY plan must carry its op in plan.layers"
            sql_select_fields, has_column_assignments = (
                self._collect_select_fields_from_sql_ops(plan.sql_ops)
            )
            return self._build_layered_sql(
                plan.layers,
                sql_select_fields,
                plan.alias_renames,
                schema,
                has_column_assignments,
                first_layer_from_source="__df__",
                source_columns=list(df.columns),
            )

        # Extract clauses for simple/single layer case
        clauses = extract_clauses_from_ops(plan.sql_ops, self.quote_char)

        # Handle CASE WHEN ops (these apply to final result)
        select_fields = []

        # Track temp alias mapping for where_ops (CASE WHEN)
        # chDB has alias conflict quirks: if a CASE WHEN uses "col" as alias and
        # later expressions reference "col", they use the aliased value instead of original.
        # Solution: use temp aliases (__tmp_col__) then rename back with outer subquery.
        where_temp_alias_map = {}  # temp_alias -> original_col

        if plan.where_ops:
            all_columns = list(df.columns)
            taken = set(all_columns)
            for col in all_columns:
                col_type = schema.get(col, str(df[col].dtype))
                temp_alias = unique_name(f"__tmp_{col}__", taken)
                case_expr = CaseWhenExpr(
                    col, plan.where_ops, self.quote_char, col_type, alias=temp_alias
                )
                select_fields.append(case_expr)
                where_temp_alias_map[temp_alias] = col

        # Pre-calculate column assignments and override columns for use in multiple places
        # This is needed to detect when WHERE references columns that will be overridden
        _all_column_assignments = [
            op
            for op in plan.sql_ops
            if isinstance(op, LazyColumnAssignment) and op.can_push_to_sql()
        ]
        _df_columns_set = set(df.columns)
        _override_columns = {
            op.column for op in _all_column_assignments if op.column in _df_columns_set
        }

        # Analyze WHERE conditions and their relationship with column assignments
        # We need to identify which WHERE conditions come BEFORE assignments (need subquery)
        # vs which come AFTER assignments (should use assigned values)
        _where_conditions_before_assign = []  # These go in subquery
        _where_conditions_after_assign = []  # These go in outer query

        if _override_columns and clauses.where_conditions:
            # Find the index of the first ASSIGN that overrides a column
            first_conflicting_assign_idx = -1
            for i, op in enumerate(plan.sql_ops):
                if isinstance(op, LazyColumnAssignment) and op.can_push_to_sql():
                    if op.column in _override_columns:
                        first_conflicting_assign_idx = i
                        break

            if first_conflicting_assign_idx >= 0:
                # Categorize each WHERE condition based on its position relative to the assignment
                where_op_indices = []
                for i, op in enumerate(plan.sql_ops):
                    if (
                        isinstance(op, LazyRelationalOp)
                        and op.op_type == "WHERE"
                        and op.condition
                    ):
                        # Check if this WHERE references any override columns
                        refs = self._extract_column_references(op.condition)
                        if refs & _override_columns:
                            where_op_indices.append((i, op.condition))

                for where_idx, cond in where_op_indices:
                    if where_idx < first_conflicting_assign_idx:
                        # WHERE comes BEFORE the assignment - needs subquery
                        _where_conditions_before_assign.append(cond)
                    else:
                        # WHERE comes AFTER the assignment - use in outer query
                        _where_conditions_after_assign.append(cond)

        _where_references_overrides = bool(_where_conditions_before_assign)

        # Determine SELECT clause
        # Priority: empty column select -> CASE WHEN fields -> explicit column selection -> *
        if clauses.empty_column_select:
            # Empty column selection: df[[]] - return DataFrame with 0 columns
            # We use _row_id for row tracking (built-in virtual column in chDB v4.0.0b5+)
            select_sql = "_row_id"
            # Mark that we want to return empty columns (handled in post-processing)
            plan._empty_column_select = True
        elif select_fields:
            select_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char, with_alias=True)
                for f in select_fields
            )
            # No need to add _row_id here - connection.query_df handles it automatically
        elif clauses.select_fields:
            select_fields, include_star = self._collect_select_fields_from_sql_ops(
                plan.sql_ops, list(df.columns)
            )
            fields_sql = ", ".join(
                f.to_sql(quote_char=self.quote_char, with_alias=True)
                for f in select_fields
            )
            select_sql = f"*, {fields_sql}" if include_star else fields_sql
        else:
            select_sql = "*"

        # Note: DISTINCT and LIMIT 1 BY are NOT applied here for DataFrame SQL
        # execution. For DataFrame sources, LazyDistinct handles dedup via pandas
        # to preserve index information. DISTINCT/LIMIT 1 BY are only used in
        # first-segment SQL (from file/table) and in to_sql() output.

        # Standard case: Build simple SQL - row order is preserved by executor
        from_sql = "__df__"

        # If we have temp aliases from where_ops, wrap in subquery to rename back
        if where_temp_alias_map:
            # Inner query with temp aliases
            inner_parts = [f"SELECT {select_sql}", f"FROM {from_sql}"]

            # WHERE clause
            if clauses.where_conditions:
                combined = clauses.where_conditions[0]
                for cond in clauses.where_conditions[1:]:
                    combined = combined & cond
                inner_parts.append(
                    f"WHERE {combined.to_sql(quote_char=self.quote_char)}"
                )

            inner_sql = " ".join(inner_parts)

            # Outer query to rename temp aliases back to original names
            outer_select = ", ".join(
                f"{self.quote_char}{temp}{self.quote_char} AS {self.quote_char}{orig}{self.quote_char}"
                for temp, orig in where_temp_alias_map.items()
            )
            # _row_id is added automatically by connection.query_df
            parts = [f"SELECT {outer_select}", f"FROM ({inner_sql}) AS __case_subq__"]
        elif _where_references_overrides:
            # WHERE conditions that come BEFORE column assignment need to use original column values
            # Put these in a subquery, then apply column assignment in outer query
            # WHERE conditions that come AFTER should be applied to the final result
            combined_before = _where_conditions_before_assign[0]
            for cond in _where_conditions_before_assign[1:]:
                combined_before = combined_before & cond
            inner_sql = f"SELECT * FROM {from_sql} WHERE {combined_before.to_sql(quote_char=self.quote_char)}"
            parts = [f"SELECT {select_sql}", f"FROM ({inner_sql}) AS __where_subq__"]
            # Remove the "before" conditions from clauses.where_conditions, keep only "after"
            # clauses.where_conditions may contain all conditions, so we need to replace it
            clauses.where_conditions = _where_conditions_after_assign
        else:
            parts = [f"SELECT {select_sql}", f"FROM {from_sql}"]

        # WHERE clause (skip if already applied in subquery above)
        if clauses.where_conditions:
            combined = clauses.where_conditions[0]
            for cond in clauses.where_conditions[1:]:
                combined = combined & cond
            parts.append(f"WHERE {combined.to_sql(quote_char=self.quote_char)}")

        # ORDER BY clause
        # Use chDB's built-in _row_id virtual column (available in v4.0.0b5+) to preserve row order
        # This is explicitly added here rather than relying solely on connection.query_df
        # to ensure consistent behavior across all platforms
        if clauses.orderby_fields:
            # Build ORDER BY without stable sort modifier
            orderby_sql = build_orderby_clause(
                clauses.orderby_fields, self.quote_char, stable=False
            )
            parts.append(f"ORDER BY {orderby_sql}")
        elif clauses.where_conditions:
            # No explicit ORDER BY but has WHERE: preserve original row order
            # For LIMIT-only operations without WHERE, ORDER BY is not needed - source provides natural order
            # In performance mode, skip ORDER BY _row_id for throughput
            from .config import is_performance_mode as _is_perf_mode2

            if not _is_perf_mode2():
                parts.append("ORDER BY _row_id")

        # LIMIT clause
        if clauses.limit_value is not None:
            parts.append(f"LIMIT {clauses.limit_value}")

        # OFFSET clause
        if clauses.offset_value is not None:
            parts.append(f"OFFSET {clauses.offset_value}")

        return " ".join(parts)

    def _check_limit_before_where(self, ops: List[LazyOp]) -> bool:
        """
        Check if LIMIT appears before WHERE in the ops list.

        This is important for Pandas semantics: df[:n][cond] means
        "take first n rows, then filter" which differs from SQL's
        "filter, then take first n rows".

        Args:
            ops: List of lazy operations

        Returns:
            True if LIMIT appears before any WHERE in the list
        """
        from .lazy_ops import LazyRelationalOp

        limit_idx = None
        where_idx = None

        for i, op in enumerate(ops):
            if isinstance(op, LazyRelationalOp):
                if op.op_type == "LIMIT" and limit_idx is None:
                    limit_idx = i
                elif op.op_type == "WHERE" and where_idx is None:
                    where_idx = i

        # LIMIT before WHERE if both exist and LIMIT comes first
        if limit_idx is not None and where_idx is not None:
            return limit_idx < where_idx

        return False

