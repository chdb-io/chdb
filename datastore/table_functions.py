"""
ClickHouse Table Functions - Unified interface for different data sources.

This module provides Python wrappers for ClickHouse table functions,
supporting various data sources with their specific capabilities and settings.
"""

import json
import os
import threading
from urllib.parse import urlsplit
from typing import TYPE_CHECKING, Dict, Any, List, Optional, Sequence
from abc import ABC, abstractmethod
from .exceptions import DataStoreError
from .utils import format_identifier

if TYPE_CHECKING:
    import pandas as pd


class TableFunction(ABC):
    """
    Base class for ClickHouse table functions.

    Each table function wraps a ClickHouse table function like file(), s3(), etc.
    """

    # Whether the source reads files (local or object storage). pandas labels
    # the rows it reads from a file by their position; database tables and
    # generated rows have no such labels, and results from them get a fresh
    # RangeIndex.
    reads_files = False

    # Formats whose rows have positions in the file (see row_position_source):
    # Parquet, whose reader numbers its rows, and formats read row by row.
    # ORC prunes stripes by filters; Arrow, Native and Values are not
    # verified, so their rows have no positions.
    _POSITION_FORMATS = (
        "parquet",
        "avro",
        "tskv",
        "json",
        "jsonl",
        "ndjson",
        "jsonlines",
        "jsoneachrow",
        "jsoncompacteachrow",
        "csv",
        "csvwithnames",
        "csvwithnamesandtypes",
        "tsv",
        "tsvwithnames",
        "tsvwithnamesandtypes",
        "tabseparated",
        "tabseparatedwithnames",
        "tabseparatedwithnamesandtypes",
        "customseparated",
        "customseparatedwithnames",
        "customseparatedwithnamesandtypes",
        "rowbinarywithnamesandtypes",
    )
    _COMPRESSION_SUFFIXES = (".gz", ".gzip", ".zst", ".zstd", ".bz2", ".xz", ".lz4", ".br", ".deflate")

    def __init__(self, **kwargs):
        """Initialize table function with parameters."""
        self.params = kwargs
        self.settings: Dict[str, Any] = {}

    @property
    @abstractmethod
    def can_read(self) -> bool:
        """Whether this table function supports reading."""
        pass

    @property
    @abstractmethod
    def can_write(self) -> bool:
        """Whether this table function supports writing."""
        pass

    @abstractmethod
    def to_sql(self, quote_char: str = '"') -> str:
        """Generate SQL for the table function."""
        pass

    def with_settings(self, **settings) -> "TableFunction":
        """
        Add format-specific settings to the table function.

        Args:
            **settings: Format-specific settings (e.g., format_csv_delimiter='|')

        Returns:
            self for chaining
        """
        self.settings.update(settings)
        return self

    def _format_param(self, value: Any) -> str:
        """Format parameter value for SQL."""
        if value is None:
            return "NULL"
        elif isinstance(value, bool):
            return "1" if value else "0"
        elif isinstance(value, str):
            # Escape backslashes before single quotes in ClickHouse literals.
            escaped = value.replace("\\", "\\\\").replace("'", "''")
            return f"'{escaped}'"
        elif isinstance(value, (int, float)):
            return str(value)
        else:
            return f"'{str(value)}'"

    def _build_settings_clause(self) -> str:
        """Build SETTINGS clause if settings are present."""
        if not self.settings:
            return ""

        settings_parts = []
        for key, value in self.settings.items():
            if isinstance(value, str):
                escaped = value.replace("\\", "\\\\").replace("'", "''")
                settings_parts.append(f"{key}='{escaped}'")
            else:
                settings_parts.append(f"{key}={value}")

        return " SETTINGS " + ", ".join(settings_parts)

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        """
        Check if this table function preserves row order with given format settings.

        Override in subclasses to indicate when row order is guaranteed to be preserved.
        By default, returns False (conservative assumption).

        Args:
            format_settings: Format settings dictionary (e.g., input_format_parquet_preserve_order)

        Returns:
            True if row order is guaranteed to be preserved, False otherwise
        """
        return False

    def _row_number_format(self) -> Optional[str]:
        """
        The (lower-case) format this file source is read in, given or, as
        ClickHouse detects it when omitted, from the file name extension
        after a compression suffix; None when unknown or not a file source.
        """
        if not self.reads_files:
            return None
        format_name = self.params.get("format")
        if not format_name:
            from .uri_parser import _infer_format_from_path

            location = self._location_path()
            stem, ext = os.path.splitext(location)
            if ext.lower() in self._COMPRESSION_SUFFIXES:
                location = stem
            format_name = _infer_format_from_path(location)
        return format_name.lower() if format_name else None

    def _location_path(self) -> str:
        """
        The path of the file this source reads: a URL's host and path,
        without its query string or fragment, or a local path as given (in
        which ``?`` is a glob character).
        """
        location = str(
            self.params.get("path") or self.params.get("url") or self.params.get("uri") or ""
        )
        if "://" in location:
            parts = urlsplit(location)
            return parts.netloc + parts.path
        return location

    def has_row_positions(self, columns: List[str]) -> bool:
        """
        Whether the rows read from this source have positions in the file,
        which pandas labels them by. ``columns`` are the source's columns.

        Only single files in ``_POSITION_FORMATS`` qualify; the rows of a
        glob (``*``, ``?``, ``{a,b}``, ``{1..9}`` in the path) are not
        numbered across its files. A Parquet column named ``_row_number``
        hides the reader's virtual column, so such a file has no positions
        either.
        """
        format_name = self._row_number_format()
        return (
            format_name in self._POSITION_FORMATS
            and not (format_name == "parquet" and "_row_number" in columns)
            and not any(char in self._location_path() for char in "*?{")
        )

    def _file_order_settings(self) -> List[str]:
        """Settings under which this file source returns rows in file order."""
        if self._row_number_format() == "parquet":
            return ["input_format_parquet_preserve_order=1"]
        # Rows are parsed in order but spread over threads after the read
        return ["parallelize_output_from_storages=0"]

    def ordered_source(self, quote_char: str = '"') -> str:
        """SQL reading this file source with its rows in file order."""
        settings = ", ".join(self._file_order_settings())
        return f"(SELECT * FROM {self.to_sql(quote_char)} SETTINGS {settings})"

    def row_position_source(
        self, column: str, quote_char: str = '"', nullable: bool = False
    ) -> str:
        """
        SQL reading this source in file order with each row's position in
        the file as ``column`` (the source must have row positions).
        ``nullable`` makes the position Nullable, so an outer JOIN fills it
        with NULL rather than 0 for a row this source has no match for.

        Parquet takes the position from the reader's ``_row_number``: chDB
        moves outer filters into the Parquet reader (PREWHERE, row-group
        pruning), past any function the subquery computes. Other formats
        number the rows of their single ordered stream with
        ``rowNumberInAllBlocks()``, which the query must evaluate before
        any filter, sort or limit (``row_position_query_settings``); their
        ``_row_number`` is wrong for a header file under parallel parsing.
        """
        name = format_identifier(column, quote_char)
        settings = self._file_order_settings()
        if self._row_number_format() == "parquet":
            position = "_row_number"
        else:
            position = "rowNumberInAllBlocks()"
        if nullable:
            position = f"toNullable({position})"
        return (
            f"(SELECT *, {position} AS {name} "
            f"FROM {self.to_sql(quote_char)} SETTINGS {', '.join(settings)})"
        )

    def row_position_query_settings(self) -> List[str]:
        """
        Settings the query reading ``row_position_source`` needs: plan
        optimizations would evaluate ``rowNumberInAllBlocks()`` after a
        sort and limit above it (query_plan_execute_functions_after_sorting)
        or after other steps they move past it.
        """
        if self._row_number_format() == "parquet":
            return []
        return ["query_plan_enable_optimizations=0"]


class SubqueryTableFunction(TableFunction):
    """
    Wraps a raw SQL subquery as a table source.

    Used for UNION ALL and other composite SQL expressions, and for either
    side of a JOIN whose pipeline has lazy ops. ``alias`` is the table alias
    JOIN clauses and conditions use for it; ``source_tables`` lists the
    ``(database, table)`` pairs the subquery reads; ``query_settings`` are
    settings a query reading the subquery needs at its top level.
    """

    def __init__(
        self,
        sql: str,
        alias: Optional[str] = None,
        source_tables=(),
        query_settings=(),
    ):
        super().__init__()
        self._sql = sql
        self.alias = alias
        self.source_tables = frozenset(source_tables)
        self.query_settings = list(query_settings)

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False

    def to_sql(self, quote_char: str = '"') -> str:
        return f"({self._sql})"


class FileTableFunction(TableFunction):
    """
    Wrapper for file() table function.

    Supports reading from and writing to local files.

    Parameters:
        path: File path relative to user_files_path (supports glob patterns)
        format: File format (optional, auto-detected if not provided)
        structure: Optional table structure 'column1 Type1, column2 Type2, ...'
        compression: Optional compression method (gzip, zstd, etc.)

    Example:
        >>> tf = FileTableFunction(path="data.csv", format="CSV",
        ...                        structure="id UInt32, name String")
        >>> tf.to_sql()
        "file('data.csv', 'CSV', 'id UInt32, name String')"

        >>> # Format auto-detection
        >>> tf = FileTableFunction(path="data.parquet")
        >>> tf.to_sql()
        "file('data.parquet')"
    """

    reads_files = True

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def read_categorical_parquet(self, keys: Sequence[str]) -> Optional["pd.DataFrame"]:
        """Use Arrow for a local Parquet group key with a stored dictionary."""
        from .config import is_performance_mode

        path = self.params.get("path")
        if (
            self._row_number_format() != "parquet"
            or self.params.get("structure")
            or self.params.get("compression")
            or is_performance_mode()
            or not path
            or any(char in os.fspath(path) for char in "*?{")
            or not os.path.isfile(path)
        ):
            return None

        from pyarrow import ArrowInvalid, types
        from pyarrow.parquet import ParquetFile

        try:
            parquet = ParquetFile(path)
        except (ArrowInvalid, OSError):
            # Let ClickHouse report errors from the original file source.
            return None

        with parquet:
            if not any(
                field.name in keys and types.is_dictionary(field.type)
                for field in parquet.schema_arrow
            ):
                return None
            # The dictionary can include unseen labels. Read it along
            # with the values so pandas keeps category order and observed.
            table = parquet.read()

        # Keep physical columns and row positions as the SQL reader does:
        # pandas' column dtypes (nullable integers, ...), but not its index.
        pandas_metadata = table.schema.pandas_metadata
        if pandas_metadata is not None:
            pandas_metadata = dict(pandas_metadata, index_columns=[])
            table = table.replace_schema_metadata(
                {**table.schema.metadata, b"pandas": json.dumps(pandas_metadata).encode()}
            )
        df = table.to_pandas()
        # An unnamed index column keeps its name in the file
        df.columns = table.column_names
        return df

    def to_sql(self, quote_char: str = '"') -> str:
        path = self.params.get("path")
        format_name = self.params.get("format")
        structure = self.params.get("structure")
        compression = self.params.get("compression")

        if not path:
            raise DataStoreError("'path' parameter is required for file()")

        sql_params = [self._format_param(path)]

        # Format is optional - chdb can auto-detect from file extension
        if format_name:
            sql_params.append(self._format_param(format_name))

            # Structure is optional - ClickHouse can infer from data
            if structure:
                sql_params.append(self._format_param(structure))
            elif compression:
                # If compression is specified but not structure, we need a placeholder
                # ClickHouse file() signature: file(path, format, structure, compression)
                # Use 'auto' to let ClickHouse infer structure
                sql_params.append(self._format_param("auto"))

            if compression:
                sql_params.append(self._format_param(compression))

        return f"file({', '.join(sql_params)})"

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        """
        Check if this file table function preserves row order.

        For Parquet files with input_format_parquet_preserve_order=1, row order is preserved.
        For other formats, we conservatively return False.

        Args:
            format_settings: Format settings dictionary

        Returns:
            True if row order is guaranteed to be preserved
        """
        format_name = (self.params.get("format") or "").lower()

        # For Parquet files, check if preserve_order setting is enabled
        if format_name == "parquet":
            if format_settings:
                return (
                    format_settings.get("input_format_parquet_preserve_order", 0) == 1
                )
        return False


class UrlTableFunction(TableFunction):
    """
    Wrapper for url() table function.

    Supports reading from and writing to HTTP(S) URLs.

    Parameters:
        url: HTTP(S) URL to the data
        format: Input/output data format (optional, auto-detected if not provided)
        structure: Optional table structure
        headers: Optional HTTP headers. Recommended: ``dict[str, str]``
            (e.g. ``{"Authorization": "Bearer xxx"}``).
            Legacy formats accepted for backward compatibility:

            - ``list[str]`` of ``'Key: Value'`` strings
            - a single ``'Key: Value'`` string

            Generated as ClickHouse ``headers('Key'='Value', ...)`` and
            placed as the 4th positional argument of ``url()``.

    Example:
        >>> # Auto-detection from URL
        >>> tf = UrlTableFunction(url="https://example.com/data.json")
        >>> tf.to_sql()
        "url('https://example.com/data.json')"

        >>> # Explicit format
        >>> tf = UrlTableFunction(url="https://example.com/data.json",
        ...                       format="JSONEachRow")
        >>> tf.to_sql()
        "url('https://example.com/data.json', 'JSONEachRow')"

        >>> # Headers as dict (recommended)
        >>> tf = UrlTableFunction(url="https://api.example.com/data",
        ...                       format="JSONEachRow",
        ...                       headers={"Authorization": "Bearer xxx"})
        >>> tf.to_sql()
        "url('https://api.example.com/data', 'JSONEachRow', 'auto', headers('Authorization'='Bearer xxx'))"
    """

    reads_files = True

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def to_sql(self, quote_char: str = '"') -> str:
        url = self.params.get("url")
        format_name = self.params.get("format")
        structure = self.params.get("structure")
        headers = self.params.get("headers")

        if not url:
            raise DataStoreError("'url' parameter is required for url()")

        sql_params = [self._format_param(url)]

        has_headers = bool(headers)
        need_structure_slot = structure is not None or has_headers
        need_format_slot = format_name is not None or need_structure_slot

        if need_format_slot:
            sql_params.append(self._format_param(format_name or "auto"))
        if need_structure_slot:
            sql_params.append(self._format_param(structure or "auto"))
        if has_headers:
            sql_params.append(f"headers({self._format_headers(headers)})")

        return f"url({', '.join(sql_params)})"

    def _format_headers(self, headers: Any) -> str:
        """
        Convert ``headers`` into the ``'K1'='V1', 'K2'='V2'`` payload for
        ClickHouse ``headers()``.

        All keys/values are routed through :meth:`_format_param` so that
        embedded single quotes are properly escaped.
        """
        if isinstance(headers, dict):
            items = list(headers.items())
        elif isinstance(headers, list):
            items = [self._parse_header_string(h) for h in headers]
        elif isinstance(headers, str):
            items = [self._parse_header_string(headers)]
        else:
            raise DataStoreError(
                "headers must be dict[str, str], list of 'Key: Value' strings, "
                f"or a single 'Key: Value' string; got {type(headers).__name__}"
            )

        return ", ".join(
            f"{self._format_param(str(k))}={self._format_param(str(v))}"
            for k, v in items
        )

    @staticmethod
    def _parse_header_string(h: Any) -> tuple:
        """Split a ``'Key: Value'`` string into a ``(key, value)`` tuple."""
        if not isinstance(h, str) or ":" not in h:
            raise DataStoreError(
                f"invalid header element {h!r}: expected 'Key: Value' string"
            )
        k, _, v = h.partition(":")
        return k.strip(), v.strip()


class S3TableFunction(TableFunction):
    """
    Wrapper for s3() table function.

    Supports reading from and writing to Amazon S3 and Google Cloud Storage.

    Parameters:
        url: S3 URL (e.g., 'https://bucket.s3.region.amazonaws.com/path/file.csv')
        access_key_id: AWS access key (optional if NOSIGN)
        secret_access_key: AWS secret key (optional if NOSIGN)
        session_token: AWS session token (optional)
        format: Data format (optional, auto-detected if not provided)
        structure: Optional table structure
        compression: Optional compression method
        nosign: Use anonymous access (default: False)

    Example:
        >>> # Public bucket with auto-detection
        >>> tf = S3TableFunction(url="s3://bucket/data.parquet", nosign=True)

        >>> # With credentials and explicit format
        >>> tf = S3TableFunction(url="s3://bucket/data.csv",
        ...                      access_key_id="KEY",
        ...                      secret_access_key="SECRET",
        ...                      format="CSV")
    """

    reads_files = True

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def to_sql(self, quote_char: str = '"') -> str:
        url = self.params.get("url") or self.params.get("path")
        access_key = self.params.get("access_key_id")
        secret_key = self.params.get("secret_access_key")
        session_token = self.params.get("session_token")
        format_name = self.params.get("format")
        structure = self.params.get("structure")
        compression = self.params.get("compression")
        nosign = self.params.get("nosign", False)

        if not url:
            raise DataStoreError("'url' or 'path' parameter is required for s3()")

        sql_params = [self._format_param(url)]

        # Handle authentication
        if nosign:
            sql_params.append("NOSIGN")
        elif access_key and secret_key:
            sql_params.append(self._format_param(access_key))
            sql_params.append(self._format_param(secret_key))
            if session_token:
                sql_params.append(self._format_param(session_token))

        # Format is optional - chdb can auto-detect
        if format_name:
            sql_params.append(self._format_param(format_name))

            # Optional structure
            if structure:
                sql_params.append(self._format_param(structure))

            # Optional compression
            if compression:
                sql_params.append(self._format_param(compression))

        return f"s3({', '.join(sql_params)})"

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        """
        Check if this S3 table function preserves row order.

        For Parquet files with input_format_parquet_preserve_order=1, row order is preserved.

        Args:
            format_settings: Format settings dictionary

        Returns:
            True if row order is guaranteed to be preserved
        """
        format_name = (self.params.get("format") or "").lower()

        if format_name == "parquet":
            if format_settings:
                return (
                    format_settings.get("input_format_parquet_preserve_order", 0) == 1
                )
        return False


class AzureBlobStorageTableFunction(TableFunction):
    """
    Wrapper for azureBlobStorage() table function.

    Supports reading from and writing to Azure Blob Storage.

    Parameters:
        connection_string: Azure connection string
        container: Container name
        path: Blob path (supports glob patterns)
        account_name: Storage account name (optional)
        account_key: Access key (optional)
        format: Data format (optional, auto-detected if not provided)
        structure: Optional table structure
        compression: Optional compression method
    """

    reads_files = True

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def to_sql(self, quote_char: str = '"') -> str:
        connection_string = self.params.get("connection_string")
        container = self.params.get("container")
        path = self.params.get("path", "")
        format_name = self.params.get("format")
        structure = self.params.get("structure")
        compression = self.params.get("compression")

        if not connection_string or not container:
            raise DataStoreError(
                "'connection_string' and 'container' are required for azureBlobStorage()"
            )

        sql_params = [
            self._format_param(connection_string),
            self._format_param(container),
            self._format_param(path),
        ]

        # Format is optional - chdb can auto-detect
        if format_name:
            sql_params.append(self._format_param(format_name))

            if structure:
                sql_params.append(self._format_param(structure))

            if compression:
                sql_params.append(self._format_param(compression))

        return f"azureBlobStorage({', '.join(sql_params)})"


class GcsTableFunction(TableFunction):
    """
    Wrapper for gcs() table function.

    Supports reading from and writing to Google Cloud Storage.

    Parameters:
        url: GCS URL (https://storage.googleapis.com/bucket/path)
        hmac_key: GCS HMAC key (optional if nosign)
        hmac_secret: GCS HMAC secret (optional if nosign)
        format: Data format (optional, auto-detected if not provided)
        structure: Optional table structure
        compression: Optional compression
        nosign: Use anonymous access
    """

    reads_files = True

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def to_sql(self, quote_char: str = '"') -> str:
        url = self.params.get("url") or self.params.get("path")
        hmac_key = self.params.get("hmac_key")
        hmac_secret = self.params.get("hmac_secret")
        format_name = self.params.get("format")
        structure = self.params.get("structure")
        compression = self.params.get("compression")
        nosign = self.params.get("nosign", False)

        if not url:
            raise DataStoreError("'url' or 'path' parameter is required for gcs()")

        sql_params = [self._format_param(url)]

        if nosign:
            sql_params.append("NOSIGN")
        elif hmac_key and hmac_secret:
            sql_params.append(self._format_param(hmac_key))
            sql_params.append(self._format_param(hmac_secret))

        # Format is optional - chdb can auto-detect
        if format_name:
            sql_params.append(self._format_param(format_name))

            if structure:
                sql_params.append(self._format_param(structure))

            if compression:
                sql_params.append(self._format_param(compression))

        return f"gcs({', '.join(sql_params)})"


class HdfsTableFunction(TableFunction):
    """
    Wrapper for hdfs() table function.

    Creates table from files in HDFS.

    Parameters:
        uri: HDFS URI (e.g., 'hdfs://namenode:port/path')
        format: Data format (optional, auto-detected if not provided)
        structure: Optional table structure
        compression: Optional compression method
    """

    reads_files = True

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def to_sql(self, quote_char: str = '"') -> str:
        uri = self.params.get("uri") or self.params.get("path")
        format_name = self.params.get("format")
        structure = self.params.get("structure")
        compression = self.params.get("compression")

        if not uri:
            raise DataStoreError("'uri' or 'path' parameter is required for hdfs()")

        sql_params = [self._format_param(uri)]

        # Format is optional - chdb can auto-detect
        if format_name:
            sql_params.append(self._format_param(format_name))

            if structure:
                sql_params.append(self._format_param(structure))

            if compression:
                sql_params.append(self._format_param(compression))

        return f"hdfs({', '.join(sql_params)})"


class MySQLTableFunction(TableFunction):
    """
    Wrapper for mysql() table function.

    Supports SELECT and INSERT queries on remote MySQL servers.

    Parameters:
        host: MySQL server address (host:port)
        database: Database name
        table: Table name
        user: Username
        password: Password
        replace_query: Replace INSERT with REPLACE (optional)
        on_duplicate_clause: ON DUPLICATE KEY clause (optional)
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        return True  # Remote DB — no meaningful row order, skip rowNumberInAllBlocks

    def to_sql(self, quote_char: str = '"') -> str:
        host = self.params.get("host")
        database = self.params.get("database")
        table = self.params.get("table")
        user = self.params.get("user")
        password = self.params.get("password", "")

        if not all([host, database, table, user]):
            raise DataStoreError(
                "'host', 'database', 'table', and 'user' are required for mysql()"
            )

        sql_params = [
            self._format_param(host),
            self._format_param(database),
            self._format_param(table),
            self._format_param(user),
            self._format_param(password),
        ]

        return f"mysql({', '.join(sql_params)})"


class PostgreSQLTableFunction(TableFunction):
    """
    Wrapper for postgresql() table function.

    Supports SELECT and INSERT queries on remote PostgreSQL servers.

    Parameters:
        host: PostgreSQL server address (host:port)
        database: Database name
        table: Table name (can include schema as 'schema.table')
        user: Username
        password: Password
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        return True  # Remote DB — no meaningful row order, skip rowNumberInAllBlocks

    def to_sql(self, quote_char: str = '"') -> str:
        host = self.params.get("host")
        database = self.params.get("database")
        table = self.params.get("table")
        user = self.params.get("user")
        password = self.params.get("password", "")

        if not all([host, database, table, user]):
            raise DataStoreError(
                "'host', 'database', 'table', and 'user' are required for postgresql()"
            )

        sql_params = [
            self._format_param(host),
            self._format_param(database),
            self._format_param(table),
            self._format_param(user),
            self._format_param(password),
        ]

        return f"postgresql({', '.join(sql_params)})"


class MongoDBTableFunction(TableFunction):
    """
    Wrapper for mongodb() table function.

    Supports SELECT queries on MongoDB collections (read-only).

    Parameters:
        host: MongoDB server address (host:port)
        database: Database name
        collection: Collection name
        user: Username
        password: Password
        structure: Optional table structure
        options: Optional connection options
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False  # MongoDB table function is read-only

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        return True  # Remote DB — no meaningful row order, skip rowNumberInAllBlocks

    def to_sql(self, quote_char: str = '"') -> str:
        host = self.params.get("host")
        database = self.params.get("database")
        collection = self.params.get("collection") or self.params.get("table")
        user = self.params.get("user")
        password = self.params.get("password", "")
        structure = self.params.get("structure")

        if not all([host, database, collection, user]):
            raise DataStoreError(
                "'host', 'database', 'collection', and 'user' are required for mongodb()"
            )

        sql_params = [
            self._format_param(host),
            self._format_param(database),
            self._format_param(collection),
            self._format_param(user),
            self._format_param(password),
        ]

        if structure:
            sql_params.append(self._format_param(structure))

        return f"mongodb({', '.join(sql_params)})"


class RedisTableFunction(TableFunction):
    """
    Wrapper for redis() table function.

    Integrates with Redis key-value store.

    Parameters:
        host: Redis server address (host:port)
        key: Name of the primary-key column in structure
        structure: Table structure 'key Type, v1 Type, ...'
        password: Redis password (optional)
        db_index: Database index (optional, default: 0)
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        return True  # Remote DB — no meaningful row order, skip rowNumberInAllBlocks

    def to_sql(self, quote_char: str = '"') -> str:
        host = self.params.get("host")
        key = self.params.get("key")
        structure = self.params.get("structure")
        password = self.params.get("password")
        db_index = self.params.get("db_index", 0)

        if not all([host, key, structure]):
            raise DataStoreError(
                "'host', 'key', and 'structure' are required for redis()"
            )

        sql_params = [
            self._format_param(host),
            self._format_param(key),
            self._format_param(structure),
        ]

        if password:
            sql_params.append(self._format_param(password))
            sql_params.append(str(db_index))

        return f"redis({', '.join(sql_params)})"


class SQLiteTableFunction(TableFunction):
    """
    Wrapper for sqlite() table function.

    Performs queries on SQLite database (read-only).

    Parameters:
        database_path: Path to SQLite database file
        table: Table name
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False  # SQLite table function is read-only

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        return True  # External DB — no meaningful row order, skip rowNumberInAllBlocks

    def to_sql(self, quote_char: str = '"') -> str:
        database_path = self.params.get("database_path") or self.params.get("path")
        table = self.params.get("table")

        if not all([database_path, table]):
            raise DataStoreError(
                "'database_path' and 'table' are required for sqlite()"
            )

        sql_params = [self._format_param(database_path), self._format_param(table)]

        return f"sqlite({', '.join(sql_params)})"


class RemoteTableFunction(TableFunction):
    """
    Wrapper for remote() / remoteSecure() table functions.

    Accesses remote ClickHouse servers without creating Distributed table.

    Parameters:
        host: Remote server address (host:port) or addresses pattern
        database: Database name
        table: Table name
        user: Username (optional, default: 'default')
        password: Password (optional)
        secure: Use remoteSecure for encrypted connections (default: False)
        sharding_key: Expression for sharding (optional)
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return True

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        """Remote tables have no meaningful original row order.

        Adding rowNumberInAllBlocks() on a remote() source forces a full table
        scan before any WHERE filtering, which is catastrophic for large tables.
        """
        return True

    def to_sql(self, quote_char: str = '"') -> str:
        from .adapters import normalize_clickhouse_connection

        host = self.params.get("host")
        database = self.params.get("database", "default")
        table = self.params.get("table")
        user = self.params.get("user", "default")
        password = self.params.get("password", "")
        secure = self.params.get("secure", False)

        if not all([host, table]):
            raise DataStoreError("'host' and 'table' are required for remote()")

        host, secure = normalize_clickhouse_connection(host, secure)

        func_name = "remoteSecure" if secure else "remote"

        sql_params = [
            self._format_param(host),
            self._format_param(database),
            self._format_param(table),
            self._format_param(user),
            self._format_param(password),
        ]

        return f"{func_name}({', '.join(sql_params)})"


class IcebergTableFunction(TableFunction):
    """
    Wrapper for iceberg() table function.

    Provides read-only interface to Apache Iceberg tables.

    Parameters:
        url: Path to Iceberg table (S3, Azure, HDFS, or local)
        access_key_id: Access key for cloud storage (optional)
        secret_access_key: Secret key for cloud storage (optional)
        format: File format (optional, default: Parquet)
        structure: Optional table structure
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False  # Iceberg is read-only (experimental write in 25.x)

    def to_sql(self, quote_char: str = '"') -> str:
        url = self.params.get("url") or self.params.get("path")
        access_key = self.params.get("access_key_id")
        secret_key = self.params.get("secret_access_key")
        format_name = self.params.get("format")
        structure = self.params.get("structure")

        if not url:
            raise DataStoreError("'url' or 'path' parameter is required for iceberg()")

        sql_params = [self._format_param(url)]

        if access_key and secret_key:
            sql_params.append(self._format_param(access_key))
            sql_params.append(self._format_param(secret_key))

        if format_name:
            sql_params.append(self._format_param(format_name))

        if structure:
            sql_params.append(self._format_param(structure))

        return f"iceberg({', '.join(sql_params)})"


class DeltaLakeTableFunction(TableFunction):
    """
    Wrapper for deltaLake() table function.

    Provides read-only interface to Delta Lake tables.

    Parameters:
        url: Path to Delta Lake table (S3, Azure, or local)
        access_key_id: Access key (optional)
        secret_access_key: Secret key (optional)
        format: File format (optional)
        structure: Optional table structure
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False  # DeltaLake is read-only (experimental write in 25.x)

    def to_sql(self, quote_char: str = '"') -> str:
        url = self.params.get("url") or self.params.get("path")
        access_key = self.params.get("access_key_id")
        secret_key = self.params.get("secret_access_key")

        if not url:
            raise DataStoreError(
                "'url' or 'path' parameter is required for deltaLake()"
            )

        sql_params = [self._format_param(url)]

        if access_key and secret_key:
            sql_params.append(self._format_param(access_key))
            sql_params.append(self._format_param(secret_key))

        return f"deltaLake({', '.join(sql_params)})"


class HudiTableFunction(TableFunction):
    """
    Wrapper for hudi() table function.

    Provides read-only interface to Apache Hudi tables.

    Parameters:
        url: Path to Hudi table in S3
        access_key_id: AWS access key (optional)
        secret_access_key: AWS secret key (optional)
        format: File format (optional)
        structure: Optional table structure
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False  # Hudi is read-only

    def to_sql(self, quote_char: str = '"') -> str:
        url = self.params.get("url") or self.params.get("path")
        access_key = self.params.get("access_key_id")
        secret_key = self.params.get("secret_access_key")

        if not url:
            raise DataStoreError("'url' or 'path' parameter is required for hudi()")

        sql_params = [self._format_param(url)]

        if access_key and secret_key:
            sql_params.append(self._format_param(access_key))
            sql_params.append(self._format_param(secret_key))

        return f"hudi({', '.join(sql_params)})"


class NumbersTableFunction(TableFunction):
    """
    Wrapper for numbers() table function.

    Returns a table with single 'number' column containing integers.

    Parameters:
        start: Start number (optional, if only one param provided, it's count from 0)
        count: Number of values to generate
        step: Step size (optional, default: 1)

    Example:
        >>> # 0 to 9
        >>> tf = NumbersTableFunction(count=10)

        >>> # 10 to 19
        >>> tf = NumbersTableFunction(start=10, count=10)

        >>> # Even numbers 0, 2, 4, ..., 18
        >>> tf = NumbersTableFunction(start=0, count=10, step=2)
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False

    def to_sql(self, quote_char: str = '"') -> str:
        start = self.params.get("start")
        count = self.params.get("count")
        step = self.params.get("step")

        # Handle different parameter combinations
        sql_params = []

        if start is not None and count is not None:
            sql_params.append(str(start))
            sql_params.append(str(count))
            if step is not None:
                sql_params.append(str(step))
        elif count is not None:
            # Only count provided - range from 0
            sql_params.append(str(count))
        else:
            raise DataStoreError("'count' parameter is required for numbers()")

        return f"numbers({', '.join(sql_params)})"

    def preserves_row_order(self, format_settings: Dict[str, Any] = None) -> bool:
        """numbers() always returns rows in sequential order."""
        return True


class GenerateRandomTableFunction(TableFunction):
    """
    Wrapper for generateRandom() table function.

    Generates random data with given schema for testing.

    Parameters:
        structure: Table structure with column types
        random_seed: Random seed for reproducibility (optional)
        max_string_length: Max string length (optional, default: 10)
        max_array_length: Max array length (optional, default: 10)
    """

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False

    def to_sql(self, quote_char: str = '"') -> str:
        structure = self.params.get("structure")
        random_seed = self.params.get("random_seed")
        max_string_length = self.params.get("max_string_length")
        max_array_length = self.params.get("max_array_length")

        if not structure:
            raise DataStoreError(
                "'structure' parameter is required for generateRandom()"
            )

        sql_params = [self._format_param(structure)]

        if random_seed is not None:
            sql_params.append(str(random_seed))

        if max_string_length is not None:
            sql_params.append(str(max_string_length))

        if max_array_length is not None:
            sql_params.append(str(max_array_length))

        return f"generateRandom({', '.join(sql_params)})"


# Global registry for Python DataFrames used with Python() table function
# Keys are unique identifiers, values are pandas DataFrames
_PYTHON_DATAFRAME_REGISTRY: Dict[str, Any] = {}
_PYTHON_DATAFRAME_COUNTER = 0
_PYTHON_DATAFRAME_LOCK = threading.Lock()


def _register_dataframe(df) -> str:
    """
    Register a DataFrame in the global registry for use with Python() table function.

    Args:
        df: pandas DataFrame to register

    Returns:
        Unique identifier for the DataFrame
    """
    global _PYTHON_DATAFRAME_COUNTER
    import __main__
    from . import connection as _connection_module

    with _PYTHON_DATAFRAME_LOCK:
        _PYTHON_DATAFRAME_COUNTER += 1
        df_id = f"__datastore_df_{_PYTHON_DATAFRAME_COUNTER:06d}"
        _PYTHON_DATAFRAME_REGISTRY[df_id] = df
        # Expose in both datastore.connection (always on the stack of worker
        # threads running DataStore queries) and __main__.
        setattr(_connection_module, df_id, df)
        setattr(__main__, df_id, df)

    return df_id


def _unregister_dataframe(df_id: str):
    """Remove a DataFrame from the registry."""
    with _PYTHON_DATAFRAME_LOCK:
        _PYTHON_DATAFRAME_REGISTRY.pop(df_id, None)
        try:
            from . import connection as _connection_module

            if hasattr(_connection_module, df_id):
                delattr(_connection_module, df_id)
        except Exception:
            pass
        try:
            import __main__

            if hasattr(__main__, df_id):
                delattr(__main__, df_id)
        except Exception:
            # Ignore errors during cleanup (e.g., interpreter shutdown)
            pass


class PythonTableFunction(TableFunction):
    """
    Wrapper for Python() table function.

    Allows querying pandas DataFrames directly using chDB's SQL engine.
    This enables using ClickHouse functions (like JSON extraction, URL parsing)
    on in-memory DataFrames.

    Parameters:
        df: pandas DataFrame to query
        name: Optional name for the data source (for display purposes)

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({'name': ['Alice', 'Bob'], 'age': [25, 30]})
        >>> tf = PythonTableFunction(df=df)
        >>> tf.to_sql()
        'Python(__datastore_df_000001)'

        >>> # Use with SQL functions
        >>> ds = DataStore.from_df(df)
        >>> ds.select(ds['name'].str.upper().as_('name_upper')).to_df()
    """

    def __init__(self, df, name: str = None, **kwargs):
        super().__init__(**kwargs)
        self._df = df
        self._name = name
        # Register the DataFrame and get its unique ID
        self._df_id = _register_dataframe(df)

    @property
    def can_read(self) -> bool:
        return True

    @property
    def can_write(self) -> bool:
        return False

    @property
    def df_id(self) -> str:
        """Get the unique identifier for the registered DataFrame."""
        return self._df_id

    def to_sql(self, quote_char: str = '"') -> str:
        return f"Python({self._df_id})"

    def __del__(self):
        """Cleanup: unregister the DataFrame when this table function is deleted."""
        if hasattr(self, "_df_id"):
            _unregister_dataframe(self._df_id)


# Map source_type to TableFunction class
TABLE_FUNCTION_MAP = {
    "file": FileTableFunction,
    "url": UrlTableFunction,
    "http": UrlTableFunction,  # Alias for url
    "https": UrlTableFunction,  # Alias for url
    "s3": S3TableFunction,
    "azure": AzureBlobStorageTableFunction,
    "azureblob": AzureBlobStorageTableFunction,
    "gcs": GcsTableFunction,
    "hdfs": HdfsTableFunction,
    "mysql": MySQLTableFunction,
    "postgresql": PostgreSQLTableFunction,
    "postgres": PostgreSQLTableFunction,  # Alias
    "mongodb": MongoDBTableFunction,
    "mongo": MongoDBTableFunction,  # Alias
    "redis": RedisTableFunction,
    "sqlite": SQLiteTableFunction,
    "remote": RemoteTableFunction,
    "remotesecure": RemoteTableFunction,  # Alias with secure=True
    "clickhouse": RemoteTableFunction,  # Alias for remote
    "iceberg": IcebergTableFunction,
    "deltalake": DeltaLakeTableFunction,
    "delta": DeltaLakeTableFunction,  # Alias
    "hudi": HudiTableFunction,
    "numbers": NumbersTableFunction,
    "generaterandom": GenerateRandomTableFunction,
    "python": PythonTableFunction,
}


def create_table_function(source_type: str, **params) -> TableFunction:
    """
    Factory function to create appropriate TableFunction based on source_type.

    Args:
        source_type: Type of data source (file, s3, mysql, etc.)
        **params: Parameters specific to the table function

    Returns:
        TableFunction instance

    Raises:
        DataStoreError: If source_type is not supported

    Example:
        >>> tf = create_table_function('file', path='data.csv', format='CSV')
        >>> tf.to_sql()
        "file('data.csv', 'CSV')"
    """
    source_type_lower = source_type.lower()

    if source_type_lower not in TABLE_FUNCTION_MAP:
        raise DataStoreError(
            f"Unsupported source type: {source_type}. "
            f"Supported types: {', '.join(sorted(TABLE_FUNCTION_MAP.keys()))}"
        )

    table_function_class = TABLE_FUNCTION_MAP[source_type_lower]

    # Handle remoteSecure - set secure=True automatically
    if source_type_lower == "remotesecure":
        params.setdefault("secure", True)

    return table_function_class(**params)
