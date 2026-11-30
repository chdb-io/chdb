<div align="center">
   <a href="https://wasm.chdb.io"><b>🎉 New: chDB-Wasm — the complete ClickHouse engine compiled to WebAssembly. Run SQL in your browser, no server, no install → wasm.chdb.io</b></a>
</div>
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/chdb-io/chdb/raw/main/docs/_static/snake-chdb-dark.png" height="130">
  <img src="https://github.com/chdb-io/chdb/raw/main/docs/_static/snake-chdb.png" height="130">
</picture>

[![Build X86](https://github.com/chdb-io/chdb/actions/workflows/build_linux_x86_wheels.yml/badge.svg?event=release)](https://github.com/chdb-io/chdb/actions/workflows/build_linux_x86_wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/chdb.svg)](https://pypi.org/project/chdb/)
[![Downloads](https://static.pepy.tech/badge/chdb)](https://pepy.tech/project/chdb)
[![Discord](https://img.shields.io/discord/1098133460310294528?logo=Discord)](https://discord.gg/D2Daa2fM5K)
[![Twitter](https://img.shields.io/twitter/url/http/shields.io.svg?style=social&label=Twitter)](https://twitter.com/chdb_io)
</div>

<div align="center">
   <sub>Contributing? See <a href="./CONTRIBUTING.md"><code>CONTRIBUTING.md</code></a> — setup, the modify-then-test workflow, PR conventions, CI, and releases. <a href="./AGENTS.md"><code>AGENTS.md</code></a> (kept short and stays in agent context) captures the chdb-ds design and testing principles.</sub>
</div>

# chDB


> chDB is an in-process SQL OLAP Engine powered by ClickHouse  [^1]
> For more details: [The birth of chDB](https://auxten.com/the-birth-of-chdb/)


## Features

* **🐼 Pandas-compatible DataStore API** - Use familiar pandas syntax with ClickHouse performance
* **🌐 Runs in the browser via WebAssembly** - [chDB-Wasm](https://github.com/chdb-io/chdb-wasm) compiles the full engine to WASM; try it live at [wasm.chdb.io](https://wasm.chdb.io)
* In-process SQL OLAP Engine, powered by ClickHouse
* No need to install ClickHouse
* Minimized data copy from C++ to Python with [python memoryview](https://docs.python.org/3/c-api/memoryview.html)
* Input&Output support Parquet, CSV, JSON, Arrow, ORC and 60+[more](https://clickhouse.com/docs/en/interfaces/formats) formats
* Support Python DB API 2.0

## Get Started on Hex

- 📖 <a href="https://app.hex.tech/partnerships/app/chDB-Tutorial-032XsQ4qoKtlXxcw49joav/latest" target="_blank"><b>Getting Started Tutorial</b></a> — set up your first connection
- 🚀 <a href="https://app.hex.tech/signup/clickhouse-30" target="_blank"><b>Extended 30-day Hex Trial</b></a> — full access to ClickHouse integrations

## Arch
<div align="center">
  <img src="https://github.com/chdb-io/chdb/raw/main/docs/_static/arch-chdb3.png" width="450">
</div>

## Installation
Currently, chDB supports Python 3.9+ on macOS and Linux (x86_64 and ARM64).
```bash
pip install chdb
```

No install at all: open [wasm.chdb.io](https://wasm.chdb.io) and run SQL against the WebAssembly build ([chDB-Wasm](https://github.com/chdb-io/chdb-wasm)) right in your browser.

Install ADBC support with Python 3.10 or later:

```bash
pip install "chdb[adbc]"
```

<br>

---

## 🐼 DataStore: Pandas-Compatible API (Recommended)

DataStore provides a **familiar pandas-like API** with automatic SQL generation and ClickHouse performance. Write pandas code, get SQL performance - no learning curve required.

### Quick Start (30 seconds)

Just change your import - use the pandas API you already know:

```python
import datastore as pd  # That's it! Use pandas API as usual

# Create a DataFrame - works exactly like pandas
df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie', 'Diana'],
    'age': [25, 30, 35, 28],
    'city': ['NYC', 'LA', 'NYC', 'LA']
})

# Filter with familiar pandas syntax
result = df[df['age'] > 26]
print(result)
#       name  age city
# 1      Bob   30   LA
# 2  Charlie   35  NYC
# 3    Diana   28   LA

# GroupBy works too
print(df.groupby('city')['age'].mean())
# city
# LA     29.0
# NYC    30.0
```

**✨ Zero code changes required.** All operations are lazy - they're recorded and compiled into optimized SQL, executed only when results are needed.

### Why DataStore?

| Feature | pandas | DataStore |
|---------|--------|-----------|
| API | ✅ Familiar | ✅ Same pandas API |
| Large datasets | ❌ Memory limited | ✅ SQL-optimized |
| Learning curve | ✅ Easy | ✅ None - same syntax |
| Performance | ❌ Single-threaded | ✅ ClickHouse engine |

### Architecture

<div align="center">
  <img src="https://github.com/chdb-io/chdb/raw/main/docs/_static/datastore_architecture.png" width="700">
</div>

DataStore uses **lazy evaluation** with **dual-engine execution**:
1. **Lazy Operation Chain**: Operations are recorded, not executed immediately
2. **Smart Engine Selection**: QueryPlanner routes each segment to optimal engine (chDB for SQL, Pandas for complex ops)
3. **Intermediate Caching**: Results cached at each step for fast iterative exploration

### Working with Files

```python
from datastore import DataStore

# Load any file format
ds = DataStore.from_file("data.parquet")  # or CSV, JSON, ORC...

# Explore your data
print(ds.head())       # Preview first 5 rows
print(ds.shape)        # (rows, columns)
print(ds.columns)      # Column names

# Build queries with method chaining
result = (ds
    .select("product", "revenue", "date")
    .filter(ds.revenue > 1000)
    .sort("revenue", ascending=False)
    .head(10))

print(result)
```

### Query Any Data Source

```python
from datastore import DataStore

# S3 (with anonymous access)
ds = DataStore.uri("s3://bucket/data.parquet?nosign=true")

# MySQL
ds = DataStore.uri("mysql://user:pass@localhost:3306/mydb/users")

# PostgreSQL
ds = DataStore.uri("postgresql://user:pass@localhost:5432/mydb/products")

# And more: SQLite, MongoDB, ClickHouse, HDFS, Azure, GCS...
```

### Pandas API Coverage

DataStore implements **comprehensive pandas compatibility**:

| Category | Coverage |
|----------|----------|
| DataFrame methods | 209 methods |
| Series.str accessor | 56 methods |
| Series.dt accessor | 42+ methods |
| ClickHouse SQL functions | 334 functions |

```python
# All these pandas methods work:
df.drop(columns=['unused'])
df.fillna(0)
df.assign(revenue=lambda x: x['price'] * x['quantity'])
df.sort_values('revenue', ascending=False)
df.groupby('category').agg({'revenue': 'sum', 'quantity': 'mean'})
df.merge(other_df, on='id')
df.pivot_table(values='sales', index='date', columns='product')
# ... and 200+ more
```

### String and DateTime Operations

```python
# String operations via .str accessor
ds['name'].str.upper()
ds['email'].str.contains('@gmail')
ds['text'].str.replace('old', 'new')

# DateTime operations via .dt accessor  
ds['date'].dt.year
ds['date'].dt.month
ds['timestamp'].dt.hour
```

### Documentation

- **[Pandas Compatibility Guide](dev-docs/PANDAS_COMPATIBILITY.md)** - Full list of supported methods
- **[Function Reference](dev-docs/FUNCTIONS.md)** - 334 ClickHouse SQL functions
- **[Migration Guide](dev-docs/PANDAS_MIGRATION_GUIDE.md)** - Step-by-step guide for pandas users

---

<br>

## SQL API

For users who prefer SQL or need advanced ClickHouse features:

### Run in command line
> `python3 -m chdb SQL [OutputFormat]`
```bash
python3 -m chdb "SELECT 1,'abc'" Pretty
```

<br>

### Data Input
The following methods are available to access on-disk and in-memory data formats:

<details>
    <summary><h4>🗂️ Connection based API</h4></summary>

```python
import chdb

# Create a connection (in-memory by default)
conn = chdb.connect(":memory:")
# Or use file-based: conn = chdb.connect("test.db")

# Create a cursor
cur = conn.cursor()

# Execute queries
cur.execute("SELECT number, toString(number) as str FROM system.numbers LIMIT 3")

# Fetch data in different ways
print(cur.fetchone())    # Single row: (0, '0')
print(cur.fetchmany(2))  # Multiple rows: ((1, '1'), (2, '2'))

# Get column information
print(cur.column_names())  # ['number', 'str']
print(cur.column_types())  # ['UInt64', 'String']

# Use the cursor as an iterator
cur.execute("SELECT number FROM system.numbers LIMIT 3")
for row in cur:
    print(row)

# Always close resources when done
cur.close()
conn.close()
```

For more details, see [examples/connect.py](examples/connect.py).
</details>


<details>
    <summary><h4>🗂️ Query On File</h4> (Parquet, CSV, JSON, Arrow, ORC and 60+)</summary>

You can execute SQL and return desired format data.

```python
import chdb
res = chdb.query('select version()', 'Pretty'); print(res)
```

### Work with Parquet or CSV
```python
# See more data type format in tests/format_output.py
res = chdb.query('select * from file("data.parquet", Parquet)', 'JSON'); print(res)
res = chdb.query('select * from file("data.csv", CSV)', 'CSV');  print(res)
print(f"SQL read {res.rows_read()} rows, {res.bytes_read()} bytes, storage read {res.storage_rows_read()} rows, {res.storage_bytes_read()} bytes, elapsed {res.elapsed()} seconds")
```

### Parameterized queries
```python
import chdb

df = chdb.query(
    "SELECT toDate({base_date:String}) + number AS date "
    "FROM numbers({total_days:UInt64}) "
    "LIMIT {items_per_page:UInt64}",
    "DataFrame",
    params={"base_date": "2025-01-01", "total_days": 10, "items_per_page": 2},
)
print(df)
#         date
# 0 2025-01-01
# 1 2025-01-02
```

### Query progress (`progress=auto`)
```python
import chdb

# Connection API
conn = chdb.connect(":memory:?progress=auto")
conn.query("SELECT sum(number) FROM numbers_mt(1e10) GROUP BY number % 10 SETTINGS max_threads=4")
```

```python
import chdb

# One-shot API
res = chdb.query(
    "SELECT sum(number) FROM numbers_mt(1e10) GROUP BY number % 10 SETTINGS max_threads=4",
    options={"progress": "auto"},
)
```

`progress=auto` behavior:
- In terminal runs: show textual progress updates in the terminal.
- Jupyter/Marimo notebook: render progress bar in notebook output.

Other progress options:
- Progress bar:
  - `progress=tty`: write progress to terminal TTY.
  - `progress=err`: write progress to `stderr`.
  - `progress=off`: disable progress bar output.
- Progress table (terminal output):
  - `progress-table=tty`: write progress table to terminal TTY.
  - `progress-table=err`: write progress table to `stderr`.
  - `progress-table=off`: disable progress table output.

### Pandas dataframe output
```python
# See more in https://clickhouse.com/docs/en/interfaces/formats
chdb.query('select * from file("data.parquet", Parquet)', 'Dataframe')
```
</details>

<details>
    <summary><h4>🗂️ Query On Table</h4> (Pandas DataFrame, Parquet file/bytes, Arrow bytes) </summary>

### Query On Pandas DataFrame
```python
import chdb.dataframe as cdf
import pandas as pd
# Join 2 DataFrames
df1 = pd.DataFrame({'a': [1, 2, 3], 'b': ["one", "two", "three"]})
df2 = pd.DataFrame({'c': [1, 2, 3], 'd': ["①", "②", "③"]})
ret_tbl = cdf.query(sql="select * from __tbl1__ t1 join __tbl2__ t2 on t1.a = t2.c",
                  tbl1=df1, tbl2=df2)
print(ret_tbl)
# Query on the DataFrame Table
print(ret_tbl.query('select b, sum(a) from __table__ group by b'))
# Pandas DataFrames are automatically registered as temporary tables in ClickHouse
chdb.query("SELECT * FROM Python(df1) t1 JOIN Python(df2) t2 ON t1.a = t2.c").show()
```
</details>

<details>
  <summary><h4>🗂️ Query with Stateful Session</h4></summary>

```python
from chdb import session as chs

## Create DB, Table, View in temp session, auto cleanup when session is deleted.
sess = chs.Session()
sess.query("CREATE DATABASE IF NOT EXISTS db_xxx ENGINE = Atomic")
sess.query("CREATE TABLE IF NOT EXISTS db_xxx.log_table_xxx (x String, y Int) ENGINE = Log;")
sess.query("INSERT INTO db_xxx.log_table_xxx VALUES ('a', 1), ('b', 3), ('c', 2), ('d', 5);")
sess.query(
    "CREATE VIEW db_xxx.view_xxx AS SELECT * FROM db_xxx.log_table_xxx LIMIT 4;"
)
print("Select from view:\n")
print(sess.query("SELECT * FROM db_xxx.view_xxx", "Pretty"))
```

see also: [test_stateful.py](tests/test_stateful.py).
</details>

<details>
    <summary><h4>🗂️ Query with Python DB-API 2.0</h4></summary>

```python
import chdb.dbapi as dbapi
print("chdb driver version: {0}".format(dbapi.get_client_info()))

conn1 = dbapi.connect()
cur1 = conn1.cursor()
cur1.execute('select version()')
print("description: ", cur1.description)
print("data: ", cur1.fetchone())
cur1.close()
conn1.close()
```
</details>


<details>
    <summary><h4>🗂️ Query with UDF (User Defined Functions)</h4></summary>

```python
from chdb.udf import chdb_udf
from chdb import query

@chdb_udf()
def sum_udf(lhs, rhs):
    return int(lhs) + int(rhs)

print(query("select sum_udf(12,22)"))
```

Some notes on chDB Python UDF(User Defined Function) decorator.
1. The function should be stateless, so this decorator supports scalar UDFs only. Aggregate functions are available through the native `chdb.agg` / `chdb.create_aggregate_function` API.
2. Default return type is String. If you want to change the return type, you can pass in the return type as an argument.
    The return type should be one of the following: https://clickhouse.com/docs/en/sql-reference/data-types
3. The function should take in arguments of type String. As the input is TabSeparated, all arguments are strings.
4. The function will be called for each line of input. Something like this:
    ```
    def sum_udf(lhs, rhs):
        return int(lhs) + int(rhs)

    for line in sys.stdin:
        args = line.strip().split('\t')
        lhs = args[0]
        rhs = args[1]
        print(sum_udf(lhs, rhs))
        sys.stdout.flush()
    ```
5. The function should be pure python function. You SHOULD import all python modules used IN THE FUNCTION.
    ```
    def func_use_json(arg):
        import json
        ...
    ```
6. Python interpertor used is the same as the one used to run the script. Get from `sys.executable`

see also: [test_udf.py](tests/test_udf.py).
</details>


<details>
    <summary><h4>🗂️ Streaming Query</h4></summary>

Process large datasets with constant memory usage through chunked streaming.

```python
from chdb import session as chs

sess = chs.Session()

# Example 1: Basic example of using streaming query
rows_cnt = 0
with sess.send_query("SELECT * FROM numbers(200000)", "CSV") as stream_result:
    for chunk in stream_result:
        rows_cnt += chunk.rows_read()

print(rows_cnt) # 200000

# Example 2: Manual iteration with fetch()
rows_cnt = 0
stream_result = sess.send_query("SELECT * FROM numbers(200000)", "CSV")
while True:
    chunk = stream_result.fetch()
    if chunk is None:
        break
    rows_cnt += chunk.rows_read()

print(rows_cnt) # 200000
```

For more details, see [test_streaming_query.py](tests/test_streaming_query.py).
</details>


<details>
    <summary><h4>🗂️ Python Table Engine</h4></summary>

### Query on Pandas DataFrame

```python
import chdb
import pandas as pd
df = pd.DataFrame(
    {
        "a": [1, 2, 3, 4, 5, 6],
        "b": ["tom", "jerry", "auxten", "tom", "jerry", "auxten"],
    }
)

chdb.query("SELECT b, sum(a) FROM Python(df) GROUP BY b ORDER BY b").show()
```

### Query on Arrow Table

```python
import chdb
import pyarrow as pa
arrow_table = pa.table(
    {
        "a": [1, 2, 3, 4, 5, 6],
        "b": ["tom", "jerry", "auxten", "tom", "jerry", "auxten"],
    }
)

chdb.query("SELECT b, sum(a) FROM Python(arrow_table) GROUP BY b ORDER BY b").show()
```

Direct C Data results are available with `chdb-core>=26.11.1`:
`chdb.query_arrow` collects a `pyarrow.Table`, and
`chdb.query_arrow_batches` yields typed batches incrementally. Unlike the
existing `ArrowTable` output format, these entry points do not encode Arrow
IPC. See [direct PyArrow queries](docs/python-arrow-direct.md) for input
examples and resource-lifetime rules.

see also: [test_query_py.py](tests/test_query_py.py).
</details>

<details>
  <summary><h4>🧠 AI-assisted SQL generation</h4></summary>

chDB can translate natural language prompts into SQL. Configure the AI client through the connection (or session) string parameters:

- `ai_provider`: `openai` or `anthropic`. Defaults to OpenAI-compatible when `ai_base_url` is set, otherwise auto-detected.
- `ai_api_key`: API key; falls back to `AI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` env vars.
- `ai_base_url`: Custom base URL for OpenAI-compatible endpoints.
- `ai_model`: Model name (e.g., `gpt-4o-mini`, `claude-3-opus-20240229`).

```python
import chdb

# Use env OPENAI_API_KEY/AI_API_KEY/ANTHROPIC_API_KEY for credentials
conn = chdb.connect("file::memory:?ai_provider=openai&ai_model=gpt-4o-mini")
conn.query("CREATE TABLE nums (n UInt32) ENGINE = Memory")
conn.query("INSERT INTO nums VALUES (1), (2), (3)")

sql = conn.generate_sql("Select all rows from nums ordered by n desc")
print(sql)  # e.g., SELECT * FROM nums ORDER BY n DESC

# ask(): one-call generate + execute
print(conn.ask("List the numbers table", format="Pretty"))
```

</details>

For more examples, see [examples](examples) and [tests](tests).

<br>

## Demos and Examples

- [chDB-Wasm browser SQL shell](https://wasm.chdb.io) — the full ClickHouse engine in WebAssembly, zero install ([source](https://github.com/chdb-io/chdb-wasm))
- [Project Documentation](https://clickhouse.com/docs/en/chdb) and [Usage Examples](https://clickhouse.com/docs/en/chdb/install/python)
- [Colab Notebooks](https://colab.research.google.com/drive/1-zKB6oKfXeptggXi0kUX87iR8ZTSr4P3?usp=sharing) and other [Script Examples](examples)

## Benchmark

- [ClickBench of embedded engines](https://benchmark.clickhouse.com/#eyJzeXN0ZW0iOnsiQXRoZW5hIChwYXJ0aXRpb25lZCkiOnRydWUsIkF0aGVuYSAoc2luZ2xlKSI6dHJ1ZSwiQXVyb3JhIGZvciBNeVNRTCI6dHJ1ZSwiQXVyb3JhIGZvciBQb3N0Z3JlU1FMIjp0cnVlLCJCeXRlSG91c2UiOnRydWUsImNoREIiOnRydWUsIkNpdHVzIjp0cnVlLCJjbGlja2hvdXNlLWxvY2FsIChwYXJ0aXRpb25lZCkiOnRydWUsImNsaWNraG91c2UtbG9jYWwgKHNpbmdsZSkiOnRydWUsIkNsaWNrSG91c2UiOnRydWUsIkNsaWNrSG91c2UgKHR1bmVkKSI6dHJ1ZSwiQ2xpY2tIb3VzZSAoenN0ZCkiOnRydWUsIkNsaWNrSG91c2UgQ2xvdWQiOnRydWUsIkNsaWNrSG91c2UgKHdlYikiOnRydWUsIkNyYXRlREIiOnRydWUsIkRhdGFiZW5kIjp0cnVlLCJEYXRhRnVzaW9uIChzaW5nbGUpIjp0cnVlLCJBcGFjaGUgRG9yaXMiOnRydWUsIkRydWlkIjp0cnVlLCJEdWNrREIgKFBhcnF1ZXQpIjp0cnVlLCJEdWNrREIiOnRydWUsIkVsYXN0aWNzZWFyY2giOnRydWUsIkVsYXN0aWNzZWFyY2ggKHR1bmVkKSI6ZmFsc2UsIkdyZWVucGx1bSI6dHJ1ZSwiSGVhdnlBSSI6dHJ1ZSwiSHlkcmEiOnRydWUsIkluZm9icmlnaHQiOnRydWUsIktpbmV0aWNhIjp0cnVlLCJNYXJpYURCIENvbHVtblN0b3JlIjp0cnVlLCJNYXJpYURCIjpmYWxzZSwiTW9uZXREQiI6dHJ1ZSwiTW9uZ29EQiI6dHJ1ZSwiTXlTUUwgKE15SVNBTSkiOnRydWUsIk15U1FMIjp0cnVlLCJQaW5vdCI6dHJ1ZSwiUG9zdGdyZVNRTCI6dHJ1ZSwiUG9zdGdyZVNRTCAodHVuZWQpIjpmYWxzZSwiUXVlc3REQiAocGFydGl0aW9uZWQpIjp0cnVlLCJRdWVzdERCIjp0cnVlLCJSZWRzaGlmdCI6dHJ1ZSwiU2VsZWN0REIiOnRydWUsIlNpbmdsZVN0b3JlIjp0cnVlLCJTbm93Zmxha2UiOnRydWUsIlNRTGl0ZSI6dHJ1ZSwiU3RhclJvY2tzIjp0cnVlLCJUaW1lc2NhbGVEQiAoY29tcHJlc3Npb24pIjp0cnVlLCJUaW1lc2NhbGVEQiI6dHJ1ZX0sInR5cGUiOnsic3RhdGVsZXNzIjpmYWxzZSwibWFuYWdlZCI6ZmFsc2UsIkphdmEiOmZhbHNlLCJjb2x1bW4tb3JpZW50ZWQiOmZhbHNlLCJDKysiOmZhbHNlLCJNeVNRTCBjb21wYXRpYmxlIjpmYWxzZSwicm93LW9yaWVudGVkIjpmYWxzZSwiQyI6ZmFsc2UsIlBvc3RncmVTUUwgY29tcGF0aWJsZSI6ZmFsc2UsIkNsaWNrSG91c2UgZGVyaXZhdGl2ZSI6ZmFsc2UsImVtYmVkZGVkIjp0cnVlLCJzZXJ2ZXJsZXNzIjpmYWxzZSwiUnVzdCI6ZmFsc2UsInNlYXJjaCI6ZmFsc2UsImRvY3VtZW50IjpmYWxzZSwidGltZS1zZXJpZXMiOmZhbHNlfSwibWFjaGluZSI6eyJzZXJ2ZXJsZXNzIjp0cnVlLCIxNmFjdSI6dHJ1ZSwiTCI6dHJ1ZSwiTSI6dHJ1ZSwiUyI6dHJ1ZSwiWFMiOnRydWUsImM2YS5tZXRhbCwgNTAwZ2IgZ3AyIjp0cnVlLCJjNmEuNHhsYXJnZSwgNTAwZ2IgZ3AyIjp0cnVlLCJjNS40eGxhcmdlLCA1MDBnYiBncDIiOnRydWUsIjE2IHRocmVhZHMiOnRydWUsIjIwIHRocmVhZHMiOnRydWUsIjI0IHRocmVhZHMiOnRydWUsIjI4IHRocmVhZHMiOnRydWUsIjMwIHRocmVhZHMiOnRydWUsIjQ4IHRocmVhZHMiOnRydWUsIjYwIHRocmVhZHMiOnRydWUsIm01ZC4yNHhsYXJnZSI6dHJ1ZSwiYzVuLjR4bGFyZ2UsIDIwMGdiIGdwMiI6dHJ1ZSwiYzZhLjR4bGFyZ2UsIDE1MDBnYiBncDIiOnRydWUsImRjMi44eGxhcmdlIjp0cnVlLCJyYTMuMTZ4bGFyZ2UiOnRydWUsInJhMy40eGxhcmdlIjp0cnVlLCJyYTMueGxwbHVzIjp0cnVlLCJTMjQiOnRydWUsIlMyIjp0cnVlLCIyWEwiOnRydWUsIjNYTCI6dHJ1ZSwiNFhMIjp0cnVlLCJYTCI6dHJ1ZX0sImNsdXN0ZXJfc2l6ZSI6eyIxIjp0cnVlLCIyIjp0cnVlLCI0Ijp0cnVlLCI4Ijp0cnVlLCIxNiI6dHJ1ZSwiMzIiOnRydWUsIjY0Ijp0cnVlLCIxMjgiOnRydWUsInNlcnZlcmxlc3MiOnRydWUsInVuZGVmaW5lZCI6dHJ1ZX0sIm1ldHJpYyI6ImhvdCIsInF1ZXJpZXMiOlt0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlXX0=)

- [chDB vs Pandas](https://colab.research.google.com/drive/1FogLujJ_-ds7RGurDrUnK-U0IW8a8Qd0)

- [Benchmark on DataFrame: chDB Pandas DuckDB Polars](https://benchmark.clickhouse.com/#eyJzeXN0ZW0iOnsiQWxsb3lEQiI6dHJ1ZSwiQWxsb3lEQiAodHVuZWQpIjp0cnVlLCJBdGhlbmEgKHBhcnRpdGlvbmVkKSI6dHJ1ZSwiQXRoZW5hIChzaW5nbGUpIjp0cnVlLCJBdXJvcmEgZm9yIE15U1FMIjp0cnVlLCJBdXJvcmEgZm9yIFBvc3RncmVTUUwiOnRydWUsIkJ5Q29uaXR5Ijp0cnVlLCJCeXRlSG91c2UiOnRydWUsImNoREIgKERhdGFGcmFtZSkiOnRydWUsImNoREIgKFBhcnF1ZXQsIHBhcnRpdGlvbmVkKSI6dHJ1ZSwiY2hEQiI6dHJ1ZSwiQ2l0dXMiOnRydWUsIkNsaWNrSG91c2UgQ2xvdWQgKGF3cykiOnRydWUsIkNsaWNrSG91c2UgQ2xvdWQgKGF6dXJlKSI6dHJ1ZSwiQ2xpY2tIb3VzZSBDbG91ZCAoZ2NwKSI6dHJ1ZSwiQ2xpY2tIb3VzZSAoZGF0YSBsYWtlLCBwYXJ0aXRpb25lZCkiOnRydWUsIkNsaWNrSG91c2UgKGRhdGEgbGFrZSwgc2luZ2xlKSI6dHJ1ZSwiQ2xpY2tIb3VzZSAoUGFycXVldCwgcGFydGl0aW9uZWQpIjp0cnVlLCJDbGlja0hvdXNlIChQYXJxdWV0LCBzaW5nbGUpIjp0cnVlLCJDbGlja0hvdXNlICh3ZWIpIjp0cnVlLCJDbGlja0hvdXNlIjp0cnVlLCJDbGlja0hvdXNlICh0dW5lZCkiOnRydWUsIkNsaWNrSG91c2UgKHR1bmVkLCBtZW1vcnkpIjp0cnVlLCJDbG91ZGJlcnJ5Ijp0cnVlLCJDcmF0ZURCIjp0cnVlLCJDcnVuY2h5IEJyaWRnZSBmb3IgQW5hbHl0aWNzIChQYXJxdWV0KSI6dHJ1ZSwiRGF0YWJlbmQiOnRydWUsIkRhdGFGdXNpb24gKFBhcnF1ZXQsIHBhcnRpdGlvbmVkKSI6dHJ1ZSwiRGF0YUZ1c2lvbiAoUGFycXVldCwgc2luZ2xlKSI6dHJ1ZSwiQXBhY2hlIERvcmlzIjp0cnVlLCJEcnVpZCI6dHJ1ZSwiRHVja0RCIChEYXRhRnJhbWUpIjp0cnVlLCJEdWNrREIgKFBhcnF1ZXQsIHBhcnRpdGlvbmVkKSI6dHJ1ZSwiRHVja0RCIjp0cnVlLCJFbGFzdGljc2VhcmNoIjp0cnVlLCJFbGFzdGljc2VhcmNoICh0dW5lZCkiOmZhbHNlLCJHbGFyZURCIjp0cnVlLCJHcmVlbnBsdW0iOnRydWUsIkhlYXZ5QUkiOnRydWUsIkh5ZHJhIjp0cnVlLCJJbmZvYnJpZ2h0Ijp0cnVlLCJLaW5ldGljYSI6dHJ1ZSwiTWFyaWFEQiBDb2x1bW5TdG9yZSI6dHJ1ZSwiTWFyaWFEQiI6ZmFsc2UsIk1vbmV0REIiOnRydWUsIk1vbmdvREIiOnRydWUsIk1vdGhlcmR1Y2siOnRydWUsIk15U1FMIChNeUlTQU0pIjp0cnVlLCJNeVNRTCI6dHJ1ZSwiT3hsYSI6dHJ1ZSwiUGFuZGFzIChEYXRhRnJhbWUpIjp0cnVlLCJQYXJhZGVEQiAoUGFycXVldCwgcGFydGl0aW9uZWQpIjp0cnVlLCJQYXJhZGVEQiAoUGFycXVldCwgc2luZ2xlKSI6dHJ1ZSwiUGlub3QiOnRydWUsIlBvbGFycyAoRGF0YUZyYW1lKSI6dHJ1ZSwiUG9zdGdyZVNRTCAodHVuZWQpIjpmYWxzZSwiUG9zdGdyZVNRTCI6dHJ1ZSwiUXVlc3REQiAocGFydGl0aW9uZWQpIjp0cnVlLCJRdWVzdERCIjp0cnVlLCJSZWRzaGlmdCI6dHJ1ZSwiU2luZ2xlU3RvcmUiOnRydWUsIlNub3dmbGFrZSI6dHJ1ZSwiU1FMaXRlIjp0cnVlLCJTdGFyUm9ja3MiOnRydWUsIlRhYmxlc3BhY2UiOnRydWUsIlRlbWJvIE9MQVAgKGNvbHVtbmFyKSI6dHJ1ZSwiVGltZXNjYWxlREIgKGNvbXByZXNzaW9uKSI6dHJ1ZSwiVGltZXNjYWxlREIiOnRydWUsIlVtYnJhIjp0cnVlfSwidHlwZSI6eyJDIjpmYWxzZSwiY29sdW1uLW9yaWVudGVkIjpmYWxzZSwiUG9zdGdyZVNRTCBjb21wYXRpYmxlIjpmYWxzZSwibWFuYWdlZCI6ZmFsc2UsImdjcCI6ZmFsc2UsInN0YXRlbGVzcyI6ZmFsc2UsIkphdmEiOmZhbHNlLCJDKysiOmZhbHNlLCJNeVNRTCBjb21wYXRpYmxlIjpmYWxzZSwicm93LW9yaWVudGVkIjpmYWxzZSwiQ2xpY2tIb3VzZSBkZXJpdmF0aXZlIjpmYWxzZSwiZW1iZWRkZWQiOmZhbHNlLCJzZXJ2ZXJsZXNzIjpmYWxzZSwiZGF0YWZyYW1lIjp0cnVlLCJhd3MiOmZhbHNlLCJhenVyZSI6ZmFsc2UsImFuYWx5dGljYWwiOmZhbHNlLCJSdXN0IjpmYWxzZSwic2VhcmNoIjpmYWxzZSwiZG9jdW1lbnQiOmZhbHNlLCJzb21ld2hhdCBQb3N0Z3JlU1FMIGNvbXBhdGlibGUiOmZhbHNlLCJ0aW1lLXNlcmllcyI6ZmFsc2V9LCJtYWNoaW5lIjp7IjE2IHZDUFUgMTI4R0IiOnRydWUsIjggdkNQVSA2NEdCIjp0cnVlLCJzZXJ2ZXJsZXNzIjp0cnVlLCIxNmFjdSI6dHJ1ZSwiYzZhLjR4bGFyZ2UsIDUwMGdiIGdwMiI6dHJ1ZSwiTCI6dHJ1ZSwiTSI6dHJ1ZSwiUyI6dHJ1ZSwiWFMiOnRydWUsImM2YS5tZXRhbCwgNTAwZ2IgZ3AyIjp0cnVlLCIxOTJHQiI6dHJ1ZSwiMjRHQiI6dHJ1ZSwiMzYwR0IiOnRydWUsIjQ4R0IiOnRydWUsIjcyMEdCIjp0cnVlLCI5NkdCIjp0cnVlLCJkZXYiOnRydWUsIjcwOEdCIjp0cnVlLCJjNW4uNHhsYXJnZSwgNTAwZ2IgZ3AyIjp0cnVlLCJBbmFseXRpY3MtMjU2R0IgKDY0IHZDb3JlcywgMjU2IEdCKSI6dHJ1ZSwiYzUuNHhsYXJnZSwgNTAwZ2IgZ3AyIjp0cnVlLCJjNmEuNHhsYXJnZSwgMTUwMGdiIGdwMiI6dHJ1ZSwiY2xvdWQiOnRydWUsImRjMi44eGxhcmdlIjp0cnVlLCJyYTMuMTZ4bGFyZ2UiOnRydWUsInJhMy40eGxhcmdlIjp0cnVlLCJyYTMueGxwbHVzIjp0cnVlLCJTMiI6dHJ1ZSwiUzI0Ijp0cnVlLCIyWEwiOnRydWUsIjNYTCI6dHJ1ZSwiNFhMIjp0cnVlLCJYTCI6dHJ1ZSwiTDEgLSAxNkNQVSAzMkdCIjp0cnVlLCJjNmEuNHhsYXJnZSwgNTAwZ2IgZ3AzIjp0cnVlfSwiY2x1c3Rlcl9zaXplIjp7IjEiOnRydWUsIjIiOnRydWUsIjQiOnRydWUsIjgiOnRydWUsIjE2Ijp0cnVlLCIzMiI6dHJ1ZSwiNjQiOnRydWUsIjEyOCI6dHJ1ZSwic2VydmVybGVzcyI6dHJ1ZX0sIm1ldHJpYyI6ImhvdCIsInF1ZXJpZXMiOlt0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlLHRydWUsdHJ1ZSx0cnVlXX0=)


<div align="center">
    <img src="https://github.com/chdb-io/chdb/raw/main/docs/_static/df_bench.png" width="800">
</div>


## Documentation
- For chdb specific examples and documentation refer to [chDB docs](https://clickhouse.com/docs/en/chdb)
- For SQL syntax, please refer to [ClickHouse SQL Reference](https://clickhouse.com/docs/en/sql-reference/syntax)
- For DataStore API, see [Pandas Compatibility Guide](dev-docs/PANDAS_COMPATIBILITY.md)


## AI Coding Agent Skills

chdb provides two [AI Skills](agent/skills/) that teach AI coding agents (Cursor, Claude Code, Codex, etc.) how to use chdb:

- **[chdb-datastore](agent/skills/chdb-datastore/)** — Drop-in pandas replacement. `import chdb.datastore as pd`, keep existing code unchanged, get ClickHouse performance.
- **[chdb-sql](agent/skills/chdb-sql/)** — In-process ClickHouse SQL. Run `chdb.query()`, use Session for stateful pipelines, query any file or database with SQL.

Install both so your AI assistant can write correct chdb code out of the box:

```bash
curl -sL https://raw.githubusercontent.com/chdb-io/chdb/main/install_skill.sh | bash
```

For project-level installation (git-committable, shared with your team):

```bash
curl -sL https://raw.githubusercontent.com/chdb-io/chdb/main/install_skill.sh | bash -s -- --project
```


## Agent Framework Integrations

`chdb.agents` ships an agent-safe tool surface (`ChDBTool`: read-only by default, capped results, errors returned as envelopes the model can self-correct from), and every framework binding below is a thin shell over it — same tool names, descriptions, and behavior everywhere:

- **[LlamaIndex](https://github.com/chdb-io/llama-index-tools-chdb)** — `pip install llama-index-tools-chdb`, then `ChDBToolSpec().to_tool_list()`.
- **[Pydantic AI](https://github.com/chdb-io/pydantic-ai-chdb)** — `pip install pydantic-ai-chdb`, then `Agent(..., capabilities=[ChDBCapability()])`; typed engine errors become `ModelRetry`.
- **[smolagents](chdb/agents/smolagents.py)** — built in: `from chdb.agents.smolagents import chdb_smol_tools` (requires `pip install smolagents`).
- **[MCP](https://github.com/ClickHouse/mcp-clickhouse)** — mcp-clickhouse runs chdb in-process (`CHDB_ENABLED=true`) for any MCP-speaking agent.
- **[Node.js](https://github.com/chdb-io/chdb-node)** — the `chdb` npm package ships Vercel AI SDK (`chdb/ai-sdk`) and Mastra (`chdb/mastra`) adapters.

## Events

- Demo chDB at [ClickHouse v23.7 livehouse!](https://t.co/todc13Kn19) and [Slides](https://docs.google.com/presentation/d/1ikqjOlimRa7QAg588TAB_Fna-Tad2WMg7_4AgnbQbFA/edit?usp=sharing)

## Contributing
Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for setup, the modify-then-test workflow, PR & commit conventions, CI, and releases. Things you can help with:

- [ ] Help test and report bugs
- [ ] Help improve documentation
- [ ] Help improve code quality and performance

### Bindings

We welcome bindings for other languages, please refer to [bindings](bindings.md) for more details.

## Version Guide

Please refer to [VERSION-GUIDE.md](VERSION-GUIDE.md) for more details.

## Paper

- [ClickHouse - Lightning Fast Analytics for Everyone](https://www.vldb.org/pvldb/vol17/p3731-schulze.pdf)

## Language Binding Capability Matrix

The table below distinguishes published artifacts, release candidates (RCs), and source-only work. Package versions were checked against their registries, and APIs against release-tagged source; explicitly marked `main` entries describe unreleased code. This is not a claim of feature parity or a fresh end-to-end test of every package. “Source API” means implementation exists but its published-package behavior was not verified.

**Audit date:** 2026-11-30. The native engine column uses the latest stable release, `26.11.1`, not the newer `26.11.2-rc.2` prerelease. Binding and engine versions are independent.

| Capability / dimension | Python<br>`chdb 4.5.1` | C / C++<br>`core 26.11.1` | Node.js<br>`chdb 3.6.0` | Go<br>`v2.4.0` + Arrow RC | Rust<br>`2.2.1` | Java<br>`1.1.0` | Ruby<br>`0.2.0` | .NET<br>`0.0.3.69` + main | Bun<br>`2.0.0 source` | Zig<br>`0.0.10 source` | WASM<br>`0.4.0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Release status | [PyPI](https://pypi.org/project/chdb/4.5.1/) | [native release](https://github.com/chdb-io/chdb-core/releases/tag/v26.11.1) | [npm](https://www.npmjs.com/package/chdb/v/3.6.0) | [stable module](https://proxy.golang.org/github.com/chdb-io/chdb-go/v2/@v/v2.4.0.info); separate [Arrow RC](https://proxy.golang.org/github.com/chdb-io/chdb-go/v2/arrow/@v/v0.1.0-rc.1.info) | [crates.io](https://crates.io/crates/chdb-rust/2.2.1); experimental API | [Maven Central GA](https://repo.maven.apache.org/maven2/com/clickhouse/chdb/chdb-jdbc/1.1.0/); Arrow module experimental | [RubyGems](https://rubygems.org/gems/chdb-ruby/versions/0.2.0) | [NuGet](https://www.nuget.org/packages/chdb/0.0.3.69); newer main is not that package | [GitHub v2.0.0](https://github.com/chdb-io/chdb-bun/releases/tag/v2.0.0); npm still 1.0.4 | [source tag](https://github.com/chdb-io/chdb-zig/releases/tag/0.0.10); runtime not revalidated here | [npm](https://www.npmjs.com/package/chdb-wasm/v/0.4.0), experimental |
| Install / distribution | `pip` | Native release assets | npm platform packages; core 26.11.1 bundled | `go get` + installed or opt-in embedded engine; Arrow separate | Cargo; auto-downloads core 26.11.1, or custom dynamic/static library | Central driver + platform native JAR; optional `chdb-arrow` | Native extension compiled and engine downloaded at install | Published package needs native lib; main adds platform runtime packages | Source build + Clang; core 26.11.0-rc.2 | Zig 0.15.2+; Linux x86_64/aarch64 build targets | npm WebAssembly; browser or Node 23+ Worker |
| Session / persistent path | Multi-connection same path | Multi-connection same path | Multi-connection same path | Multi-connection same path | Multi-connection same path | Multi-connection same path | Single database instance | Published path wrapper; main retains per-session connections | Source: one shared native connection, reused per active path | Source connection / path API | Worker-local paths; no verified reload persistence |
| Durable V1 | Supported | ABI primitives | Experimental adapter + native engine | Adapter requires compatible native ABI | Opt-in `durable` / `durable-s3` features | Not supported | Not supported | Not supported | Not supported | Not supported | Not supported |
| Arrow IPC output bytes | Supported | Supported | Supported; distinct from direct Arrow | Supported in root module | Supported; distinct from direct Arrow | No dedicated IPC API; direct Arrow module instead | Supported | Source API; published package unverified | No binary-safe API | No selectable Arrow format (fixed JSONEachRow) | Arrow IPC format not verified here |
| Typed Arrow API | `Table` / `RecordBatch` | C structs, no language type | `apache-arrow` Table / RecordBatch | Optional Arrow RC: Table / RecordBatch | Arrow 59 `RecordBatch` | Optional module: `VectorSchemaRoot` / `ArrowReader` | Not supported | Not supported | Not supported | Not supported | Not supported |
| Direct Arrow C Data / Stream (no IPC) | Supported with core 26.11.1+ | Supported | Supported; input/output conversions copy | Optional Arrow RC; input copied to native memory | Supported; conversions may copy | Optional experimental module; conversions may copy | Not supported | Not supported | Not supported | Not supported | Native C Data API not exposed |
| Arrow input / registration | `Python(...)`, scoped registration and insert | C Data / Stream registration and insert | Table / batch / async reader registration and insert | Optional Arrow RC: batch / reader scan and insert | Scoped reader registration and direct batch / reader insert | Optional module: batch / owned-reader registration and insert | Not supported | Not supported | Not supported | Not supported | Not supported |
| Streaming result | Formatted chunks and direct Arrow batches | Formatted chunks and Arrow batches | Async chunks and direct Arrow batches; one active stream/session | Formatted chunks; typed batches via Arrow RC | Formatted chunks, Arrow batches; streaming insert | Forward-only JDBC `ResultSet`; Arrow batch reader | Chunked query / fetch / cancel API | Not supported | Not supported | Chunked fetch / cancel API (source) | Async worker result chunks |
| Parameter binding | Named engine parameters | Named ABI | Native named parameters, including direct Arrow queries | Stable: driver interpolation; root RC adds native named parameters | Native named parameters across query / stream / insert | JDBC `PreparedStatement`; named parameters on streaming Arrow queries | Client SQL interpolation | Not supported | Not supported | Not supported | Not supported |
| Driver / ecosystem API | DBAPI / ADBC | C ABI | Experimental `@clickhouse/client` adapter | `database/sql` (no transactions/prepared statements) | No standard database driver in this crate | JDBC; Arrow module is not Java ADBC | SQLite-style API | No ADO.NET provider | None | None | None |

**Session boundary:** chdb-core allows only one active data path per process. "Multi-connection same path" means a binding can open multiple connections on the same data path; concurrent different data paths are uniformly unsupported and require closing before switching.

**Arrow implementation differences:** Python 4.5.1 and Node 3.6.0 now expose direct typed Arrow results alongside their existing IPC output. Rust 2.2.1 supports direct result batches, scoped reader input and bulk insert. Go's separately published Arrow RC and Java's optional `chdb-arrow` module also provide C Data/C Stream input, typed output and insert. These are distinct from Go's Parquet-based `database/sql` rows and Java's `RowBinaryWithNamesAndTypes` JDBC `ResultSet`. **Avoiding IPC is not an end-to-end zero-copy guarantee:** conversion, ownership transfer and language-specific buffer copies still apply. Supported types and one-shot reader lifetimes differ; consult the binding guides linked below.

**Feature flags and engine ABI:** Rust enables `arrow` by default; Durable V1 and S3 storage require opt-in `durable` and `durable-s3` features. Go's stable root module remains Go 1.21 and cgo-free. Its Arrow module `github.com/chdb-io/chdb-go/v2/arrow@v0.1.0-rc.1` requires Go 1.23+, cgo, root bindings `v2.5.0-rc.2`, and a native Arrow ABI from core `26.11.0-rc.3` or newer. The same root RC adds native named parameters, including `sql.Named`; stable v2.4.0's positional driver arguments are interpolated. The installed engine, embedded engine module, Arrow module, and experimental static engine module are separately selected/versioned; installing the root module alone does not enable them. Go Durable V1 also requires a compatible native ABI.

**Java release boundary:** `com.clickhouse.chdb` 1.1.0 is available from Maven Central: the JDBC driver, optional Arrow module and four Linux/macOS x86_64/arm64 native packages have published POMs. The JDBC, Arrow and macOS arm64 native JARs were also checked for availability. Keep all artifacts on the same binding version; they bundle core 26.11.1. Some repository READMEs still describe the earlier RC/publication gate. Ordinary JDBC is now GA; the optional Arrow module remains experimental, requires Arrow's JVM access flag, and uses a separate connection rather than exporting an existing `ResultSet`. Neither JDBC transactions nor batch updates are supported.

**Source and cleanup caveats:** Bun 2.0.0 is a source release, not npm 1.0.4: its native wrapper now reuses a connection for the active path, but `cleanup()` still deletes the supplied directory. Go's `Cleanup()` also deletes the data path when the last session closes; use `Close()` to preserve caller-owned data. .NET's newer [main source](https://github.com/chdb-io/chdb-dotnet/tree/88d9e6948e7dd95b4e14de5175713d0db1eb81ab) retains per-session native connections and defines runtime packages, but NuGet still serves 0.0.3.69; do not attribute those changes to that published package. Zig 0.0.10 updates the native ABI and build to Zig 0.15.2 with Linux-only build targets; its source includes chunked streaming and typed JSON row decoding, not typed Arrow. Neither its native build nor every language's runtime suite was rerun for this documentation audit.

**WASM boundary:** npm still publishes 0.4.0, while the separate browser shell pins 0.3.0. The published 0.4.0 API exposes Worker-based queries, explicit connections, byte results, chunked streams and file registration; it has no native parameter-binding or typed Arrow interface. A path inside its in-memory filesystem is not verified persistence across page reloads, and neither the shell nor the package implies parity with the native engine.

**API evidence and usage guides:** [Python 4.5.1 direct Arrow](https://github.com/chdb-io/chdb/blob/v4.5.1/docs/python-arrow-direct.md), [Node 3.6.0 Arrow APIs](https://github.com/chdb-io/chdb-node/blob/v3.6.0/docs/arrow.md), [Go Arrow RC](https://github.com/chdb-io/chdb-go/blob/v2/arrow/v0.1.0-rc.1/v2/arrow/README.md), [Go RC native parameter implementation](https://github.com/chdb-io/chdb-go/blob/v2.5.0-rc.2/chdb/driver/driver.go), [Rust 2.2.1 Arrow guide](https://github.com/chdb-io/chdb-rust/blob/v2.2.1/docs/arrow.md), [Java 1.1.0 installation](https://github.com/chdb-io/chdb-java/blob/v1.1.0/docs/releases/1.1.0.md) and [Arrow module](https://github.com/chdb-io/chdb-java/blob/v1.1.0/chdb-arrow/README.md), [Ruby 0.2.0 streaming implementation](https://github.com/chdb-io/chdb-ruby/blob/v0.2.0/ext/chdb/connection.c), [Bun 2.0.0 connection implementation](https://github.com/chdb-io/chdb-bun/blob/v2.0.0/lib/chdb_bun.c), [Zig 0.0.10 implementation](https://github.com/chdb-io/chdb-zig/blob/0.0.10/src/chdb.zig), and [published WASM 0.4.0 API](https://unpkg.com/chdb-wasm@0.4.0/dist/async.d.ts).

**Notable feature note:** Python DataStore is a pandas-like lazy execution data layer; Node L3 Kysely-style primitives target typed SQL builder use cases; Go's SQL driver API means it integrates with the standard Go `database/sql` package; Rust's Arrow C Data API means Arrow is a first-class data path, not just an output bytes format.

## License
Apache 2.0, see [LICENSE](LICENSE.txt) for more information.

## Acknowledgments
chDB is mainly based on [ClickHouse](https://github.com/ClickHouse/ClickHouse) [^1]
for trade mark and other reasons, I named it chDB.

## Contact
- Discord: [https://discord.gg/D2Daa2fM5K](https://discord.gg/D2Daa2fM5K)
- Email: auxten@clickhouse.com
- Twitter: [@chdb](https://twitter.com/chdb_io)


<br>

[^1]: ClickHouse® is a trademark of ClickHouse Inc. All trademarks, service marks, and logos mentioned or depicted are the property of their respective owners. The use of any third-party trademarks, brand names, product names, and company names does not imply endorsement, affiliation, or association with the respective owners.
