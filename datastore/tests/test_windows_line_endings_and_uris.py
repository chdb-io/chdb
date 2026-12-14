"""
Files and file URIs as Windows produces them, checked on every platform.

A TSV written on Windows ends its lines with \\r\\n, and f"file://{path}" with a
Windows path puts the drive letter where a URI keeps the host.
"""

import os

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import datastore as ds
from datastore import DataStore
from datastore import uri_parser


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda path: ds.read_csv(path, sep="\t"), id="read_csv"),
        pytest.param(lambda path: DataStore.from_file(path), id="from_file"),
    ],
)
@pytest.mark.parametrize("newline", ["\r\n", "\n"])
def test_tsv_line_endings(tmp_path, read, newline):
    path = tmp_path / "data.tsv"
    path.write_bytes(newline.join(["name\tage", "Alice\t25", "Bob\t30", ""]).encode())

    assert_frame_equal(read(str(path)).to_pandas(), pd.read_csv(path, sep="\t"))


@pytest.mark.parametrize(
    "uri, path",
    [
        ("file:///C:/data/x.csv", "C:/data/x.csv"),
        ("file://C:/data/x.csv", "C:/data/x.csv"),
        ("file://C:\\data\\x.csv", "C:\\data\\x.csv"),
        ("file:///data/x.csv", "/data/x.csv"),
    ],
)
def test_windows_file_uri(monkeypatch, uri, path):
    monkeypatch.setattr(uri_parser, "_windows_paths", lambda: True)

    assert uri_parser.parse_uri(uri) == ("file", {"path": path, "format": "CSVWithNames"})


def test_posix_file_uri_unchanged(monkeypatch):
    monkeypatch.setattr(uri_parser, "_windows_paths", lambda: False)

    assert uri_parser.parse_uri("file:///C:/data/x.csv")[1]["path"] == "/C:/data/x.csv"


@pytest.mark.skipif(os.name != "nt", reason="a drive-letter path only resolves on Windows")
def test_file_uri_from_windows_path(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(path, index=False)

    for uri in (f"file://{path}", path.as_uri(), "file://" + path.as_posix()):
        assert DataStore.uri(uri).to_df()["a"].tolist() == [1, 2], uri
