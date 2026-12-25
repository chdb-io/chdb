"""
read_csv() honours a non UTF-8 encoding instead of returning undecoded
bytes from the native engine (#832).
"""

import pandas as pd
import pytest

import datastore as ds


def _write(tmp_path, text, encoding, name="labels.csv"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return str(path)


@pytest.mark.parametrize("encoding", ["latin1", "ISO-8859-1", "cp1252"])
def test_non_utf8_encoding_decodes_text(encoding, tmp_path):
    path = _write(tmp_path, "label\nCafé\nPlain\n", encoding)
    expected = pd.read_csv(path, encoding=encoding)
    result = ds.read_csv(path, encoding=encoding).to_pandas()
    assert result["label"].tolist() == expected["label"].tolist() == ["Café", "Plain"]


def test_non_utf8_encoding_filter_matches(tmp_path):
    path = _write(tmp_path, "label\nCafé\nPlain\n", "latin1")
    data = ds.read_csv(path, encoding="latin1")
    assert data[data["label"] == "Café"].to_pandas()["label"].tolist() == ["Café"]


def test_utf8_encoding_still_reads(tmp_path):
    path = _write(tmp_path, "label\nCafé\nPlain\n", "utf-8")
    for encoding in [None, "utf-8", "UTF8"]:
        kwargs = {} if encoding is None else {"encoding": encoding}
        result = ds.read_csv(path, **kwargs).to_pandas()
        assert result["label"].tolist() == ["Café", "Plain"]


def test_read_table_non_utf8_encoding(tmp_path):
    path = _write(tmp_path, "label\tvalue\nCafé\t1\n", "latin1", name="labels.tsv")
    result = ds.read_table(path, encoding="latin1").to_pandas()
    assert result["label"].tolist() == ["Café"]


def test_encoding_errors_goes_through_pandas(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_bytes("label\nCafé\n".encode("latin1"))
    result = ds.read_csv(
        str(path), encoding="utf-8", encoding_errors="replace"
    ).to_pandas()
    assert result["label"].tolist() == ["Caf�"]
