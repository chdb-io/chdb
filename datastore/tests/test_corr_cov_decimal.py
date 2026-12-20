"""corr()/cov()/corrwith() must not drop Decimal columns (chdb-io/chdb#745)."""

from decimal import Decimal

import pandas as pd
import pytest

from datastore import DataStore


def make_data():
    return {
        "price": [Decimal("1.10"), Decimal("2.20"), None, Decimal("4.50"), Decimal("3.00")],
        "qty": [1, 2, 3, 5, 4],
        "label": ["a", "b", "c", "d", "e"],
    }


def pandas_expected(df):
    """pandas converts Decimal to float; the string column has no correlation."""
    return df[["price", "qty"]]


@pytest.mark.parametrize("method", ["corr", "cov"])
def test_decimal_column_is_included(method):
    pdf = pd.DataFrame(make_data())
    ds = DataStore(make_data())

    expected = getattr(pandas_expected(pdf), method)()

    pd.testing.assert_frame_equal(getattr(ds, method)(), expected)


def test_corrwith_includes_decimal_columns():
    pdf = pd.DataFrame(make_data())
    ds = DataStore(make_data())

    expected = pandas_expected(pdf).astype(float).corrwith(pandas_expected(pdf).astype(float) * 2)
    result = ds.corrwith(pandas_expected(pdf).astype(float) * 2)

    pd.testing.assert_series_equal(result, expected)

    # Decimal columns on the other side are converted too.
    result = ds.corrwith(DataStore(make_data()))

    floats = pandas_expected(pdf).astype(float)

    pd.testing.assert_series_equal(result, floats.corrwith(floats))


@pytest.mark.parametrize("method", ["corr", "cov"])
def test_explicit_numeric_only_matches_pandas(method):
    pdf = pd.DataFrame(make_data())
    ds = DataStore(make_data())

    expected = getattr(pdf, method)(numeric_only=True)

    pd.testing.assert_frame_equal(getattr(ds, method)(numeric_only=True), expected)
