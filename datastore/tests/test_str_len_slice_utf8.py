"""
Test str.len() and str.slice() on non-ASCII text (Mirror Code Pattern).

pandas counts and slices by character; DataStore must do the same instead of
operating on UTF-8 bytes.
"""

import pandas as pd
import pytest
from datastore import DataStore

VALUES = ['ab', 'éé', 'ß', 'Straße', '😀x日本', '', 'a']


@pytest.fixture
def frames():
    pd_df = pd.DataFrame({'col': VALUES})
    return pd_df, DataStore.from_df(pd_df)


class TestStrLenUnicodeMirror:
    def test_len_counts_characters(self, frames):
        pd_df, ds = frames
        pd.testing.assert_series_equal(ds['col'].str.len().to_pandas(), pd_df['col'].str.len())

    def test_len_in_filter(self, frames):
        pd_df, ds = frames
        pd_result = pd_df[pd_df['col'].str.len() == 2]
        ds_result = ds[ds['col'].str.len() == 2].to_df()
        pd.testing.assert_frame_equal(ds_result.reset_index(drop=True), pd_result.reset_index(drop=True))

    def test_len_of_split_result_counts_elements(self):
        pd_df = pd.DataFrame({'col': ['é ü ß', 'a b', '日本 😀 x y']})
        ds = DataStore.from_df(pd_df)
        pd_result = pd_df['col'].str.split().str.len()
        pd.testing.assert_series_equal(ds['col'].str.split().str.len().to_pandas(), pd_result)

    def test_len_nullable_string_dtype(self):
        pd_df = pd.DataFrame({'col': pd.array(['日本', None, 'ab'], dtype='string')})
        ds = DataStore.from_df(pd_df)
        pd.testing.assert_series_equal(ds['col'].str.len().to_pandas(), pd_df['col'].str.len())

    def test_array_length_unchanged(self):
        ds = DataStore.from_df(pd.DataFrame({'col': ['a,b,c', '', 'é,ü']}))
        assert ds['col'].str.split(',').arr.length.to_pandas().tolist() == [3, 1, 2]


class TestStrSliceUnicodeMirror:
    @pytest.mark.parametrize(
        'start,stop',
        [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (None, 2),
            (1, None),
            (2, None),
            (-1, None),
            (-3, None),
            (-3, -1),
            (0, -1),
            (1, -1),
            (2, 1),
            (10, None),
            (0, 10),
        ],
    )
    def test_slice_matches_pandas(self, frames, start, stop):
        pd_df, ds = frames
        pd_result = pd_df['col'].str.slice(start, stop)
        ds_result = ds['col'].str.slice(start, stop).to_pandas()
        pd.testing.assert_series_equal(ds_result, pd_result)

    def test_slice_then_len(self, frames):
        pd_df, ds = frames
        pd_result = pd_df['col'].str.slice(1, 4).str.len()
        ds_result = ds['col'].str.slice(1, 4).str.len().to_pandas()
        pd.testing.assert_series_equal(ds_result, pd_result)
