import unittest
import io
import contextlib
import numpy as np
import pandas as pd
from interClusLib.IntervalData import IntervalData
from interClusLib.preprocessing import InvertedIntervalHandler


def quiet(func, *args, **kwargs):
    """Run a function while discarding anything it prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


class TestInvertedIntervalHandler(unittest.TestCase):
    """Test suite for InvertedIntervalHandler."""

    def setUp(self):
        # Row 0: fine; row 1: x inverted; row 2: z inverted; row 3: all inverted
        self.df = pd.DataFrame({
            'x_lower': [1.0, 5.0, 1.0, 8.0], 'x_upper': [3.0, 2.0, 4.0, 3.0],
            'y_lower': [2.0, 1.0, 2.0, 9.0], 'y_upper': [5.0, 3.0, 6.0, 4.0],
            'z_lower': [0.0, 0.0, 7.0, 6.0], 'z_upper': [4.0, 2.0, 3.0, 2.0],
        })
        self.data = IntervalData(self.df)
        self.handler = InvertedIntervalHandler()

    def test_check_intervals(self):
        res = self.handler.check_intervals(self.data)
        self.assertTrue(res['has_inverted'])
        self.assertEqual(res['total_inverted'], 5)
        self.assertEqual(res['inverted_by_feature'], {'x': 2, 'y': 1, 'z': 2})
        self.assertEqual(res['inverted_rows'], [1, 2, 3])
        self.assertIs(self.handler.get_last_results(), res)

    def test_swap(self):
        out = quiet(self.handler.fix_inverted_intervals, self.data, action='swap')
        x = out.get_intervals()
        self.assertTrue(np.all(x[..., 0] <= x[..., 1]))
        self.assertEqual(out.data.loc[1, 'x_lower'], 2.0)
        self.assertEqual(out.data.loc[1, 'x_upper'], 5.0)
        # Valid intervals are untouched
        self.assertEqual(out.data.loc[1, 'y_lower'], 1.0)
        # Input is not modified
        self.assertEqual(self.data.data.loc[1, 'x_lower'], 5.0)

    def test_non_default_index(self):
        df = self.df.copy()
        df.index = [10, 11, 12, 13]
        data = IntervalData(df)
        self.assertEqual(self.handler.check_intervals(data)['inverted_rows'], [11, 12, 13])
        swapped = quiet(self.handler.fix_inverted_intervals, data, action='swap').data
        self.assertEqual((swapped.loc[11, 'x_lower'], swapped.loc[11, 'x_upper']), (2.0, 5.0))
        nan = quiet(self.handler.fix_inverted_intervals, data, action='set_nan').data
        self.assertTrue(np.isnan(nan.loc[11, 'x_lower']))
        removed = quiet(self.handler.fix_inverted_intervals, data, action='remove')
        self.assertEqual(len(removed), 1)

    def test_remove(self):
        out = quiet(self.handler.fix_inverted_intervals, self.data, action='remove')
        self.assertEqual(len(out), 1)
        pd.testing.assert_series_equal(out.data.iloc[0], self.df.iloc[0], check_names=False)

    def test_set_nan(self):
        out = quiet(self.handler.fix_inverted_intervals, self.data, action='set_nan')
        self.assertEqual(out.data.isna().sum().sum(), 10)  # 5 inverted intervals x 2 bounds
        self.assertTrue(np.isnan(out.data.loc[1, 'x_lower']))
        self.assertFalse(np.isnan(out.data.loc[1, 'y_lower']))

    def test_ignore(self):
        out = quiet(self.handler.fix_inverted_intervals, self.data, action='ignore')
        pd.testing.assert_frame_equal(out.data, self.df)

    def test_no_inverted(self):
        clean = IntervalData(self.df.iloc[[0]].reset_index(drop=True))
        res = self.handler.check_intervals(clean)
        self.assertFalse(res['has_inverted'])
        out = quiet(self.handler.fix_inverted_intervals, clean, action='swap')
        pd.testing.assert_frame_equal(out.data, clean.data)

    def test_nan_rows_are_skipped(self):
        df = self.df.copy()
        df.loc[1, 'x_lower'] = np.nan
        res = self.handler.check_intervals(IntervalData(df))
        self.assertEqual(res['inverted_by_feature']['x'], 1)

    def test_tolerance(self):
        df = pd.DataFrame({'a_lower': [1.0 + 1e-12], 'a_upper': [1.0]})
        self.assertFalse(InvertedIntervalHandler(tolerance=1e-10).check_intervals(IntervalData(df))['has_inverted'])
        self.assertTrue(InvertedIntervalHandler(tolerance=0.0).check_intervals(IntervalData(df))['has_inverted'])

    def test_validate_and_fix(self):
        out = quiet(InvertedIntervalHandler.validate_and_fix, self.data, action='swap', show_report=False)
        x = out.get_intervals()
        self.assertTrue(np.all(x[..., 0] <= x[..., 1]))

    def test_invalid_action(self):
        with self.assertRaises(ValueError):
            quiet(self.handler.fix_inverted_intervals, self.data, action='flip')


if __name__ == '__main__':
    unittest.main()
