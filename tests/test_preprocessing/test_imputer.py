import unittest
import io
import contextlib
import numpy as np
import pandas as pd
from interClusLib.IntervalData import IntervalData
from interClusLib.preprocessing import MissingValueImputor


def quiet(func, *args, **kwargs):
    """Run a function while discarding anything it prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


class TestMissingValueImputor(unittest.TestCase):
    """Test suite for MissingValueImputor."""

    def setUp(self):
        self.df = pd.DataFrame({
            'a_lower': [1.0, np.nan, 3.0, 4.0],
            'a_upper': [2.0, 5.0, np.nan, 6.0],
            'b_lower': [0.0, 1.0, 2.0, np.nan],
            'b_upper': [1.0, 2.0, 3.0, np.nan],
        })
        self.data = IntervalData(self.df)
        self.clean = IntervalData(pd.DataFrame({'a_lower': [1.0, 2.0], 'a_upper': [3.0, 4.0]}))
        self.imputor = MissingValueImputor()

    def test_check_missing_values(self):
        res = self.imputor.check_missing_values(self.data)
        self.assertTrue(res['has_missing'])
        self.assertEqual(res['total_missing'], 3)  # rows with a missing bound, counted per feature
        self.assertEqual(res['missing_by_feature'], {'a': 2, 'b': 1})
        self.assertEqual(res['missing_rows'], [1, 2, 3])
        types = {(d['row'], d['feature']): d['missing_type'] for d in res['missing_details']}
        self.assertEqual(types, {(1, 'a'): 'lower', (2, 'a'): 'upper', (3, 'b'): 'both'})
        self.assertIs(self.imputor.get_last_results(), res)

    def test_has_missing_values(self):
        self.assertTrue(self.imputor.has_missing_values(self.data))
        self.assertFalse(self.imputor.has_missing_values(self.clean))

    def test_no_missing_returns_equal_copy(self):
        out = quiet(self.imputor.fix_missing_values, self.clean, action='fill_mean')
        pd.testing.assert_frame_equal(out.data, self.clean.data)
        self.assertIsNot(out, self.clean)

    def test_ignore(self):
        out = quiet(self.imputor.fix_missing_values, self.data, action='ignore')
        self.assertEqual(out.data.isna().sum().sum(), 4)

    def test_drop_rows(self):
        out = quiet(self.imputor.fix_missing_values, self.data, action='drop_rows')
        self.assertEqual(len(out), 1)
        self.assertEqual(out.data.loc[0, 'a_lower'], 1.0)

    def test_fill_mean_and_median(self):
        for action, stat in (('fill_mean', 'mean'), ('fill_median', 'median')):
            with self.subTest(action=action):
                out = quiet(self.imputor.fix_missing_values, self.data, action=action)
                self.assertEqual(out.data.isna().sum().sum(), 0)
                for col in self.df.columns:
                    expected = getattr(self.df[col], stat)()
                    for row in self.df.index[self.df[col].isna()]:
                        self.assertAlmostEqual(out.data.loc[row, col], expected)
                # Observed values are not changed
                mask = self.df.notna()
                pd.testing.assert_frame_equal(out.data[mask], self.df[mask])

    def test_fill_custom(self):
        out = quiet(self.imputor.fix_missing_values, self.data, action='fill_custom', fill_value=-1.0)
        self.assertEqual(out.data.isna().sum().sum(), 0)
        self.assertEqual(out.data.loc[1, 'a_lower'], -1.0)
        with self.assertRaises(ValueError):
            quiet(self.imputor.fix_missing_values, self.data, action='fill_custom')

    def test_fill_forward_backward(self):
        fwd = quiet(self.imputor.fix_missing_values, self.data, action='fill_forward')
        self.assertEqual(fwd.data.loc[1, 'a_lower'], 1.0)
        self.assertEqual(fwd.data.loc[2, 'a_upper'], 5.0)
        bwd = quiet(self.imputor.fix_missing_values, self.data, action='fill_backward')
        self.assertEqual(bwd.data.loc[1, 'a_lower'], 3.0)
        self.assertEqual(bwd.data.loc[2, 'a_upper'], 6.0)

    def test_original_not_modified(self):
        quiet(self.imputor.fix_missing_values, self.data, action='fill_mean')
        self.assertEqual(self.data.data.isna().sum().sum(), 4)

    def test_invalid_action(self):
        with self.assertRaises(ValueError):
            quiet(self.imputor.fix_missing_values, self.data, action='not_an_action')


if __name__ == '__main__':
    unittest.main()
