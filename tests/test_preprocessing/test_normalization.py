import unittest
import io
import contextlib
import numpy as np
import pandas as pd
from interClusLib.IntervalData import IntervalData
from interClusLib.preprocessing import (
    MinMaxNormalizer,
    ZScoreNormalizer,
    MidpointWidthNormalizer,
    RobustQuantileNormalizer,
)


def quiet(func, *args, **kwargs):
    """Run a function while discarding anything it prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


class TestNormalizers(unittest.TestCase):
    """Test suite for the interval normalizer classes."""

    def setUp(self):
        # 5 samples, 2 interval features
        self.df = pd.DataFrame({
            'a_lower': [1.0, 2.0, 5.0, 4.0, 0.0],
            'a_upper': [3.0, 6.0, 8.0, 7.0, 2.0],
            'b_lower': [10.0, 12.0, 8.0, 5.0, 20.0],
            'b_upper': [15.0, 14.0, 16.0, 10.0, 25.0],
        })
        self.data = IntervalData(self.df)

        self.df_outlier = pd.concat(
            [self.df, pd.DataFrame({'a_lower': [100.0], 'a_upper': [150.0],
                                    'b_lower': [200.0], 'b_upper': [300.0]})],
            ignore_index=True,
        )

    def assert_valid_intervals(self, interval_data):
        x = interval_data.get_intervals()
        self.assertTrue(np.all(x[..., 0] <= x[..., 1] + 1e-12))

    # ---------- MinMaxNormalizer ----------
    def test_min_max_default_range(self):
        out = quiet(MinMaxNormalizer().fit_transform, self.data)
        x = out.get_intervals()
        self.assertEqual(x.shape, (5, 2, 2))
        for d in range(2):
            self.assertAlmostEqual(x[:, d, :].min(), 0.0)
            self.assertAlmostEqual(x[:, d, :].max(), 1.0)
        # The same affine map is applied to both bounds, so widths keep their order
        orig = self.data.get_intervals()
        for d in range(2):
            np.testing.assert_array_equal(
                np.argsort(orig[:, d, 1] - orig[:, d, 0], kind='stable'),
                np.argsort(x[:, d, 1] - x[:, d, 0], kind='stable'),
            )
        self.assert_valid_intervals(out)

    def test_min_max_custom_range(self):
        out = quiet(MinMaxNormalizer(feature_range=(-1, 1)).fit_transform, self.data)
        x = out.get_intervals()
        self.assertAlmostEqual(x.min(), -1.0)
        self.assertAlmostEqual(x.max(), 1.0)

    def test_min_max_inverse_roundtrip(self):
        n = MinMaxNormalizer()
        out = quiet(n.fit_transform, self.data)
        back = quiet(n.inverse_transform, out)
        np.testing.assert_allclose(back.get_intervals(), self.data.get_intervals(), atol=1e-12)

    def test_min_max_constant_feature(self):
        df = pd.DataFrame({'c_lower': [3.0, 3.0], 'c_upper': [3.0, 3.0]})
        out = quiet(MinMaxNormalizer().fit_transform, IntervalData(df))
        np.testing.assert_allclose(out.get_intervals(), 0.0)

    def test_min_max_keeps_nan(self):
        df = self.df.copy()
        df.loc[1, 'a_lower'] = np.nan
        out = quiet(MinMaxNormalizer().fit_transform, IntervalData(df))
        self.assertTrue(np.isnan(out.data.loc[1, 'a_lower']))
        self.assertEqual(out.data.isna().sum().sum(), 1)

    def test_min_max_inplace(self):
        data = IntervalData(self.df.copy())
        out = quiet(MinMaxNormalizer().fit_transform, data, inplace=True)
        self.assertIs(out, data)
        self.assertAlmostEqual(data.get_intervals().max(), 1.0)

    def test_not_fitted_raises(self):
        for cls in (MinMaxNormalizer, ZScoreNormalizer, MidpointWidthNormalizer, RobustQuantileNormalizer):
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(RuntimeError):
                    cls().transform(self.data)
                with self.assertRaises(RuntimeError):
                    cls().inverse_transform(self.data)

    # ---------- ZScoreNormalizer ----------
    def test_z_score_midpoints_standardized(self):
        out = quiet(ZScoreNormalizer().fit_transform, self.data)
        x = out.get_intervals()
        mid = x.mean(axis=2)
        np.testing.assert_allclose(mid.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(mid.std(axis=0, ddof=1), 1.0)
        self.assert_valid_intervals(out)

    def test_z_score_is_affine(self):
        """Both bounds get (x - mean) / std, so widths scale by the same 1/std as midpoints."""
        out = quiet(ZScoreNormalizer().fit_transform, self.data)
        x, orig = out.get_intervals(), self.data.get_intervals()
        std = orig.mean(axis=2).std(axis=0, ddof=1)
        np.testing.assert_allclose(x[..., 1] - x[..., 0], (orig[..., 1] - orig[..., 0]) / std)

    def test_affine_normalizers_keep_similarities(self):
        """Overlap-based similarities are invariant under MinMax and ZScore (affine per feature)."""
        from interClusLib.metric import SIMILARITY_FUNCTIONS
        orig = self.data.get_intervals()
        for cls in (MinMaxNormalizer, ZScoreNormalizer):
            x = quiet(cls().fit_transform, self.data).get_intervals()
            for name, sim in SIMILARITY_FUNCTIONS.items():
                with self.subTest(normalizer=cls.__name__, similarity=name):
                    np.testing.assert_allclose(sim(x, x), sim(orig, orig), atol=1e-12)

    def test_feature_columns_matched_exactly(self):
        df = pd.DataFrame({'MaxTemp_lower': [100.0, 200.0], 'MaxTemp_upper': [101.0, 201.0],
                           'Temp_lower': [0.0, 10.0], 'Temp_upper': [1.0, 11.0]})
        out = quiet(MinMaxNormalizer().fit_transform, IntervalData(df)).data
        np.testing.assert_allclose(out['Temp_lower'], [0.0, 10.0 / 11.0])
        np.testing.assert_allclose(out['MaxTemp_upper'], [1.0 / 101.0, 1.0])

    def test_z_score_inverse_roundtrip(self):
        n = ZScoreNormalizer()
        out = quiet(n.fit_transform, self.data)
        back = quiet(n.inverse_transform, out)
        np.testing.assert_allclose(back.get_intervals(), self.data.get_intervals(), atol=1e-12)

    # ---------- MidpointWidthNormalizer ----------
    def test_midpoint_width(self):
        out = quiet(MidpointWidthNormalizer().fit_transform, self.data)
        x = out.get_intervals()
        mid = x.mean(axis=2)
        width = x[..., 1] - x[..., 0]
        np.testing.assert_allclose(mid.min(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(mid.max(axis=0), 1.0)
        np.testing.assert_allclose(width.min(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(width.max(axis=0), 1.0)
        self.assert_valid_intervals(out)

    def test_midpoint_width_inverse_roundtrip(self):
        n = MidpointWidthNormalizer()
        out = quiet(n.fit_transform, self.data)
        back = quiet(n.inverse_transform, out)
        np.testing.assert_allclose(back.get_intervals(), self.data.get_intervals(), atol=1e-12)

    # ---------- RobustQuantileNormalizer ----------
    def test_robust_quantile_clips_outlier(self):
        out = quiet(RobustQuantileNormalizer(q_low=0.05, q_high=0.95).fit_transform, IntervalData(self.df_outlier))
        x = out.get_intervals()
        self.assertTrue(np.all((x >= 0) & (x <= 1)))
        # The outlier row is pushed to the upper clip value
        np.testing.assert_allclose(x[-1, :, 1], 1.0)

    def test_robust_quantile_inverse_unclipped(self):
        # With q_low=0, q_high=1 nothing is clipped, so the transform is invertible
        n = RobustQuantileNormalizer(q_low=0.0, q_high=1.0)
        out = quiet(n.fit_transform, self.data)
        back = quiet(n.inverse_transform, out)
        np.testing.assert_allclose(back.get_intervals(), self.data.get_intervals(), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
