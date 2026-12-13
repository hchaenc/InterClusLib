import unittest
import pandas as pd
import numpy as np
from interClusLib.IntervalData import IntervalData
from interClusLib.preprocessing import InvertedIntervalHandler, MissingValueImputor

class TestIntervalData(unittest.TestCase):
    """Test suite for the IntervalData class."""

    def setUp(self):
        """Set up test data for each test method."""
        # Create a sample DataFrame with interval data
        self.sample_data = pd.DataFrame({
            'feature_1_lower': [1.0, 2.0, 3.0],
            'feature_1_upper': [4.0, 5.0, 6.0],
            'feature_2_lower': [0.5, 1.5, 2.5],
            'feature_2_upper': [3.5, 4.5, 5.5]
        })
        
        # DataFrame with missing values
        self.data_with_missing = pd.DataFrame({
            'feature_1_lower': [1.0, np.nan, 3.0],
            'feature_1_upper': [4.0, 5.0, np.nan],
            'feature_2_lower': [0.5, 1.5, 2.5],
            'feature_2_upper': [3.5, np.nan, 5.5]
        })
        
        # DataFrame with invalid intervals (lower > upper)
        self.data_with_invalid = pd.DataFrame({
            'feature_1_lower': [1.0, 6.0, 3.0],
            'feature_1_upper': [4.0, 5.0, 6.0],
            'feature_2_lower': [0.5, 1.5, 2.5],
            'feature_2_upper': [3.5, 4.5, 5.5]
        })

    def test_initialization(self):
        """Test initialization of IntervalData."""
        # Test with valid data
        interval_data = IntervalData(self.sample_data)
        self.assertIsInstance(interval_data, IntervalData)
        self.assertEqual(len(interval_data.features), 2)
        self.assertEqual(len(interval_data.columns), 4)
        self.assertEqual(interval_data.n_samples, 3)
        self.assertEqual(interval_data.n_features, 2)
        
        # Test with non-DataFrame input
        with self.assertRaises(ValueError):
            IntervalData([1, 2, 3])

    def test_missing_values_are_kept(self):
        """IntervalData keeps NaN as-is; missing-value handling lives in MissingValueImputor."""
        interval_data = IntervalData(self.data_with_missing)
        self.assertEqual(interval_data.data.isna().sum().sum(), 3)

    def test_get_intervals(self):
        """Test the get_intervals method."""
        # Test with valid data
        interval_data = IntervalData(self.sample_data)
        intervals = interval_data.get_intervals()
        
        # Check shape: [n_samples, n_features, 2] where 2 represents [lower, upper]
        self.assertEqual(intervals.shape, (3, 2, 2))
        
        # Check specific values
        self.assertEqual(intervals[0, 0, 0], 1.0)  # First sample, first feature, lower bound
        self.assertEqual(intervals[0, 0, 1], 4.0)  # First sample, first feature, upper bound
        self.assertEqual(intervals[1, 1, 0], 1.5)  # Second sample, second feature, lower bound
        
        # Test with missing values
        interval_data_missing = IntervalData(self.data_with_missing)
        intervals_missing = interval_data_missing.get_intervals()
        
        # Check that shape is correct
        self.assertEqual(intervals_missing.shape, (3, 2, 2))
        
        # Check that NaN values are preserved
        self.assertTrue(np.isnan(intervals_missing[1, 0, 0]))  # Second sample, first feature, lower bound
        self.assertTrue(np.isnan(intervals_missing[2, 0, 1]))  # Third sample, first feature, upper bound

    def test_fix_inverted_intervals(self):
        """Inverted intervals are fixed by InvertedIntervalHandler (validate_intervals was removed)."""
        invalid_data = IntervalData(self.data_with_invalid)
        self.assertFalse(hasattr(invalid_data, "validate_intervals"))

        fixed = InvertedIntervalHandler().fix_inverted_intervals(invalid_data, action="swap")
        self.assertIsInstance(fixed, IntervalData)
        fixed_df = fixed.to_dataframe()
        self.assertEqual(fixed_df.loc[1, 'feature_1_lower'], 5.0)
        self.assertEqual(fixed_df.loc[1, 'feature_1_upper'], 6.0)
        # Original object is untouched
        self.assertEqual(invalid_data.data.loc[1, 'feature_1_lower'], 6.0)

    def test_data_setter_resets_cache(self):
        """Assigning .data replaces the DataFrame and recomputes features."""
        interval_data = IntervalData(self.sample_data)
        self.assertEqual(interval_data.features, ['feature_1', 'feature_2'])
        interval_data.data = pd.DataFrame({'x_lower': [0.0], 'x_upper': [1.0]})
        self.assertEqual(interval_data.features, ['x'])
        self.assertEqual(interval_data.interval_pairs, [('x_lower', 'x_upper')])
        with self.assertRaises(ValueError):
            interval_data.data = [1, 2, 3]

    def test_features_extraction(self):
        """Test extraction of feature names."""
        interval_data = IntervalData(self.sample_data)
        
        # Check feature names
        self.assertEqual(interval_data.features, ['feature_1', 'feature_2'])
        
        # Test with additional non-interval column
        data_with_extra = self.sample_data.copy()
        data_with_extra['other_column'] = [10, 20, 30]
        interval_data_extra = IntervalData(data_with_extra)
        
        # Should still only extract interval features
        self.assertEqual(interval_data_extra.features, ['feature_1', 'feature_2'])
        
        # Check all columns
        self.assertIn('other_column', interval_data_extra.columns)

    def test_random_data_generation(self):
        """Test the make_random_data class method."""
        # Generate random data
        n_samples = 10
        n_features = 3
        random_interval_data = IntervalData.make_random_data(n_samples, n_features)
        
        # Check if it's a valid IntervalData object
        self.assertIsInstance(random_interval_data, IntervalData)
        
        # Check dimensions
        intervals = random_interval_data.get_intervals()
        self.assertEqual(intervals.shape, (n_samples, n_features, 2))
        
        # Check that all lower bounds are less than or equal to upper bounds
        for i in range(n_samples):
            for j in range(n_features):
                self.assertLessEqual(intervals[i, j, 0], intervals[i, j, 1])

    def test_make_interval_blobs(self):
        """Test the make_interval_blobs class method."""
        # Generate interval blobs
        n_samples = 20
        n_clusters = 2
        n_dims = 2
        blob_data = IntervalData.make_interval_blobs(
            n_samples=n_samples, 
            n_clusters=n_clusters,
            n_dims=n_dims,
            random_state=42
        )
        
        # Check if it's a valid IntervalData object
        self.assertIsInstance(blob_data, IntervalData)
        
        # Check dimensions
        intervals = blob_data.get_intervals()
        self.assertEqual(intervals.shape, (n_samples, n_dims, 2))
        
        # Test with explicit samples per cluster
        samples_per_cluster = [5, 10]
        blob_data2 = IntervalData.make_interval_blobs(
            n_samples=samples_per_cluster,
            n_dims=2,
            random_state=42
        )
        
        intervals2 = blob_data2.get_intervals()
        self.assertEqual(intervals2.shape, (sum(samples_per_cluster), 2, 2))

    def test_to_dataframe(self):
        """Test the to_dataframe method."""
        interval_data = IntervalData(self.sample_data)
        df = interval_data.to_dataframe()
        
        # Should return the original DataFrame
        pd.testing.assert_frame_equal(df, self.sample_data)

    def test_check_missing_values(self):
        """Missing values are detected by MissingValueImputor."""
        imputor = MissingValueImputor()
        self.assertFalse(imputor.has_missing_values(IntervalData(self.sample_data)))
        self.assertTrue(imputor.has_missing_values(IntervalData(self.data_with_missing)))
        self.assertIs(type(imputor.has_missing_values(IntervalData(self.sample_data))), bool)

if __name__ == '__main__':
    unittest.main()