import numpy as np
from interClusLib.IntervalData import IntervalData
from typing import Dict, Optional, Union
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class InversionAction(Enum):
    """Actions to take when inverted intervals are found"""
    IGNORE = "ignore"           # Keep inverted intervals as-is
    SWAP = "swap"              # Swap lower and upper bounds
    REMOVE = "remove"          # Remove rows with inverted intervals
    SET_NAN = "set_nan"        # Set inverted intervals to NaN


class InvertedIntervalHandler:
    """
    Class for detecting and handling inverted interval data
    
    Inverted intervals occur when the lower bound is greater than the upper bound,
    which violates the fundamental property of intervals.

    Intervals with lower > upper by no more than `tolerance` are treated as rounding noise rather
    than as inverted: they are not counted as inverted, but every action except 'ignore' sets both of
    their bounds to their mean, so that no interval with lower > upper is left behind.
    Rows with a missing or infinite bound are skipped (see MissingValueImputor).
    """
    
    def __init__(self, tolerance: float = 1e-10):
        """
        Initialize the inverted interval checker
        
        Args:
            tolerance: Small tolerance for numerical comparison (lower > upper + tolerance)
        """
        self.tolerance = tolerance
        self._last_check_results = None
    
    def check_intervals(self, interval_data: 'IntervalData') -> Dict[str, any]:
        """
        Check for inverted intervals in the data (skips rows with missing values)
        
        Args:
            interval_data: IntervalData instance to check
            
        Returns:
            Dictionary containing check results with keys:
            - 'has_inverted': bool, whether any inverted intervals exist
            - 'total_inverted': int, total number of inverted intervals
            - 'inverted_by_feature': dict, inverted count per feature
            - 'inverted_rows': list, row indices with inverted intervals
            - 'inverted_details': list of dicts with detailed information
            - 'near_inverted_details': intervals with 0 < lower - upper <= tolerance (same keys)
        """
        results = {
            'has_inverted': False,
            'total_inverted': 0,
            'inverted_by_feature': {},
            'inverted_rows': set(),
            'inverted_details': [],
            'near_inverted_details': [],
        }
        
        # Check each interval feature
        for feature in interval_data.features:
            feature_results = self._check_feature_intervals(interval_data, feature)
            
            if feature_results['count'] > 0:
                results['has_inverted'] = True
                results['total_inverted'] += feature_results['count']
                results['inverted_by_feature'][feature] = feature_results['count']
                results['inverted_rows'].update(feature_results['rows'])
                results['inverted_details'].extend(feature_results['details'])
            results['near_inverted_details'].extend(feature_results.get('near_details', []))
        
        # Convert set to sorted list for consistency
        results['inverted_rows'] = sorted(list(results['inverted_rows']))
        
        # Cache results
        self._last_check_results = results
        return results
    
    def _check_feature_intervals(self, interval_data: 'IntervalData', 
                               feature: str) -> Dict[str, any]:
        """Check intervals for a specific feature, skipping rows with missing values"""
        # Find the column pair for this feature
        lower_col, upper_col = interval_data.get_feature_columns(feature)
        
        if lower_col is None or upper_col is None:
            return {'count': 0, 'rows': [], 'details': []}
        
        # Get the data
        lower_values = interval_data.data[lower_col]
        upper_values = interval_data.data[upper_col]
        
        # Skip rows with missing or infinite values
        lo = lower_values.to_numpy(dtype=float, na_value=np.nan)
        up = upper_values.to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(lo) & np.isfinite(up)
        diff = np.where(valid, lo - up, -np.inf)

        def describe(mask):
            rows = lower_values.index[mask]
            # Row labels (DataFrame index); the fix methods address rows by label
            return rows, [{
                'row': row,
                'feature': feature,
                'lower_column': lower_col,
                'upper_column': upper_col,
                'lower_value': lower_values.loc[row],
                'upper_value': upper_values.loc[row],
                'difference': lower_values.loc[row] - upper_values.loc[row]
            } for row in rows]

        inverted_rows, details = describe(diff > self.tolerance)
        _, near_details = describe((diff > 0) & (diff <= self.tolerance))
        return {
            'count': len(inverted_rows),
            'rows': inverted_rows.tolist(),
            'details': details,
            'near_details': near_details,
        }
    
    def fix_inverted_intervals(self, interval_data: 'IntervalData', 
                             action: Union[str, InversionAction] = InversionAction.SWAP,
                             inplace: bool = False, 
                             return_format: str = 'intervaldata') -> Union['IntervalData', np.ndarray]:
        """
        Fix inverted intervals using the specified action
        
        Args:
            interval_data: IntervalData instance to fix
            action: Action to take (swap, remove, set_nan, set_equal, ignore)
            inplace: Whether to modify the original data or return a copy
            
        Returns:
            IntervalData instance with fixed intervals
        """
        if isinstance(action, str):
            try:
                action = InversionAction(action.lower())
            except ValueError:
                raise ValueError(f"Invalid action: {action}. Must be one of: {[e.value for e in InversionAction]}")
        
        # Work on copy unless inplace=True
        if inplace:
            result_data = interval_data
        else:
            result_data = interval_data.copy()
        
        # Check for inverted intervals
        check_results = self.check_intervals(interval_data)
        
        if action == InversionAction.IGNORE:
            logger.info(f"Ignoring {check_results['total_inverted']} inverted intervals.")
            return result_data

        if check_results['near_inverted_details']:
            result_data = self._collapse_near_inverted(result_data, check_results['near_inverted_details'], inplace)

        if not check_results['has_inverted']:
            logger.info("No inverted intervals found.")
            return result_data
        
        # Apply the specified action
        if action == InversionAction.SWAP:
            result_data = self._swap_inverted_intervals(result_data, check_results)
        elif action == InversionAction.REMOVE:
            result_data = self._remove_inverted_rows(result_data, check_results)
        elif action == InversionAction.SET_NAN:
            result_data = self._set_inverted_to_nan(result_data, check_results)
        
        if inplace and result_data is not interval_data:
            interval_data.data = result_data.data
            return interval_data
        return result_data
    
    @staticmethod
    def _collapse_near_inverted(interval_data, details, inplace):
        """Set both bounds of intervals inverted by no more than the tolerance to their mean."""
        data_copy = interval_data.data.copy()
        for d in details:
            mean = (data_copy.at[d['row'], d['lower_column']] + data_copy.at[d['row'], d['upper_column']]) / 2
            data_copy.at[d['row'], d['lower_column']] = mean
            data_copy.at[d['row'], d['upper_column']] = mean
        logger.info(f"Set {len(details)} interval(s) inverted within the tolerance to a single point.")
        if inplace:
            interval_data.data = data_copy
            return interval_data
        return IntervalData(data_copy)

    def _swap_inverted_intervals(self, interval_data: 'IntervalData', 
                               check_results: Dict) -> 'IntervalData':
        """Swap lower and upper bounds for inverted intervals"""
        data_copy = interval_data.data.copy()
        swapped_count = 0
        
        for detail in check_results['inverted_details']:
            row = detail['row']
            lower_col = detail['lower_column']
            upper_col = detail['upper_column']
            
            # Swap the values
            lower_val = data_copy.at[row, lower_col]
            upper_val = data_copy.at[row, upper_col]
            
            data_copy.at[row, lower_col] = upper_val
            data_copy.at[row, upper_col] = lower_val
            swapped_count += 1
        
        logger.info(f"Swapped bounds for {swapped_count} inverted intervals.")
        
        # Return new IntervalData instance
        return IntervalData(data_copy)
    
    def _remove_inverted_rows(self, interval_data: 'IntervalData', 
                            check_results: Dict) -> 'IntervalData':
        """Remove rows containing inverted intervals. The remaining rows keep their original index labels."""
        data_copy = interval_data.data.copy()
        rows_to_remove = check_results['inverted_rows']
        
        if rows_to_remove:
            data_copy = data_copy.drop(index=rows_to_remove)
            logger.info(f"Removed {len(rows_to_remove)} rows with inverted intervals.")
        
        return IntervalData(data_copy)
    
    def _set_inverted_to_nan(self, interval_data: 'IntervalData', 
                           check_results: Dict) -> 'IntervalData':
        """Set inverted interval bounds to NaN"""
        data_copy = interval_data.data.copy()
        nan_count = 0
        
        for detail in check_results['inverted_details']:
            row = detail['row']
            lower_col = detail['lower_column']
            upper_col = detail['upper_column']
            
            data_copy.at[row, lower_col] = np.nan
            data_copy.at[row, upper_col] = np.nan
            nan_count += 1
        
        logger.info(f"Set {nan_count} inverted intervals to NaN.")
        
        return IntervalData(data_copy)
    
    def print_report(self, interval_data: 'IntervalData', 
                    detailed: bool = False) -> None:
        """
        Print a simple report about inverted intervals
        
        Args:
            interval_data: IntervalData instance to analyze
            detailed: Whether to show detailed information for each inverted interval
        """
        results = self.check_intervals(interval_data)
        
        print("=== Inverted Interval Analysis Report ===")
        print(f"Total samples: {len(interval_data)}")
        print(f"Total features: {interval_data.n_features}")
        print(f"Has inverted intervals: {results['has_inverted']}")
        print(f"Total inverted intervals: {results['total_inverted']}")
        
        if results['has_inverted']:
            print(f"Affected rows: {len(results['inverted_rows'])}")
            print(f"Percentage of affected samples: {len(results['inverted_rows'])/len(interval_data)*100:.2f}%")
            
            print("\nInverted intervals by feature:")
            for feature, count in results['inverted_by_feature'].items():
                percentage = count / len(interval_data) * 100
                print(f"  {feature}: {count} ({percentage:.2f}%)")
            
            if detailed and results['inverted_details']:
                print("\nDetailed inverted interval information:")
                for i, detail in enumerate(results['inverted_details'][:10], 1):  # Show first 10
                    print(f"  {i:2d}. Row {detail['row']:3d}, Feature '{detail['feature']}': "
                          f"{detail['lower_value']:.4f} > {detail['upper_value']:.4f} "
                          f"(diff: {detail['difference']:.4f})")
                
                if len(results['inverted_details']) > 10:
                    print(f"  ... and {len(results['inverted_details']) - 10} more")
        else:
            print("✓ No inverted intervals detected!")
    
    def get_last_results(self) -> Optional[Dict]:
        """Get results from the last check_intervals call"""
        return self._last_check_results
    
    @staticmethod
    def validate_and_fix(interval_data: 'IntervalData', 
                        action: Union[str, InversionAction] = InversionAction.SWAP,
                        tolerance: float = 1e-10,
                        show_report: bool = True) -> 'IntervalData':
        """
        Convenience method to check and fix inverted intervals in one call
        
        Args:
            interval_data: IntervalData instance to process
            action: Action to take for inverted intervals
            tolerance: Tolerance for numerical comparison
            show_report: Whether to print a report
            
        Returns:
            IntervalData instance with fixed intervals
        """
        checker = InvertedIntervalHandler(tolerance=tolerance)
        
        if show_report:
            checker.print_report(interval_data)
        
        return checker.fix_inverted_intervals(interval_data, action=action)