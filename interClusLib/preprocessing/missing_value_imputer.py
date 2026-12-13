from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, Optional, Union
from enum import Enum
from interClusLib.IntervalData import IntervalData

class MissingValueAction(Enum):
    """Actions to take when missing values are found"""
    IGNORE = "ignore"           # Keep missing values as-is
    DROP_ROWS = "drop_rows"     # Remove rows with missing values
    FILL_MEAN = "fill_mean"     # Fill with mean of valid values
    FILL_MEDIAN = "fill_median" # Fill with median of valid values
    FILL_MODE = "fill_mode"     # Fill with most frequent value
    FILL_FORWARD = "fill_forward" # Forward fill
    FILL_BACKWARD = "fill_backward" # Backward fill
    FILL_CUSTOM = "fill_custom" # Fill with custom value


class MissingValueImputor:
    """
    Handler for detecting and processing missing values in interval data
    
    Missing values in interval data can occur in lower bounds, upper bounds, or both.
    This handler provides various strategies for detecting and handling such missing values.
    """
    
    def __init__(self):
        """
        Initialize the missing value handler
        """
        self._last_check_results = None
    
    def check_missing_values(self, interval_data) -> Dict[str, any]:
        """
        Check for missing values in the interval data
        
        Args:
            interval_data: IntervalData instance to check
            
        Returns:
            Dictionary containing check results with keys:
            - 'has_missing': bool, whether any missing values exist
            - 'total_missing': int, total number of missing intervals
            - 'missing_by_feature': dict, missing count per feature
            - 'missing_rows': list, row indices with missing values
            - 'missing_details': list of dicts with detailed information
        """
        results = {
            'has_missing': False,
            'total_missing': 0,
            'missing_by_feature': {},
            'missing_rows': set(),
            'missing_details': []
        }
        
        # Check each interval feature
        for feature in interval_data.features:
            feature_results = self._check_feature_missing_values(interval_data, feature)
            
            if feature_results['count'] > 0:
                results['has_missing'] = True
                results['total_missing'] += feature_results['count']
                results['missing_by_feature'][feature] = feature_results['count']
                results['missing_rows'].update(feature_results['rows'])
                results['missing_details'].extend(feature_results['details'])
        
        # Convert set to sorted list for consistency
        results['missing_rows'] = sorted(list(results['missing_rows']))
        
        # Cache results
        self._last_check_results = results
        return results
    
    def _check_feature_missing_values(self, interval_data, feature: str) -> Dict[str, any]:
        """Check missing values for a specific feature"""
        # Find the column pair for this feature
        lower_col = None
        upper_col = None
        
        for lower, upper in interval_data.interval_pairs:
            if feature in lower and feature in upper:
                lower_col = lower
                upper_col = upper
                break
        
        if lower_col is None or upper_col is None:
            return {'count': 0, 'rows': [], 'details': []}
        
        # Get the data
        lower_values = interval_data.data[lower_col]
        upper_values = interval_data.data[upper_col]
        
        # Find missing values
        lower_missing = pd.isna(lower_values)
        upper_missing = pd.isna(upper_values)
        any_missing = lower_missing | upper_missing
        
        missing_indices = np.where(any_missing)[0]
        
        # Create detailed information
        details = []
        for idx in missing_indices:
            lower_is_missing = pd.isna(lower_values.iloc[idx])
            upper_is_missing = pd.isna(upper_values.iloc[idx])
            
            missing_type = 'both' if (lower_is_missing and upper_is_missing) else \
                          'lower' if lower_is_missing else 'upper'
            
            details.append({
                'row': idx,
                'feature': feature,
                'lower_column': lower_col,
                'upper_column': upper_col,
                'lower_value': lower_values.iloc[idx],
                'upper_value': upper_values.iloc[idx],
                'lower_missing': lower_is_missing,
                'upper_missing': upper_is_missing,
                'missing_type': missing_type
            })
        
        return {
            'count': len(missing_indices),
            'rows': missing_indices.tolist(),
            'details': details
        }
    
    def fix_missing_values(self, interval_data, 
                          action: Union[str, MissingValueAction] = MissingValueAction.DROP_ROWS,
                          fill_value: Optional[float] = None,
                          inplace: bool = False):
        """
        Fix missing values using the specified action
        
        Args:
            interval_data: IntervalData instance to fix
            action: Action to take (drop_rows, fill_mean, fill_median, etc.)
            fill_value: Custom value to fill with (for FILL_CUSTOM action)
            inplace: Whether to modify the original data or return a copy
            
        Returns:
            IntervalData instance with fixed missing values
        """
        if isinstance(action, str):
            try:
                action = MissingValueAction(action.lower())
            except ValueError:
                raise ValueError(f"Invalid action: {action}. Must be one of: {[e.value for e in MissingValueAction]}")
        
        # Work on copy unless inplace=True
        if inplace:
            result_data = interval_data
        else:
            result_data = interval_data.copy()
        
        # Check for missing values
        check_results = self.check_missing_values(interval_data)
        
        if not check_results['has_missing']:
            print("No missing values found.")
            return result_data
        
        if action == MissingValueAction.IGNORE:
            print(f"Ignoring {check_results['total_missing']} missing values.")
            return result_data
        
        # Apply the specified action
        if action == MissingValueAction.DROP_ROWS:
            result_data = self._drop_rows_with_missing(result_data, check_results)
        elif action == MissingValueAction.FILL_MEAN:
            result_data = self._fill_with_statistic(result_data, 'mean')
        elif action == MissingValueAction.FILL_MEDIAN:
            result_data = self._fill_with_statistic(result_data, 'median')
        elif action == MissingValueAction.FILL_MODE:
            result_data = self._fill_with_statistic(result_data, 'mode')
        elif action == MissingValueAction.FILL_FORWARD:
            result_data = self._fill_forward_backward(result_data, method='forward')
        elif action == MissingValueAction.FILL_BACKWARD:
            result_data = self._fill_forward_backward(result_data, method='backward')
        elif action == MissingValueAction.FILL_CUSTOM:
            if fill_value is None:
                raise ValueError("fill_value must be provided for FILL_CUSTOM action")
            result_data = self._fill_with_custom_value(result_data, fill_value)
        
        return result_data
    
    def _drop_rows_with_missing(self, interval_data, check_results: Dict):
        """Remove rows containing missing values"""
        data_copy = interval_data.data.copy()
        rows_to_remove = check_results['missing_rows']
        
        if rows_to_remove:
            data_copy = data_copy.drop(index=rows_to_remove).reset_index(drop=True)
            print(f"Removed {len(rows_to_remove)} rows with missing values.")
        
        return IntervalData(data_copy)
    
    def _fill_with_statistic(self, interval_data, statistic: str):
        """Fill missing values with statistical measures (mean, median, mode)"""
        data_copy = interval_data.data.copy()
        filled_count = 0
        
        for lower_col, upper_col in interval_data.interval_pairs:
            for col in [lower_col, upper_col]:
                if data_copy[col].isna().any():
                    if statistic == 'mean':
                        fill_value = data_copy[col].mean()
                    elif statistic == 'median':
                        fill_value = data_copy[col].median()
                    elif statistic == 'mode':
                        mode_result = data_copy[col].mode()
                        fill_value = mode_result.iloc[0] if len(mode_result) > 0 else data_copy[col].mean()
                    
                    if not pd.isna(fill_value):
                        missing_count = data_copy[col].isna().sum()
                        data_copy = data_copy.fillna({col: fill_value})
                        filled_count += missing_count
        
        print(f"Filled {filled_count} missing values with {statistic}.")
        
        return IntervalData(data_copy)
    
    def _fill_forward_backward(self, interval_data, method: str):
        """Fill missing values using forward or backward fill"""
        data_copy = interval_data.data.copy()
        filled_count = 0
        
        for lower_col, upper_col in interval_data.interval_pairs:
            for col in [lower_col, upper_col]:
                if data_copy[col].isna().any():
                    missing_count = data_copy[col].isna().sum()
                    if method == 'forward':
                        data_copy[col].fillna(method='ffill', inplace=True)
                    else:  # backward
                        data_copy[col].fillna(method='bfill', inplace=True)
                    
                    filled_after = data_copy[col].isna().sum()
                    filled_count += missing_count - filled_after
        
        print(f"Filled {filled_count} missing values using {method} fill.")
        
        return IntervalData(data_copy)
    
    def _fill_with_custom_value(self, interval_data, fill_value: float):
        """Fill missing values with a custom value"""
        data_copy = interval_data.data.copy()
        filled_count = 0
        
        for lower_col, upper_col in interval_data.interval_pairs:
            for col in [lower_col, upper_col]:
                if data_copy[col].isna().any():
                    missing_count = data_copy[col].isna().sum()
                    data_copy[col].fillna(fill_value, inplace=True)
                    filled_count += missing_count
        
        print(f"Filled {filled_count} missing values with custom value {fill_value}.")
        
        return IntervalData(data_copy)
    
    def print_report(self, interval_data, detailed: bool = False) -> None:
        """
        Print a simple report about missing values
        
        Args:
            interval_data: IntervalData instance to analyze
            detailed: Whether to show detailed information for each missing value
        """
        results = self.check_missing_values(interval_data)
        
        print("=== Missing Value Analysis Report ===")
        print(f"Total samples: {len(interval_data)}")
        print(f"Total features: {interval_data.n_features}")
        print(f"Has missing values: {results['has_missing']}")
        print(f"Total missing intervals: {results['total_missing']}")
        
        if results['has_missing']:
            print(f"Affected rows: {len(results['missing_rows'])}")
            print(f"Percentage of affected samples: {len(results['missing_rows'])/len(interval_data)*100:.2f}%")
            
            print("\nMissing values by feature:")
            for feature, count in results['missing_by_feature'].items():
                percentage = count / len(interval_data) * 100
                print(f"  {feature}: {count} ({percentage:.2f}%)")
            
            if detailed and results['missing_details']:
                print("\nDetailed missing value information:")
                for i, detail in enumerate(results['missing_details'][:10], 1):  # Show first 10
                    missing_info = []
                    if detail['lower_missing']:
                        missing_info.append("lower")
                    if detail['upper_missing']:
                        missing_info.append("upper")
                    
                    print(f"  {i:2d}. Row {detail['row']:3d}, Feature '{detail['feature']}': "
                          f"Missing {', '.join(missing_info)} bound(s)")
                
                if len(results['missing_details']) > 10:
                    print(f"  ... and {len(results['missing_details']) - 10} more")
        else:
            print("✓ No missing values detected!")
    
    def has_missing_values(self, interval_data: 'IntervalData') -> bool:
        """
        Quick check if the data contains any missing values in interval columns
        
        Args:
            interval_data: IntervalData instance to check
            
        Returns:
            bool: True if any missing values found in interval columns
        """
        for lower_col, upper_col in interval_data.interval_pairs:
            if (interval_data.data[lower_col].isna().any() or 
                interval_data.data[upper_col].isna().any()):
                return True
        return False
    
    def get_last_results(self) -> Optional[Dict]:
        """Get results from the last check_missing_values call"""
        return self._last_check_results
    
    @staticmethod
    def validate_and_fix(interval_data, 
                        action: Union[str, MissingValueAction] = MissingValueAction.DROP_ROWS,
                        fill_value: Optional[float] = None,
                        show_report: bool = True):
        """
        Convenience method to check and fix missing values in one call
        
        Args:
            interval_data: IntervalData instance to process
            action: Action to take for missing values
            fill_value: Custom fill value (for FILL_CUSTOM action)
            show_report: Whether to print a report
            
        Returns:
            IntervalData instance with fixed missing values
        """
        imputor = MissingValueImputor()
        
        if show_report:
            imputor.print_report(interval_data)
        
        return imputor.fix_missing_values(interval_data, action=action, fill_value=fill_value)