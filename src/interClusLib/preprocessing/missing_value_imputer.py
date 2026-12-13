from __future__ import annotations
import numpy as np
import pandas as pd
import warnings
from typing import Dict, Optional, Union
from enum import Enum
from interClusLib import IntervalData
import logging

logger = logging.getLogger(__name__)

class MissingValueAction(Enum):
    """Actions to take when missing values are found"""
    IGNORE = "ignore"           # Keep missing values as-is
    DROP_ROWS = "drop_rows"     # Remove rows with missing values
    FILL_MEAN = "fill_mean"     # Fill from mean midpoint / width of complete intervals
    FILL_MEDIAN = "fill_median" # Fill from median midpoint / width of complete intervals
    FILL_MODE = "fill_mode"     # Fill from most frequent midpoint / width of complete intervals
    FILL_FORWARD = "fill_forward" # Forward fill
    FILL_BACKWARD = "fill_backward" # Backward fill
    FILL_CUSTOM = "fill_custom" # Fill with custom value


def _missing(values: pd.Series) -> pd.Series:
    """NaN or ±inf: an infinite bound cannot be used by any distance, so it is treated as missing."""
    missing = values.isna()
    if pd.api.types.is_numeric_dtype(values):
        missing |= np.isinf(values.to_numpy(dtype=float, na_value=np.nan))
    return missing


class MissingValueImputer:
    """
    Handler for detecting and processing missing values in interval data
    
    Missing values in interval data can occur in lower bounds, upper bounds, or both.
    This handler provides various strategies for detecting and handling such missing values.
    Infinite bounds (±inf) are treated as missing: they are reported by check_missing_values and
    replaced or dropped like NaN by every action except 'ignore'.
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
        lower_col, upper_col = interval_data.get_feature_columns(feature)
        
        if lower_col is None or upper_col is None:
            return {'count': 0, 'rows': [], 'details': []}
        
        # Get the data
        lower_values = interval_data.data[lower_col]
        upper_values = interval_data.data[upper_col]
        
        # Find missing values (NaN or ±inf)
        lower_missing = _missing(lower_values)
        upper_missing = _missing(upper_values)
        any_missing = lower_missing | upper_missing
        
        # Row labels (DataFrame index) of rows with a missing bound
        missing_rows = lower_values.index[any_missing.to_numpy()]
        
        # Create detailed information
        details = []
        for row in missing_rows:
            lower_is_missing = bool(lower_missing.loc[row])
            upper_is_missing = bool(upper_missing.loc[row])
            
            missing_type = 'both' if (lower_is_missing and upper_is_missing) else \
                          'lower' if lower_is_missing else 'upper'
            
            details.append({
                'row': row,
                'feature': feature,
                'lower_column': lower_col,
                'upper_column': upper_col,
                'lower_value': lower_values.loc[row],
                'upper_value': upper_values.loc[row],
                'lower_missing': lower_is_missing,
                'upper_missing': upper_is_missing,
                'missing_type': missing_type
            })
        
        return {
            'count': len(missing_rows),
            'rows': missing_rows.tolist(),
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
            logger.info("No missing values found.")
            return result_data
        
        if action == MissingValueAction.IGNORE:
            logger.info(f"Ignoring {check_results['total_missing']} missing values.")
            return result_data

        # Infinite bounds are handled exactly like NaN from here on
        data_copy = result_data.data.copy()
        n_inf = 0
        for lower_col, upper_col in result_data.interval_pairs:
            for col in (lower_col, upper_col):
                if pd.api.types.is_numeric_dtype(data_copy[col]):
                    inf = np.isinf(data_copy[col].to_numpy(dtype=float, na_value=np.nan))
                    if inf.any():
                        n_inf += int(inf.sum())
                        data_copy.loc[inf, col] = np.nan
        if n_inf:
            logger.info(f"Treating {n_inf} infinite bound(s) as missing.")
            if inplace:
                result_data.data = data_copy
            else:
                result_data = IntervalData(data_copy)
        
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
        
        if inplace and result_data is not interval_data:
            interval_data.data = result_data.data
            return interval_data
        return result_data
    
    def _drop_rows_with_missing(self, interval_data, check_results: Dict):
        """Remove rows containing missing values. The remaining rows keep their original index labels."""
        data_copy = interval_data.data.copy()
        rows_to_remove = check_results['missing_rows']
        
        if rows_to_remove:
            data_copy = data_copy.drop(index=rows_to_remove)
            logger.info(f"Removed {len(rows_to_remove)} rows with missing values.")
        
        return IntervalData(data_copy)
    
    @staticmethod
    def _statistic(values: pd.Series, statistic: str, what: str = "values") -> float:
        if statistic == 'mean':
            return values.mean()
        if statistic == 'median':
            return values.median()
        # Mode: only meaningful when some value repeats. For continuous data every value is unique and
        # pandas returns all of them sorted, so taking the first would silently fill with the minimum.
        counts = values.value_counts()
        if len(counts) == 0:
            return np.nan
        if counts.iloc[0] <= 1:
            warnings.warn(f"fill_mode: no {what} value occurs more than once (continuous data), "
                          "so the mode is undefined; using the median instead.")
            return values.median()
        tied = counts.index[counts == counts.iloc[0]]
        return float(np.min(tied))    # several equally frequent values: the smallest, as pandas' mode()

    def _fill_with_statistic(self, interval_data, statistic: str):
        """
        Fill missing bounds from statistics of the complete intervals of the same feature.

        Midpoint and width statistics (mean, median or mode) are taken over rows where both bounds are
        present. A row missing both bounds gets [mid - width/2, mid + width/2]; a row missing one bound
        gets the other bound -/+ the width. Filling each bound column on its own could produce
        intervals with lower > upper.
        """
        data_copy = interval_data.data.copy()
        filled_count = 0

        for lower_col, upper_col in interval_data.interval_pairs:
            lower, upper = data_copy[lower_col], data_copy[upper_col]
            lower_missing, upper_missing = lower.isna(), upper.isna()
            if not (lower_missing.any() or upper_missing.any()):
                continue

            complete = ~lower_missing & ~upper_missing
            if not complete.any():
                warnings.warn(f"No complete intervals for '{lower_col}'/'{upper_col}'; missing values left as NaN.")
                continue

            mid = self._statistic((lower[complete] + upper[complete]) / 2, statistic, f"'{lower_col}'/'{upper_col}' midpoint")
            width = self._statistic(upper[complete] - lower[complete], statistic, f"'{lower_col}'/'{upper_col}' width")

            both = lower_missing & upper_missing
            only_lower = lower_missing & ~upper_missing
            only_upper = upper_missing & ~lower_missing

            data_copy.loc[both, lower_col] = mid - width / 2
            data_copy.loc[both, upper_col] = mid + width / 2
            data_copy.loc[only_lower, lower_col] = upper[only_lower] - width
            data_copy.loc[only_upper, upper_col] = lower[only_upper] + width
            filled_count += int(lower_missing.sum() + upper_missing.sum())

        logger.info(f"Filled {filled_count} missing values with {statistic}.")

        return IntervalData(data_copy)

    @staticmethod
    def _warn_if_inverted(data, interval_pairs, method: str) -> None:
        """Column-wise fills can create lower > upper; warn so the user can run InvertedIntervalHandler."""
        n_inverted = sum(int((data[lo] > data[up]).sum()) for lo, up in interval_pairs)
        if n_inverted:
            warnings.warn(
                f"{method} fill produced {n_inverted} inverted interval(s) (lower > upper). "
                "Use InvertedIntervalHandler to fix them, or fill_mean / fill_median instead."
            )

    def _fill_forward_backward(self, interval_data, method: str):
        """Fill missing values using forward or backward fill (each bound column on its own)"""
        data_copy = interval_data.data.copy()
        filled_count = 0

        for lower_col, upper_col in interval_data.interval_pairs:
            for col in [lower_col, upper_col]:
                if data_copy[col].isna().any():
                    missing_count = data_copy[col].isna().sum()
                    data_copy[col] = data_copy[col].ffill() if method == 'forward' else data_copy[col].bfill()
                    filled_count += missing_count - data_copy[col].isna().sum()

        self._warn_if_inverted(data_copy, interval_data.interval_pairs, method)
        remaining = sum(int(data_copy[col].isna().sum()) for pair in interval_data.interval_pairs for col in pair)
        if remaining:
            where = "first" if method == 'forward' else "last"
            warnings.warn(f"{method} fill left {remaining} missing value(s): there is no earlier/later value "
                          f"to copy into the {where} rows. Use another action for them.")
        logger.info(f"Filled {filled_count} missing values using {method} fill.")

        return IntervalData(data_copy)

    def _fill_with_custom_value(self, interval_data, fill_value: float):
        """Fill missing values with a custom value"""
        data_copy = interval_data.data.copy()
        filled_count = 0

        for lower_col, upper_col in interval_data.interval_pairs:
            for col in [lower_col, upper_col]:
                if data_copy[col].isna().any():
                    filled_count += data_copy[col].isna().sum()
                    data_copy[col] = data_copy[col].fillna(fill_value)

        self._warn_if_inverted(data_copy, interval_data.interval_pairs, "custom value")
        logger.info(f"Filled {filled_count} missing values with custom value {fill_value}.")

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
            if _missing(interval_data.data[lower_col]).any() or _missing(interval_data.data[upper_col]).any():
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
        imputor = MissingValueImputer()
        
        if show_report:
            imputor.print_report(interval_data)
        
        return imputor.fix_missing_values(interval_data, action=action, fill_value=fill_value)


# Old (misspelled) name, still usable with a DeprecationWarning
from interClusLib._compat import deprecated_alias as _deprecated_alias  # noqa: E402

MissingValueImputor = _deprecated_alias(MissingValueImputer, 'MissingValueImputor')
