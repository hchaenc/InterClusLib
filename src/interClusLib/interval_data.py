"""IntervalData: a table of interval features stored as '<feature>_lower' / '<feature>_upper' columns."""
import logging
import os
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from interClusLib._columns import interval_pairs

logger = logging.getLogger(__name__)


class IntervalData:
    """
    A table of interval features.

    Each feature is a pair of columns '<feature>_lower' and '<feature>_upper'. Other columns are kept
    but ignored by the algorithms. get_intervals() returns the bounds as an array of shape
    (n_samples, n_features, 2), the input format of every algorithm in the library.
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize IntervalData with a pandas DataFrame
        
        Args:
            data: Pandas DataFrame containing interval data
        """
        self._data = self._validate_data(data)
        self._pairs = None
    
    def _validate_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Validate input data"""
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input data must be a Pandas DataFrame!")
        return data
    
    @property
    def data(self) -> pd.DataFrame:
        """Get the underlying DataFrame"""
        return self._data

    @data.setter
    def data(self, value: pd.DataFrame) -> None:
        """Replace the underlying DataFrame and reset cached column info"""
        self._data = self._validate_data(value)
        self._pairs = None

    def _feature_pairs(self) -> List[Tuple[str, str, str]]:
        if self._pairs is None:
            self._pairs = interval_pairs(self._data.columns)
        return self._pairs

    @property
    def columns(self) -> List[str]:
        """Get all column names"""
        return self._data.columns.tolist()
    
    @property
    def features(self) -> List[str]:
        """Names of the interval features, i.e. of the complete '<feature>_lower' / '<feature>_upper' pairs."""
        return [feature for feature, _, _ in self._feature_pairs()]

    @property
    def interval_pairs(self) -> List[Tuple[str, str]]:
        """(lower_column, upper_column) of every interval feature."""
        pairs = [(lower, upper) for _, lower, upper in self._feature_pairs()]
        if not pairs:
            raise ValueError("No valid interval columns detected. Ensure columns are formatted as "
                             "'<feature>_lower' and '<feature>_upper'.")
        return pairs

    def get_feature_columns(self, feature: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Get the (lower, upper) column names of a feature, matched exactly on the feature name.

        Returns (None, None) if the feature has no complete lower/upper pair.
        """
        for name, lower, upper in self._feature_pairs():
            if name == feature:
                return lower, upper
        return None, None

    @property
    def shape(self) -> Tuple[int, int]:
        """Get data shape"""
        return self._data.shape
    
    @property
    def n_samples(self) -> int:
        """Get number of samples"""
        return self._data.shape[0]
    
    @property
    def n_features(self) -> int:
        """Get number of interval features"""
        return len(self.features)
    
    # Factory methods for creating IntervalData instances
    @classmethod
    def from_csv(cls, file_path: str, **kwargs) -> 'IntervalData':
        """Create IntervalData from a CSV file; kwargs go to pandas.read_csv (e.g. index_col=0)."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} does not exist!")
        return cls(pd.read_csv(file_path, **kwargs))

    @classmethod
    def from_excel(cls, file_path: str, sheet_name: Union[str, int] = 0, **kwargs) -> 'IntervalData':
        """Create IntervalData from an Excel file (needs openpyxl); kwargs go to pandas.read_excel."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} does not exist!")
        return cls(pd.read_excel(file_path, sheet_name=sheet_name, **kwargs))

    @classmethod
    def make_random_data(cls, n_samples: int, n_features: int, lower: float = 0, upper: float = 100,
                         random_state: Optional[int] = None) -> 'IntervalData':
        """Same as interClusLib.datasets.make_random_data."""
        from interClusLib.datasets import make_random_data
        return cls(make_random_data(n_samples, n_features, lower, upper, random_state).data)

    @classmethod
    def make_interval_blobs(cls, **kwargs) -> 'IntervalData':
        """Same as interClusLib.datasets.make_interval_blobs."""
        from interClusLib.datasets import make_interval_blobs
        return cls(make_interval_blobs(**kwargs).data)
    
    # Core functionality methods
    def get_intervals(self) -> np.ndarray:
        """
        Get interval data as numpy array with shape [n_samples, n_features, 2]
        
        Returns:
            3D numpy array where the last dimension contains [lower, upper] bounds
        """
        interval_data = []
        for lower, upper in self.interval_pairs:  # raises if there are no interval columns
            pair_data = self._data[[lower, upper]].to_numpy()
            interval_data.append(pair_data)
        
        return np.array(interval_data).transpose((1, 0, 2))
    
    
    def check(self, metric: Optional[str] = None, **kwargs):
        """
        Check the data for problems before clustering (nothing is changed); see
        interClusLib.preprocessing.check_interval_data. Returns a DataCheckReport; call .print() on it.
        """
        from interClusLib.preprocessing.data_check import check_interval_data
        return check_interval_data(self, metric=metric, **kwargs)

    def to_dataframe(self) -> pd.DataFrame:
        """Return copy of the underlying DataFrame"""
        return self._data.copy()
    
    def copy(self) -> 'IntervalData':
        """Create a deep copy of this IntervalData instance"""
        return IntervalData(self._data.copy())
    
    # I/O methods
    def save_to_csv(self, file_path: str, **kwargs) -> None:
        """Save data to CSV file"""
        self._data.to_csv(file_path, index=False, **kwargs)
        logger.info(f"Data saved to {file_path}")

    def save_to_excel(self, file_path: str, **kwargs) -> None:
        """Save data to Excel file"""
        self._data.to_excel(file_path, index=False, **kwargs)
        logger.info(f"Data saved to {file_path}")
    
    # Information methods
    def summary(self) -> None:
        """Print comprehensive data summary"""
        print("=== IntervalData Summary ===")
        print(f"Shape: {self.shape}")
        print(f"Number of samples: {self.n_samples}")
        print(f"Number of interval features: {self.n_features}")
        
        print("\n=== Statistical Summary ===")
        print(self._data.describe())
        
        print("\n=== Interval Features ===")
        for i, feature in enumerate(self.features, 1):
            lower, upper = self.get_feature_columns(feature)
            print(f"{i:2d}. {feature:<20} -> {lower} / {upper}")
        
        print(f"\n=== Column Names ({len(self.columns)}) ===")
        for i, col in enumerate(self.columns, 1):
            print(f"{i:2d}. {col}")
    
    def info(self) -> None:
        """Print basic data information"""
        print("=== IntervalData Info ===")
        print(f"Shape: {self.shape}")
        print(f"Features: {self.n_features}")
        print(f"Samples: {self.n_samples}")
        print(f"Memory usage: {self._data.memory_usage(deep=True).sum() / 1024:.2f} KB")
    
    # Magic methods for better usability
    def __len__(self) -> int:
        """Return number of samples"""
        return self.n_samples
    
    def __str__(self) -> str:
        """String representation"""
        return f"IntervalData(samples={self.n_samples}, features={self.n_features})"
    
    def __repr__(self) -> str:
        """Detailed string representation"""
        return (f"IntervalData(samples={self.n_samples}, features={self.n_features}, "
                f"columns={len(self.columns)})")
    
    def __getitem__(self, key) -> pd.DataFrame:
        """Allow indexing like a DataFrame"""
        return self._data[key]