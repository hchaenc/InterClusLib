"""Naming convention for interval columns: '<feature>_lower' and '<feature>_upper' (case-insensitive suffix)."""
import re

BOUND_COLUMN = re.compile(r"(.*)_(lower|upper)", re.IGNORECASE)


def split_bound_column(column):
    """('<feature>', 'lower' | 'upper') for a bound column, or None for any other column."""
    match = BOUND_COLUMN.fullmatch(str(column))
    return (match.group(1), match.group(2).lower()) if match else None


def group_bound_columns(columns):
    """{feature: {'lower': column, 'upper': column}} for every bound column, in column order."""
    groups = {}
    for col in columns:
        parts = split_bound_column(col)
        if parts:
            groups.setdefault(parts[0], {})[parts[1]] = col
    return groups


def interval_pairs(columns):
    """[(feature, lower_column, upper_column)] for every feature that has both bound columns."""
    return [(feature, g['lower'], g['upper']) for feature, g in group_bound_columns(columns).items()
            if 'lower' in g and 'upper' in g]
