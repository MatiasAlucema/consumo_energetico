"""Data quality checks and validation for energy & weather datasets.

Usage:
    from voltix.data_quality import DataQualityReport, validate_energy, validate_weather, validate_merged

Each validator returns a DataQualityReport with pass/fail checks and warnings.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CheckResult:
    """Single quality check result."""

    name: str
    passed: bool
    message: str
    severity: str = "error"  # "error" | "warning"


@dataclass
class DataQualityReport:
    """Aggregated quality report for a dataset."""

    dataset_name: str
    total_rows: int = 0
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def warnings(self) -> List[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "warning"]

    @property
    def errors(self) -> List[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    def summary(self) -> str:
        lines = [
            f"=== Data Quality: {self.dataset_name} ({self.total_rows} rows) ===",
            f"  Checks: {len(self.checks)} total, "
            f"{sum(c.passed for c in self.checks)} passed, "
            f"{len(self.errors)} errors, {len(self.warnings)} warnings",
        ]
        for c in self.checks:
            icon = "PASS" if c.passed else ("WARN" if c.severity == "warning" else "FAIL")
            lines.append(f"  [{icon}] {c.name}: {c.message}")
        return "\n".join(lines)

    def log_report(self):
        if self.passed:
            logger.info(self.summary())
        else:
            logger.warning(self.summary())

    def raise_on_errors(self):
        if not self.passed:
            msg = "\n".join(f"  - {c.name}: {c.message}" for c in self.errors)
            raise DataQualityError(
                f"Data quality checks failed for '{self.dataset_name}':\n{msg}"
            )


class DataQualityError(Exception):
    """Raised when critical data quality checks fail."""

    pass


# ──────────────────────────────
# Generic checks
# ──────────────────────────────

def check_not_empty(df: pd.DataFrame, name: str) -> CheckResult:
    if len(df) == 0:
        return CheckResult(name="not_empty", passed=False, message=f"{name} is empty (0 rows)")
    return CheckResult(name="not_empty", passed=True, message=f"{len(df)} rows")


def check_no_duplicates(df: pd.DataFrame, subset: List[str]) -> CheckResult:
    n_dups = df.duplicated(subset=subset).sum()
    if n_dups > 0:
        return CheckResult(
            name="no_duplicates",
            passed=False,
            message=f"{n_dups} duplicate rows on {subset}",
            severity="warning",
        )
    return CheckResult(name="no_duplicates", passed=True, message="No duplicates")


def check_nulls(df: pd.DataFrame, critical_cols: List[str], warn_cols: Optional[List[str]] = None) -> List[CheckResult]:
    results = []
    for col in critical_cols:
        if col not in df.columns:
            results.append(CheckResult(
                name=f"nulls_{col}", passed=False,
                message=f"Column '{col}' missing from DataFrame",
            ))
            continue
        n_nulls = df[col].isna().sum()
        pct = n_nulls / len(df) * 100 if len(df) > 0 else 0
        if n_nulls > 0:
            results.append(CheckResult(
                name=f"nulls_{col}", passed=False,
                message=f"{n_nulls} nulls ({pct:.1f}%) in critical column '{col}'",
            ))
        else:
            results.append(CheckResult(
                name=f"nulls_{col}", passed=True,
                message=f"No nulls in '{col}'",
            ))

    for col in (warn_cols or []):
        if col not in df.columns:
            continue
        n_nulls = df[col].isna().sum()
        pct = n_nulls / len(df) * 100 if len(df) > 0 else 0
        if n_nulls > 0:
            results.append(CheckResult(
                name=f"nulls_{col}", passed=False,
                message=f"{n_nulls} nulls ({pct:.1f}%) in '{col}'",
                severity="warning",
            ))
    return results


def check_value_range(df: pd.DataFrame, col: str, min_val: float, max_val: float, severity: str = "warning") -> CheckResult:
    if col not in df.columns:
        return CheckResult(name=f"range_{col}", passed=False, message=f"Column '{col}' missing")
    actual_min = df[col].min()
    actual_max = df[col].max()
    out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
    if out_of_range > 0:
        return CheckResult(
            name=f"range_{col}", passed=False,
            message=f"{out_of_range} values outside [{min_val}, {max_val}] (actual: [{actual_min:.2f}, {actual_max:.2f}])",
            severity=severity,
        )
    return CheckResult(
        name=f"range_{col}", passed=True,
        message=f"All values in [{min_val}, {max_val}] (actual: [{actual_min:.2f}, {actual_max:.2f}])",
    )


def check_temporal_gaps(df: pd.DataFrame, datetime_col: str, expected_freq_minutes: int, max_gap_tolerance: int = 3) -> CheckResult:
    """Check for unexpected gaps in time series data."""
    if datetime_col not in df.columns:
        return CheckResult(name="temporal_gaps", passed=False, message=f"Column '{datetime_col}' missing")

    dt = pd.to_datetime(df[datetime_col]).sort_values()
    diffs = dt.diff().dropna()
    expected = pd.Timedelta(minutes=expected_freq_minutes)
    max_allowed = expected * max_gap_tolerance

    large_gaps = diffs[diffs > max_allowed]
    if len(large_gaps) > 0:
        largest = large_gaps.max()
        return CheckResult(
            name="temporal_gaps", passed=False,
            message=f"{len(large_gaps)} gaps > {max_gap_tolerance}x expected ({expected_freq_minutes}min). Largest: {largest}",
            severity="warning",
        )
    return CheckResult(
        name="temporal_gaps", passed=True,
        message=f"No gaps > {max_gap_tolerance}x expected frequency ({expected_freq_minutes}min)",
    )


def check_monotonic(df: pd.DataFrame, datetime_col: str) -> CheckResult:
    """Check datetime column is monotonically increasing."""
    if datetime_col not in df.columns:
        return CheckResult(name="monotonic", passed=False, message=f"Column '{datetime_col}' missing")
    dt = pd.to_datetime(df[datetime_col])
    if not dt.is_monotonic_increasing:
        n_violations = (dt.diff().dropna() < pd.Timedelta(0)).sum()
        return CheckResult(
            name="monotonic", passed=False,
            message=f"Datetime not monotonic: {n_violations} backwards jumps",
        )
    return CheckResult(name="monotonic", passed=True, message="Datetime is monotonically increasing")


# ──────────────────────────────
# Domain-specific validators
# ──────────────────────────────

def validate_energy(df: pd.DataFrame) -> DataQualityReport:
    """Run all quality checks on energy consumption DataFrame."""
    report = DataQualityReport(dataset_name="energy", total_rows=len(df))

    report.checks.append(check_not_empty(df, "energy"))
    report.checks.append(check_no_duplicates(df, subset=["Date & Time"]))
    report.checks.extend(check_nulls(df, critical_cols=["Date & Time", "Usage_kW"]))
    report.checks.append(check_value_range(df, "Usage_kW", min_val=0, max_val=100))
    report.checks.append(check_temporal_gaps(df, "Date & Time", expected_freq_minutes=15))
    report.checks.append(check_monotonic(df, "Date & Time"))

    report.log_report()
    return report


def validate_weather(df: pd.DataFrame) -> DataQualityReport:
    """Run all quality checks on weather DataFrame."""
    report = DataQualityReport(dataset_name="weather", total_rows=len(df))

    report.checks.append(check_not_empty(df, "weather"))
    report.checks.append(check_no_duplicates(df, subset=["Date & Time"]))
    report.checks.extend(check_nulls(
        df,
        critical_cols=["Date & Time", "temp"],
        warn_cols=["humidity", "pressure", "wind_speed"],
    ))
    report.checks.append(check_value_range(df, "temp", min_val=-50, max_val=60))
    report.checks.append(check_value_range(df, "humidity", min_val=0, max_val=100))
    report.checks.append(check_temporal_gaps(df, "Date & Time", expected_freq_minutes=60))
    report.checks.append(check_monotonic(df, "Date & Time"))

    report.log_report()
    return report


def validate_merged(df: pd.DataFrame) -> DataQualityReport:
    """Run quality checks on merged energy+weather DataFrame."""
    report = DataQualityReport(dataset_name="merged", total_rows=len(df))

    report.checks.append(check_not_empty(df, "merged"))

    # Check that merge didn't inflate rows
    report.checks.append(check_no_duplicates(df, subset=["Date & Time"]))

    # Critical columns post-merge
    critical = ["Date & Time", "Usage_kW", "temp"]
    warn = ["humidity", "pressure", "wind_speed", "cloud_coverage"]
    report.checks.extend(check_nulls(df, critical_cols=critical, warn_cols=warn))

    # Null percentage across all columns
    total_nulls = df.isna().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    null_pct = total_nulls / total_cells * 100 if total_cells > 0 else 0
    report.checks.append(CheckResult(
        name="overall_null_pct",
        passed=null_pct < 5,
        message=f"Overall null rate: {null_pct:.2f}% ({total_nulls}/{total_cells})",
        severity="warning" if null_pct < 10 else "error",
    ))

    report.log_report()
    return report
