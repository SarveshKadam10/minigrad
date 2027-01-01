import re

import numpy as np
import pandas as pd


HIGH_MISSING_THRESHOLD = 0.50
HIGH_CARDINALITY_RATIO = 0.50
HIGH_CARDINALITY_MIN_UNIQUE = 20
IDENTIFIER_UNIQUE_RATIO = 0.90


def detect_column_type(series):
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    non_null = series.dropna()

    if len(non_null) == 0:
        return "unknown"

    numeric_version = pd.to_numeric(
        non_null,
        errors="coerce",
    )

    numeric_ratio = (
        numeric_version
        .notna()
        .mean()
    )

    if numeric_ratio >= 0.9:
        return "numeric_text"

    if (
        series.dtype == "object"
        or isinstance(
            series.dtype,
            pd.StringDtype,
        )
    ):
        try:
            date_version = pd.to_datetime(
                non_null,
                errors="coerce",
            )

            date_ratio = (
                date_version
                .notna()
                .mean()
            )

            if date_ratio >= 0.9:
                return "datetime"

        except Exception:
            pass

    return "categorical"


def normalize_column_name(
    column_name,
):
    name = str(
        column_name
    ).strip()

    name = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1_\2",
        name,
    )

    name = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        name,
    )

    name = name.lower()

    parts = [
        part
        for part
        in name.split("_")
        if part
    ]

    return name, parts


def detect_identifier(
    series,
    column_name,
):
    non_null = (
        series.dropna()
    )

    if len(non_null) == 0:
        return False

    unique_ratio = (
        non_null.nunique()
        / len(non_null)
    )

    name, parts = (
        normalize_column_name(
            column_name
        )
    )

    exact_identifier_names = {
        "id",
        "index",
        "name",
        "uuid",
        "guid",
        "key",
        "identifier",
        "record_id",
        "row_id",
        "passenger_id",
        "customer_id",
        "user_id",
        "employee_id",
        "student_id",
        "transaction_id",
    }

    identifier_tokens = {
        "id",
        "uuid",
        "guid",
        "identifier",
    }

    name_hint = (
        name
        in exact_identifier_names
        or any(
            part
            in identifier_tokens
            for part
            in parts
        )
    )

    name_like = (
        "name"
        in parts
        or name == "name"
    )

    return (
        unique_ratio
        >= IDENTIFIER_UNIQUE_RATIO
        and (
            name_hint
            or name_like
        )
    )


def detect_high_missingness(
    series,
    threshold=HIGH_MISSING_THRESHOLD,
):
    if len(series) == 0:
        return False

    missing_ratio = (
        series.isna().mean()
    )

    return (
        missing_ratio
        >= threshold
    )


def detect_high_cardinality(
    series,
    column_type=None,
):
    if column_type is None:
        column_type = (
            detect_column_type(
                series
            )
        )

    if column_type not in [
        "categorical",
        "boolean",
    ]:
        return False

    non_null = (
        series.dropna()
    )

    if len(non_null) == 0:
        return False

    unique_count = (
        non_null.nunique()
    )

    unique_ratio = (
        unique_count
        / len(non_null)
    )

    return (
        unique_count
        >= HIGH_CARDINALITY_MIN_UNIQUE
        and unique_ratio
        >= HIGH_CARDINALITY_RATIO
    )


def numeric_missing_strategy(
    series,
):
    clean = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(clean) == 0:
        return "unknown"

    if len(clean) < 3:
        return "median"

    skewness = clean.skew()

    q1 = clean.quantile(
        0.25
    )

    q3 = clean.quantile(
        0.75
    )

    iqr = q3 - q1

    if iqr == 0:
        return "median"

    lower = (
        q1
        - 1.5 * iqr
    )

    upper = (
        q3
        + 1.5 * iqr
    )

    outlier_count = int(
        (
            (clean < lower)
            | (clean > upper)
        ).sum()
    )

    outlier_ratio = (
        outlier_count
        / len(clean)
    )

    if (
        pd.notna(skewness)
        and abs(skewness) < 0.5
        and outlier_ratio < 0.01
    ):
        return "mean"

    return "median"


def detect_outliers(
    series,
):
    clean = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(clean) < 4:
        return {
            "count": 0,
            "percentage": 0.0,
            "lower_bound": None,
            "upper_bound": None,
        }

    q1 = clean.quantile(
        0.25
    )

    q3 = clean.quantile(
        0.75
    )

    iqr = q3 - q1

    if iqr == 0:
        return {
            "count": 0,
            "percentage": 0.0,
            "lower_bound": q1,
            "upper_bound": q3,
        }

    lower = (
        q1
        - 1.5 * iqr
    )

    upper = (
        q3
        + 1.5 * iqr
    )

    mask = (
        (clean < lower)
        | (clean > upper)
    )

    count = int(
        mask.sum()
    )

    percentage = (
        count
        / len(clean)
        * 100
    )

    return {
        "count":
            count,
        "percentage":
            percentage,
        "lower_bound":
            lower,
        "upper_bound":
            upper,
    }


def get_column_issues(
    series,
    column_name,
    column_type=None,
):
    if column_type is None:
        column_type = (
            detect_column_type(
                series
            )
        )

    issues = []

    if detect_identifier(
        series,
        column_name,
    ):
        issues.append(
            "Identifier-like"
        )

    if detect_high_missingness(
        series
    ):
        issues.append(
            "High missingness"
        )

    if detect_high_cardinality(
        series,
        column_type,
    ):
        issues.append(
            "High cardinality"
        )

    return issues


def recommended_column_action(
    series,
    column_name,
    column_type=None,
):
    if column_type is None:
        column_type = (
            detect_column_type(
                series
            )
        )

    issues = get_column_issues(
        series,
        column_name,
        column_type,
    )

    if "Identifier-like" in issues:
        return (
            "Drop identifier-like column"
        )

    if "High missingness" in issues:
        return (
            "Drop high-missingness column"
        )

    if "High cardinality" in issues:
        return (
            "Drop high-cardinality column"
        )

    if column_type == "numeric":
        return "Keep numeric"

    if (
        column_type
        == "numeric_text"
    ):
        return "Convert to numeric"

    if (
        column_type
        == "boolean"
    ):
        return "Binary encode"

    if (
        column_type
        == "categorical"
    ):
        unique_values = (
            series.nunique(
                dropna=True
            )
        )

        if unique_values == 2:
            return "Binary encode"

        return "One-hot encode"

    if (
        column_type
        == "datetime"
    ):
        return (
            "Extract date components"
        )

    return "Review"


def profile_dataset(df):
    rows = []

    for column in df.columns:
        series = df[
            column
        ]

        column_type = (
            detect_column_type(
                series
            )
        )

        is_identifier = (
            detect_identifier(
                series,
                column,
            )
        )

        high_missingness = (
            detect_high_missingness(
                series
            )
        )

        high_cardinality = (
            detect_high_cardinality(
                series,
                column_type,
            )
        )

        issues = (
            get_column_issues(
                series,
                column,
                column_type,
            )
        )

        missing = int(
            series.isna().sum()
        )

        missing_percentage = (
            (
                missing
                / len(df)
                * 100
            )
            if len(df)
            else 0
        )

        unique = int(
            series.nunique(
                dropna=True
            )
        )

        non_null_count = int(
            series.notna().sum()
        )

        unique_percentage = (
            (
                unique
                / non_null_count
                * 100
            )
            if non_null_count
            else 0
        )

        recommended_missing = None

        outlier_count = None
        outlier_percentage = None

        if column_type in [
            "numeric",
            "numeric_text",
        ]:
            if missing > 0:
                recommended_missing = (
                    numeric_missing_strategy(
                        series
                    )
                )

            outlier_info = (
                detect_outliers(
                    series
                )
            )

            outlier_count = (
                outlier_info[
                    "count"
                ]
            )

            outlier_percentage = (
                outlier_info[
                    "percentage"
                ]
            )

        elif column_type in [
            "categorical",
            "boolean",
        ]:
            if missing > 0:
                recommended_missing = (
                    "mode"
                )

        elif (
            column_type
            == "datetime"
        ):
            if missing > 0:
                recommended_missing = (
                    "drop"
                )

        recommended_action = (
            recommended_column_action(
                series,
                column,
                column_type,
            )
        )

        rows.append({
            "Column":
                column,
            "Detected Type":
                column_type,
            "Issues":
                (
                    ", ".join(
                        issues
                    )
                    if issues
                    else "None"
                ),
            "Identifier-like":
                is_identifier,
            "High Missingness":
                high_missingness,
            "High Cardinality":
                high_cardinality,
            "Missing":
                missing,
            "Missing %":
                round(
                    missing_percentage,
                    2,
                ),
            "Unique":
                unique,
            "Unique %":
                round(
                    unique_percentage,
                    2,
                ),
            "Recommended Missing Strategy":
                recommended_missing,
            "Recommended Action":
                recommended_action,
            "IQR Outlier Flags":
                outlier_count,
            "Outlier %":
                (
                    round(
                        outlier_percentage,
                        2,
                    )
                    if outlier_percentage
                    is not None
                    else None
                ),
        })

    return pd.DataFrame(
        rows
    )


def dataset_summary(df):
    duplicate_rows = int(
        df.duplicated().sum()
    )

    total_missing = int(
        df.isna()
        .sum()
        .sum()
    )

    type_counts = {}

    identifier_count = 0
    high_missing_count = 0
    high_cardinality_count = 0
    total_outlier_flags = 0

    for column in df.columns:
        series = df[
            column
        ]

        column_type = (
            detect_column_type(
                series
            )
        )

        type_counts[
            column_type
        ] = (
            type_counts.get(
                column_type,
                0,
            )
            + 1
        )

        if detect_identifier(
            series,
            column,
        ):
            identifier_count += 1

        if detect_high_missingness(
            series
        ):
            high_missing_count += 1

        if detect_high_cardinality(
            series,
            column_type,
        ):
            high_cardinality_count += 1

        if column_type in [
            "numeric",
            "numeric_text",
        ]:
            outlier_info = (
                detect_outliers(
                    series
                )
            )

            total_outlier_flags += (
                outlier_info[
                    "count"
                ]
            )

    return {
        "rows":
            len(df),
        "columns":
            len(
                df.columns
            ),
        "missing_values":
            total_missing,
        "duplicate_rows":
            duplicate_rows,
        "identifier_columns":
            identifier_count,
        "high_missing_columns":
            high_missing_count,
        "high_cardinality_columns":
            high_cardinality_count,
        "outlier_flags":
            total_outlier_flags,
        "outliers":
            total_outlier_flags,
        "types":
            type_counts,
    }