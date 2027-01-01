import numpy as np
import pandas as pd

from dashboard.preprocessing import (
    detect_column_type,
    detect_high_cardinality,
    detect_high_missingness,
    detect_identifier,
    detect_outliers,
    numeric_missing_strategy,
)


def build_cleaning_plan(
    df,
    target=None,
):
    plan = {}

    for column in df.columns:
        series = df[column]

        column_type = detect_column_type(
            series
        )

        is_identifier = detect_identifier(
            series,
            column,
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

        column_plan = {
            "type": column_type,
            "identifier": is_identifier,
            "high_missingness": high_missingness,
            "high_cardinality": high_cardinality,
            "missing_strategy": None,
            "constant_value": None,
            "encoding": None,
            "outlier_strategy": None,
        }

        if column == target:
            plan[column] = column_plan
            continue

        if (
            is_identifier
            or high_missingness
            or high_cardinality
        ):
            column_plan[
                "encoding"
            ] = "drop"

            plan[column] = (
                column_plan
            )

            continue

        if column_type in [
            "numeric",
            "numeric_text",
        ]:
            if series.isna().sum() > 0:
                column_plan[
                    "missing_strategy"
                ] = numeric_missing_strategy(
                    series
                )

            outlier_info = (
                detect_outliers(
                    series
                )
            )

            if (
                outlier_info["count"]
                > 0
            ):
                column_plan[
                    "outlier_strategy"
                ] = "keep"

            if (
                column_type
                == "numeric_text"
            ):
                column_plan[
                    "encoding"
                ] = "numeric"

        elif (
            column_type
            == "boolean"
        ):
            if series.isna().sum() > 0:
                column_plan[
                    "missing_strategy"
                ] = "mode"

            column_plan[
                "encoding"
            ] = "binary"

        elif (
            column_type
            == "categorical"
        ):
            if series.isna().sum() > 0:
                column_plan[
                    "missing_strategy"
                ] = "mode"

            unique = series.nunique(
                dropna=True
            )

            if unique == 2:
                column_plan[
                    "encoding"
                ] = "binary"

            else:
                column_plan[
                    "encoding"
                ] = "onehot"

        elif (
            column_type
            == "datetime"
        ):
            if series.isna().sum() > 0:
                column_plan[
                    "missing_strategy"
                ] = "drop"

            column_plan[
                "encoding"
            ] = "date_parts"

        plan[column] = (
            column_plan
        )

    return plan


def clean_strings(df):
    cleaned = df.copy()

    for column in cleaned.columns:
        if (
            cleaned[column].dtype
            == "object"
            or isinstance(
                cleaned[column].dtype,
                pd.StringDtype,
            )
        ):
            cleaned[column] = (
                cleaned[column]
                .astype("string")
                .str.strip()
            )

    return cleaned


def replace_infinite_values(
    df,
):
    cleaned = df.copy()

    numeric_columns = (
        cleaned.select_dtypes(
            include=[
                np.number
            ]
        ).columns
    )

    cleaned[
        numeric_columns
    ] = (
        cleaned[
            numeric_columns
        ]
        .replace(
            [
                np.inf,
                -np.inf,
            ],
            np.nan,
        )
    )

    return cleaned


def convert_numeric_text(
    df,
    column,
):
    cleaned = df.copy()

    cleaned[column] = (
        pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )
    )

    return cleaned


def fill_missing_values(
    df,
    column,
    strategy,
    constant_value=None,
):
    cleaned = df.copy()

    if strategy == "mean":
        values = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

        cleaned[column] = (
            values.fillna(
                values.mean()
            )
        )

    elif strategy == "median":
        values = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

        cleaned[column] = (
            values.fillna(
                values.median()
            )
        )

    elif strategy == "mode":
        mode = (
            cleaned[column]
            .mode(
                dropna=True
            )
        )

        if len(mode) > 0:
            cleaned[column] = (
                cleaned[column]
                .fillna(
                    mode.iloc[0]
                )
            )

    elif strategy == "constant":
        cleaned[column] = (
            cleaned[column]
            .fillna(
                constant_value
            )
        )

    elif strategy == "drop":
        cleaned = (
            cleaned.dropna(
                subset=[
                    column
                ]
            )
        )

    return cleaned


def handle_outliers(
    df,
    column,
    strategy,
):
    cleaned = df.copy()

    values = pd.to_numeric(
        cleaned[column],
        errors="coerce",
    )

    clean_values = (
        values.dropna()
    )

    if len(clean_values) < 4:
        return cleaned

    q1 = clean_values.quantile(
        0.25
    )

    q3 = clean_values.quantile(
        0.75
    )

    iqr = q3 - q1

    if iqr == 0:
        return cleaned

    lower = (
        q1
        - 1.5 * iqr
    )

    upper = (
        q3
        + 1.5 * iqr
    )

    if strategy == "clip":
        cleaned[column] = (
            values.clip(
                lower,
                upper,
            )
        )

    elif strategy == "remove":
        mask = (
            (
                values >= lower
            )
            & (
                values <= upper
            )
        )

        cleaned = (
            cleaned.loc[
                mask
                | values.isna()
            ]
        )

    return cleaned


def encode_binary(
    df,
    column,
):
    cleaned = df.copy()

    values = (
        cleaned[column]
        .dropna()
        .unique()
        .tolist()
    )

    if len(values) != 2:
        return (
            cleaned,
            None,
        )

    try:
        values = sorted(
            values
        )

    except TypeError:
        pass

    mapping = {
        values[0]: 0,
        values[1]: 1,
    }

    cleaned[column] = (
        cleaned[column]
        .map(
            mapping
        )
    )

    return (
        cleaned,
        mapping,
    )


def encode_onehot(
    df,
    column,
):
    cleaned = (
        pd.get_dummies(
            df,
            columns=[
                column
            ],
            prefix=column,
            dtype=float,
        )
    )

    return cleaned


def convert_datetime(
    df,
    column,
):
    cleaned = df.copy()

    dates = pd.to_datetime(
        cleaned[column],
        errors="coerce",
    )

    cleaned[
        f"{column}_year"
    ] = dates.dt.year

    cleaned[
        f"{column}_month"
    ] = dates.dt.month

    cleaned[
        f"{column}_day"
    ] = dates.dt.day

    cleaned[
        f"{column}_dayofweek"
    ] = dates.dt.dayofweek

    cleaned = cleaned.drop(
        columns=[
            column
        ]
    )

    return cleaned


def apply_cleaning_plan(
    df,
    plan,
    remove_duplicates=True,
):
    cleaned = clean_strings(
        df
    )

    cleaned = (
        replace_infinite_values(
            cleaned
        )
    )

    report = []
    binary_mappings = {}

    before_rows = len(
        cleaned
    )

    if remove_duplicates:
        cleaned = (
            cleaned
            .drop_duplicates()
            .copy()
        )

    duplicates_removed = (
        before_rows
        - len(cleaned)
    )

    if duplicates_removed > 0:
        report.append({
            "Column":
                "All columns",
            "Action":
                "Removed duplicate rows",
            "Affected":
                duplicates_removed,
        })

    for (
        column,
        config,
    ) in plan.items():
        if (
            column
            not in cleaned.columns
        ):
            continue

        column_type = (
            config["type"]
        )

        encoding = (
            config.get(
                "encoding"
            )
        )

        if encoding == "drop":
            cleaned = (
                cleaned.drop(
                    columns=[
                        column
                    ]
                )
            )

            if config.get(
                "identifier"
            ):
                reason = (
                    "identifier-like"
                )

            elif config.get(
                "high_missingness"
            ):
                reason = (
                    "high missingness"
                )

            elif config.get(
                "high_cardinality"
            ):
                reason = (
                    "high cardinality"
                )

            else:
                reason = (
                    "user selection"
                )

            report.append({
                "Column":
                    column,
                "Action":
                    f"Dropped: {reason}",
                "Affected":
                    None,
            })

            continue

        if (
            column_type
            == "numeric_text"
        ):
            cleaned = (
                convert_numeric_text(
                    cleaned,
                    column,
                )
            )

            report.append({
                "Column":
                    column,
                "Action":
                    "Converted text to numeric",
                "Affected":
                    None,
            })

        strategy = (
            config.get(
                "missing_strategy"
            )
        )

        if strategy:
            before_missing = int(
                cleaned[column]
                .isna()
                .sum()
            )

            cleaned = (
                fill_missing_values(
                    cleaned,
                    column,
                    strategy,
                    config.get(
                        "constant_value"
                    ),
                )
            )

            after_missing = (
                int(
                    cleaned[column]
                    .isna()
                    .sum()
                )
                if (
                    column
                    in cleaned.columns
                )
                else 0
            )

            if before_missing > 0:
                report.append({
                    "Column":
                        column,
                    "Action":
                        (
                            "Missing values: "
                            + strategy
                        ),
                    "Affected":
                        (
                            before_missing
                            - after_missing
                        ),
                })

        outlier_strategy = (
            config.get(
                "outlier_strategy"
            )
        )

        if (
            outlier_strategy
            and outlier_strategy
            != "keep"
            and column
            in cleaned.columns
        ):
            before_rows = len(
                cleaned
            )

            before_values = (
                cleaned[
                    column
                ].copy()
            )

            cleaned = (
                handle_outliers(
                    cleaned,
                    column,
                    outlier_strategy,
                )
            )

            if (
                outlier_strategy
                == "remove"
            ):
                affected = (
                    before_rows
                    - len(cleaned)
                )

            else:
                aligned_before = (
                    before_values.loc[
                        cleaned.index
                    ]
                )

                affected = int(
                    (
                        aligned_before
                        != cleaned[
                            column
                        ]
                    )
                    .fillna(False)
                    .sum()
                )

            report.append({
                "Column":
                    column,
                "Action":
                    (
                        "Outliers: "
                        + outlier_strategy
                    ),
                "Affected":
                    affected,
            })

        if (
            encoding == "binary"
            and column
            in cleaned.columns
        ):
            (
                cleaned,
                mapping,
            ) = encode_binary(
                cleaned,
                column,
            )

            if (
                mapping
                is not None
            ):
                binary_mappings[
                    column
                ] = mapping

                report.append({
                    "Column":
                        column,
                    "Action":
                        "Binary encoding",
                    "Affected":
                        len(
                            mapping
                        ),
                })

        elif (
            encoding == "onehot"
            and column
            in cleaned.columns
        ):
            original_columns = set(
                cleaned.columns
            )

            cleaned = (
                encode_onehot(
                    cleaned,
                    column,
                )
            )

            new_columns = (
                set(
                    cleaned.columns
                )
                - original_columns
            )

            report.append({
                "Column":
                    column,
                "Action":
                    "One-hot encoding",
                "Affected":
                    len(
                        new_columns
                    ),
            })

        elif (
            encoding
            == "date_parts"
            and column
            in cleaned.columns
        ):
            cleaned = (
                convert_datetime(
                    cleaned,
                    column,
                )
            )

            report.append({
                "Column":
                    column,
                "Action":
                    "Extracted date components",
                "Affected":
                    4,
            })

    cleaned = (
        cleaned.reset_index(
            drop=True
        )
    )

    metadata = {
        "duplicates_removed":
            duplicates_removed,
        "binary_mappings":
            binary_mappings,
        "report":
            pd.DataFrame(
                report
            ),
    }

    return (
        cleaned,
        metadata,
    )


def fit_preprocessor(
    df,
    plan,
    remove_duplicates=True,
):
    cleaned = clean_strings(
        df
    )

    cleaned = (
        replace_infinite_values(
            cleaned
        )
    )

    metadata = {
        "dropped_columns": [],
        "drop_reasons": {},
        "numeric_fill_values": {},
        "categorical_fill_values": {},
        "binary_mappings": {},
        "onehot_categories": {},
        "date_columns": [],
        "outlier_bounds": {},
        "final_columns": [],
        "remove_duplicates":
            remove_duplicates,
    }

    if remove_duplicates:
        cleaned = (
            cleaned
            .drop_duplicates()
            .copy()
        )

    for (
        column,
        config,
    ) in plan.items():
        if (
            column
            not in cleaned.columns
        ):
            continue

        encoding = (
            config.get(
                "encoding"
            )
        )

        column_type = (
            config.get(
                "type"
            )
        )

        if encoding == "drop":
            metadata[
                "dropped_columns"
            ].append(
                column
            )

            if config.get(
                "identifier"
            ):
                reason = (
                    "Identifier-like"
                )

            elif config.get(
                "high_missingness"
            ):
                reason = (
                    "High missingness"
                )

            elif config.get(
                "high_cardinality"
            ):
                reason = (
                    "High cardinality"
                )

            else:
                reason = (
                    "User selection"
                )

            metadata[
                "drop_reasons"
            ][column] = reason

            cleaned = (
                cleaned.drop(
                    columns=[
                        column
                    ]
                )
            )

            continue

        if (
            column_type
            == "numeric_text"
        ):
            cleaned[
                column
            ] = pd.to_numeric(
                cleaned[
                    column
                ],
                errors="coerce",
            )

        strategy = (
            config.get(
                "missing_strategy"
            )
        )

        if strategy in [
            "mean",
            "median",
        ]:
            values = pd.to_numeric(
                cleaned[
                    column
                ],
                errors="coerce",
            )

            if (
                strategy
                == "mean"
            ):
                fill_value = (
                    values.mean()
                )

            else:
                fill_value = (
                    values.median()
                )

            metadata[
                "numeric_fill_values"
            ][column] = (
                fill_value
            )

            cleaned[
                column
            ] = values.fillna(
                fill_value
            )

        elif (
            strategy
            == "mode"
        ):
            mode = (
                cleaned[
                    column
                ]
                .mode(
                    dropna=True
                )
            )

            if len(mode) > 0:
                fill_value = (
                    mode.iloc[0]
                )

                metadata[
                    "categorical_fill_values"
                ][column] = (
                    fill_value
                )

                cleaned[
                    column
                ] = (
                    cleaned[
                        column
                    ]
                    .fillna(
                        fill_value
                    )
                )

        elif (
            strategy
            == "constant"
        ):
            fill_value = (
                config.get(
                    "constant_value"
                )
            )

            if column_type in [
                "numeric",
                "numeric_text",
            ]:
                metadata[
                    "numeric_fill_values"
                ][column] = (
                    fill_value
                )

            else:
                metadata[
                    "categorical_fill_values"
                ][column] = (
                    fill_value
                )

            cleaned[
                column
            ] = (
                cleaned[
                    column
                ]
                .fillna(
                    fill_value
                )
            )

        elif (
            strategy
            == "drop"
        ):
            cleaned = (
                cleaned.dropna(
                    subset=[
                        column
                    ]
                )
            )

        outlier_strategy = (
            config.get(
                "outlier_strategy"
            )
        )

        if (
            outlier_strategy
            and outlier_strategy
            != "keep"
            and column
            in cleaned.columns
        ):
            values = pd.to_numeric(
                cleaned[
                    column
                ],
                errors="coerce",
            )

            clean_values = (
                values.dropna()
            )

            if (
                len(
                    clean_values
                )
                >= 4
            ):
                q1 = (
                    clean_values
                    .quantile(
                        0.25
                    )
                )

                q3 = (
                    clean_values
                    .quantile(
                        0.75
                    )
                )

                iqr = (
                    q3 - q1
                )

                if iqr != 0:
                    lower = (
                        q1
                        - 1.5
                        * iqr
                    )

                    upper = (
                        q3
                        + 1.5
                        * iqr
                    )

                    metadata[
                        "outlier_bounds"
                    ][column] = {
                        "lower":
                            lower,
                        "upper":
                            upper,
                        "strategy":
                            outlier_strategy,
                    }

                    if (
                        outlier_strategy
                        == "clip"
                    ):
                        cleaned[
                            column
                        ] = (
                            values.clip(
                                lower,
                                upper,
                            )
                        )

                    elif (
                        outlier_strategy
                        == "remove"
                    ):
                        mask = (
                            (
                                values
                                >= lower
                            )
                            & (
                                values
                                <= upper
                            )
                        )

                        cleaned = (
                            cleaned.loc[
                                mask
                                | values.isna()
                            ]
                        )

        if (
            encoding
            == "binary"
            and column
            in cleaned.columns
        ):
            values = (
                cleaned[
                    column
                ]
                .dropna()
                .unique()
                .tolist()
            )

            if (
                len(values)
                == 2
            ):
                try:
                    values = (
                        sorted(
                            values
                        )
                    )

                except TypeError:
                    pass

                mapping = {
                    values[0]:
                        0,
                    values[1]:
                        1,
                }

                metadata[
                    "binary_mappings"
                ][column] = (
                    mapping
                )

                cleaned[
                    column
                ] = (
                    cleaned[
                        column
                    ]
                    .map(
                        mapping
                    )
                )

        elif (
            encoding
            == "onehot"
            and column
            in cleaned.columns
        ):
            categories = (
                cleaned[
                    column
                ]
                .dropna()
                .unique()
                .tolist()
            )

            try:
                categories = (
                    sorted(
                        categories
                    )
                )

            except TypeError:
                pass

            metadata[
                "onehot_categories"
            ][column] = (
                categories
            )

            for category in categories:
                new_column = (
                    f"{column}_"
                    f"{category}"
                )

                cleaned[
                    new_column
                ] = (
                    cleaned[
                        column
                    ]
                    == category
                ).astype(
                    float
                )

            cleaned = (
                cleaned.drop(
                    columns=[
                        column
                    ]
                )
            )

        elif (
            encoding
            == "date_parts"
            and column
            in cleaned.columns
        ):
            metadata[
                "date_columns"
            ].append(
                column
            )

            dates = (
                pd.to_datetime(
                    cleaned[
                        column
                    ],
                    errors="coerce",
                )
            )

            cleaned[
                f"{column}_year"
            ] = dates.dt.year

            cleaned[
                f"{column}_month"
            ] = dates.dt.month

            cleaned[
                f"{column}_day"
            ] = dates.dt.day

            cleaned[
                f"{column}_dayofweek"
            ] = (
                dates.dt.dayofweek
            )

            cleaned = (
                cleaned.drop(
                    columns=[
                        column
                    ]
                )
            )

    cleaned = (
        cleaned.reset_index(
            drop=True
        )
    )

    metadata[
        "final_columns"
    ] = (
        cleaned.columns
        .tolist()
    )

    return (
        cleaned,
        metadata,
    )


def transform_with_preprocessor(
    df,
    metadata,
):
    transformed = (
        clean_strings(
            df
        )
    )

    transformed = (
        replace_infinite_values(
            transformed
        )
    )

    for column in metadata[
        "dropped_columns"
    ]:
        if (
            column
            in transformed.columns
        ):
            transformed = (
                transformed.drop(
                    columns=[
                        column
                    ]
                )
            )

    for (
        column,
        fill_value,
    ) in metadata[
        "numeric_fill_values"
    ].items():
        if (
            column
            in transformed.columns
        ):
            transformed[
                column
            ] = (
                pd.to_numeric(
                    transformed[
                        column
                    ],
                    errors="coerce",
                )
                .fillna(
                    fill_value
                )
            )

    for (
        column,
        fill_value,
    ) in metadata[
        "categorical_fill_values"
    ].items():
        if (
            column
            in transformed.columns
        ):
            transformed[
                column
            ] = (
                transformed[
                    column
                ]
                .fillna(
                    fill_value
                )
            )

    for (
        column,
        bounds,
    ) in metadata[
        "outlier_bounds"
    ].items():
        if (
            column
            not in transformed.columns
        ):
            continue

        if (
            bounds[
                "strategy"
            ]
            == "clip"
        ):
            transformed[
                column
            ] = (
                pd.to_numeric(
                    transformed[
                        column
                    ],
                    errors="coerce",
                )
                .clip(
                    bounds[
                        "lower"
                    ],
                    bounds[
                        "upper"
                    ],
                )
            )

    for (
        column,
        mapping,
    ) in metadata[
        "binary_mappings"
    ].items():
        if (
            column
            in transformed.columns
        ):
            transformed[
                column
            ] = (
                transformed[
                    column
                ]
                .map(
                    mapping
                )
            )

    for (
        column,
        categories,
    ) in metadata[
        "onehot_categories"
    ].items():
        if (
            column
            not in transformed.columns
        ):
            continue

        for category in categories:
            new_column = (
                f"{column}_"
                f"{category}"
            )

            transformed[
                new_column
            ] = (
                transformed[
                    column
                ]
                == category
            ).astype(
                float
            )

        transformed = (
            transformed.drop(
                columns=[
                    column
                ]
            )
        )

    for column in metadata[
        "date_columns"
    ]:
        if (
            column
            not in transformed.columns
        ):
            continue

        dates = (
            pd.to_datetime(
                transformed[
                    column
                ],
                errors="coerce",
            )
        )

        transformed[
            f"{column}_year"
        ] = dates.dt.year

        transformed[
            f"{column}_month"
        ] = dates.dt.month

        transformed[
            f"{column}_day"
        ] = dates.dt.day

        transformed[
            f"{column}_dayofweek"
        ] = (
            dates.dt.dayofweek
        )

        transformed = (
            transformed.drop(
                columns=[
                    column
                ]
            )
        )

    for column in metadata[
        "final_columns"
    ]:
        if (
            column
            not in transformed.columns
        ):
            transformed[
                column
            ] = 0.0

    transformed = transformed[
        metadata[
            "final_columns"
        ]
    ]

    return transformed