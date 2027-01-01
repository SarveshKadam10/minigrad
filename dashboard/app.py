import sys
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
)

from dashboard.cleaning import (
    build_cleaning_plan,
    fit_preprocessor,
    transform_with_preprocessor,
)
from dashboard.datasets import DATASETS
from dashboard.preprocessing import (
    dataset_summary,
    detect_outliers,
    profile_dataset,
)
from dashboard.ui import render_training_results

from minigrad.nn import MLP
from minigrad.optim import SGD


st.set_page_config(
    page_title="MiniGrad Playground",
    layout="wide",
)

st.title("MiniGrad Playground")

st.write(
    "Upload your own dataset or try one of the built-in examples. "
    "Clean the data, configure a neural network, train it with MiniGrad, "
    "evaluate the model, and make predictions."
)


with st.expander(
    "1. Dataset",
    expanded=True,
):
    data_source = st.radio(
        "Data source",
        [
            "Example dataset",
            "Upload CSV",
        ],
        horizontal=True,
    )

    df = None
    dataset_name = None
    default_target = None
    default_task = None

    if data_source == "Example dataset":
        dataset_name = st.selectbox(
            "Example dataset",
            list(DATASETS.keys()),
        )

        dataset_info = DATASETS[
            dataset_name
        ]

        st.caption(
            dataset_info["description"]
        )

        df = dataset_info[
            "loader"
        ]()

        default_target = dataset_info[
            "target"
        ]

        default_task = dataset_info[
            "task"
        ]

    else:
        uploaded_file = st.file_uploader(
            "Upload a CSV dataset",
            type=["csv"],
        )

        if uploaded_file is not None:
            try:
                df = pd.read_csv(
                    uploaded_file
                )

                dataset_name = (
                    uploaded_file.name
                )

            except Exception as error:
                st.error(
                    f"Could not read the CSV file: {error}"
                )
                st.stop()

    if df is not None:
        st.dataframe(
            df.head(),
            width="stretch",
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Rows",
            df.shape[0],
        )

        col2.metric(
            "Columns",
            df.shape[1],
        )


if df is None:
    st.info(
        "Choose an example dataset or upload a CSV file to continue."
    )
    st.stop()


with st.expander(
    "2. Dataset Analysis",
):
    summary = dataset_summary(
        df
    )

    health1, health2, health3, health4 = (
        st.columns(4)
    )

    health1.metric(
        "Missing Values",
        summary[
            "missing_values"
        ],
    )

    health2.metric(
        "Duplicate Rows",
        summary[
            "duplicate_rows"
        ],
    )

    health3.metric(
        "Identifier Columns",
        summary.get(
            "identifier_columns",
            0,
        ),
    )

    health4.metric(
        "Outlier Flags",
        summary.get(
            "outlier_flags",
            0,
        ),
    )

    issue1, issue2 = st.columns(2)

    issue1.metric(
        "High-Missingness Columns",
        summary.get(
            "high_missing_columns",
            0,
        ),
    )

    issue2.metric(
        "High-Cardinality Columns",
        summary.get(
            "high_cardinality_columns",
            0,
        ),
    )

    st.write(
        "Detected column types:",
        summary["types"],
    )

    profile = profile_dataset(
        df
    )

    st.dataframe(
        profile,
        width="stretch",
    )


with st.expander(
    "3. Target & Data Preparation",
    expanded=True,
):
    target_index = 0

    if (
        default_target is not None
        and default_target in df.columns
    ):
        target_index = list(
            df.columns
        ).index(
            default_target
        )

    elif len(df.columns) > 0:
        target_index = (
            len(df.columns)
            - 1
        )

    target = st.selectbox(
        "Target column",
        df.columns,
        index=target_index,
    )

    task_options = [
        "Classification",
        "Regression",
    ]

    task_index = 0

    if default_task in task_options:
        task_index = (
            task_options.index(
                default_task
            )
        )

    task = st.selectbox(
        "Task",
        task_options,
        index=task_index,
    )

    if task == "Classification":
        target_classes = (
            df[target]
            .dropna()
            .unique()
        )

        st.write(
            "Target classes:",
            len(
                target_classes
            ),
        )

        if (
            len(
                target_classes
            )
            != 2
        ):
            st.warning(
                "MiniGrad currently supports binary classification only. "
                "Choose a target containing exactly two classes."
            )

    else:
        numeric_target = (
            pd.to_numeric(
                df[target],
                errors="coerce",
            )
        )

        invalid_target = (
            numeric_target.isna()
            & df[target].notna()
        ).sum()

        if (
            invalid_target
            > 0
        ):
            st.warning(
                "The selected regression target contains values "
                "that cannot be converted to numbers."
            )

    st.divider()

    cleaning_plan = (
        build_cleaning_plan(
            df,
            target=target,
        )
    )

    remove_duplicates = (
        st.checkbox(
            "Remove duplicate rows",
            value=True,
        )
    )

    raw_feature_columns = [
        column
        for column
        in df.columns
        if column != target
    ]

    st.caption(
        "MiniGrad analyzed each feature and created recommended "
        "preprocessing actions. Open a feature to review or override them."
    )

    for column in raw_feature_columns:
        config = cleaning_plan[
            column
        ]

        column_type = config[
            "type"
        ]

        is_identifier = (
            config.get(
                "identifier",
                False,
            )
        )

        high_missingness = (
            config.get(
                "high_missingness",
                False,
            )
        )

        high_cardinality = (
            config.get(
                "high_cardinality",
                False,
            )
        )

        missing_count = int(
            df[column]
            .isna()
            .sum()
        )

        missing_percentage = (
            (
                missing_count
                / len(df)
            )
            * 100
            if len(df)
            else 0
        )

        unique_count = int(
            df[column]
            .nunique(
                dropna=True
            )
        )

        non_null_count = int(
            df[column]
            .notna()
            .sum()
        )

        unique_percentage = (
            (
                unique_count
                / non_null_count
            )
            * 100
            if non_null_count
            else 0
        )

        label = (
            f"{column} — "
            f"{column_type}"
        )

        issue_labels = []

        if is_identifier:
            issue_labels.append(
                "identifier-like"
            )

        if high_missingness:
            issue_labels.append(
                "high missingness"
            )

        if high_cardinality:
            issue_labels.append(
                "high cardinality"
            )

        if issue_labels:
            label += (
                " — "
                + ", ".join(
                    issue_labels
                )
            )

        with st.expander(
            label
        ):
            info1, info2, info3 = (
                st.columns(3)
            )

            info1.metric(
                "Missing",
                missing_count,
            )

            info2.metric(
                "Missing %",
                f"{missing_percentage:.2f}%",
            )

            info3.metric(
                "Unique",
                unique_count,
            )

            st.caption(
                f"Unique ratio among non-missing values: "
                f"{unique_percentage:.2f}%"
            )

            recommended_drop = (
                is_identifier
                or high_missingness
                or high_cardinality
            )

            if recommended_drop:
                reasons = []

                if is_identifier:
                    reasons.append(
                        "identifier-like"
                    )

                if high_missingness:
                    reasons.append(
                        (
                            "high missingness "
                            f"({missing_percentage:.2f}%)"
                        )
                    )

                if high_cardinality:
                    reasons.append(
                        (
                            "high cardinality "
                            f"({unique_count} unique, "
                            f"{unique_percentage:.2f}%)"
                        )
                    )

                st.warning(
                    "Recommended: Drop this column. "
                    "Reason: "
                    + ", ".join(
                        reasons
                    )
                    + "."
                )

                column_action = (
                    st.selectbox(
                        "Column action",
                        [
                            "Drop",
                            "Keep",
                        ],
                        index=0,
                        key=(
                            f"column_action_"
                            f"{column}"
                        ),
                    )
                )

                if (
                    column_action
                    == "Drop"
                ):
                    config[
                        "encoding"
                    ] = "drop"

                    continue

                config[
                    "encoding"
                ] = None

            if missing_count > 0:
                if column_type in [
                    "numeric",
                    "numeric_text",
                ]:
                    missing_options = [
                        "mean",
                        "median",
                        "constant",
                        "drop",
                    ]

                else:
                    missing_options = [
                        "mode",
                        "constant",
                        "drop",
                    ]

                recommended = (
                    config.get(
                        "missing_strategy"
                    )
                )

                if (
                    recommended
                    not in missing_options
                ):
                    recommended = (
                        missing_options[
                            0
                        ]
                    )

                st.write(
                    f"Recommended missing-value strategy: "
                    f"**{recommended}**"
                )

                missing_strategy = (
                    st.selectbox(
                        "Missing value strategy",
                        missing_options,
                        index=(
                            missing_options.index(
                                recommended
                            )
                        ),
                        key=(
                            f"missing_"
                            f"{column}"
                        ),
                    )
                )

                config[
                    "missing_strategy"
                ] = (
                    missing_strategy
                )

                if (
                    missing_strategy
                    == "constant"
                ):
                    if column_type in [
                        "numeric",
                        "numeric_text",
                    ]:
                        constant_value = (
                            st.number_input(
                                "Constant value",
                                value=0.0,
                                key=(
                                    f"constant_"
                                    f"{column}"
                                ),
                            )
                        )

                    else:
                        constant_value = (
                            st.text_input(
                                "Constant value",
                                value="Missing",
                                key=(
                                    f"constant_"
                                    f"{column}"
                                ),
                            )
                        )

                    config[
                        "constant_value"
                    ] = (
                        constant_value
                    )

            if (
                column_type
                == "numeric_text"
            ):
                st.success(
                    "Recommended: Convert numeric text to numeric values."
                )

                config[
                    "encoding"
                ] = "numeric"

            elif column_type in [
                "categorical",
                "boolean",
            ]:
                if unique_count == 2:
                    encoding_options = [
                        "Binary",
                        "One-hot",
                        "Drop",
                    ]

                    default_encoding = (
                        "Binary"
                    )

                    st.success(
                        "Recommended: Binary encoding."
                    )

                else:
                    encoding_options = [
                        "One-hot",
                        "Drop",
                    ]

                    default_encoding = (
                        "One-hot"
                    )

                    st.success(
                        "Recommended: One-hot encoding."
                    )

                encoding_choice = (
                    st.selectbox(
                        "Encoding",
                        encoding_options,
                        index=(
                            encoding_options.index(
                                default_encoding
                            )
                        ),
                        key=(
                            f"encoding_"
                            f"{column}"
                        ),
                    )
                )

                if (
                    encoding_choice
                    == "Binary"
                ):
                    config[
                        "encoding"
                    ] = "binary"

                elif (
                    encoding_choice
                    == "One-hot"
                ):
                    config[
                        "encoding"
                    ] = "onehot"

                else:
                    config[
                        "encoding"
                    ] = "drop"

            elif (
                column_type
                == "datetime"
            ):
                st.success(
                    "Recommended: Extract year, month, day "
                    "and day-of-week features."
                )

                date_action = (
                    st.selectbox(
                        "Date handling",
                        [
                            "Extract date features",
                            "Drop",
                        ],
                        key=(
                            f"date_"
                            f"{column}"
                        ),
                    )
                )

                config[
                    "encoding"
                ] = (
                    "date_parts"
                    if date_action
                    == "Extract date features"
                    else "drop"
                )

            if column_type in [
                "numeric",
                "numeric_text",
            ]:
                outlier_info = (
                    detect_outliers(
                        df[column]
                    )
                )

                outlier_count = (
                    outlier_info[
                        "count"
                    ]
                )

                st.write(
                    f"IQR outlier flags: "
                    f"**{outlier_count}**"
                )

                if (
                    outlier_count
                    > 0
                ):
                    numeric_values = (
                        pd.to_numeric(
                            df[column],
                            errors="coerce",
                        )
                        .dropna()
                    )

                    fig_box, ax_box = (
                        plt.subplots(
                            figsize=(
                                7,
                                2.5,
                            )
                        )
                    )

                    ax_box.boxplot(
                        numeric_values,
                        vert=False,
                    )

                    ax_box.set_xlabel(
                        column
                    )

                    ax_box.set_title(
                        f"Boxplot — "
                        f"{column}"
                    )

                    st.pyplot(
                        fig_box
                    )

                    plt.close(
                        fig_box
                    )

                    st.caption(
                        "Outliers are not automatically removed. "
                        "Keeping them is the safest default unless "
                        "you know they are invalid observations."
                    )

                    outlier_choice = (
                        st.selectbox(
                            "Outlier handling",
                            [
                                "Keep",
                                "Clip",
                                "Remove rows",
                            ],
                            index=0,
                            key=(
                                f"outlier_"
                                f"{column}"
                            ),
                        )
                    )

                    config[
                        "outlier_strategy"
                    ] = {
                        "Keep":
                            "keep",
                        "Clip":
                            "clip",
                        "Remove rows":
                            "remove",
                    }[
                        outlier_choice
                    ]

    cleaning_signature = {
        "dataset":
            dataset_name,
        "target":
            target,
        "task":
            task,
    }

    apply_cleaning = (
        st.button(
            "Apply Data Cleaning",
            type="primary",
        )
    )

    if apply_cleaning:
        try:
            (
                cleaned_df,
                cleaning_metadata,
            ) = fit_preprocessor(
                df,
                cleaning_plan,
                remove_duplicates=(
                    remove_duplicates
                ),
            )

            if (
                target
                not in cleaned_df.columns
            ):
                st.error(
                    "The target column was removed during preprocessing."
                )
                st.stop()

            if (
                task
                == "Regression"
            ):
                cleaned_df[
                    target
                ] = pd.to_numeric(
                    cleaned_df[
                        target
                    ],
                    errors="coerce",
                )

                cleaned_df = (
                    cleaned_df
                    .dropna(
                        subset=[
                            target
                        ]
                    )
                    .reset_index(
                        drop=True
                    )
                )

            else:
                cleaned_df = (
                    cleaned_df
                    .dropna(
                        subset=[
                            target
                        ]
                    )
                    .reset_index(
                        drop=True
                    )
                )

                classes = (
                    cleaned_df[
                        target
                    ]
                    .unique()
                )

                if (
                    len(classes)
                    != 2
                ):
                    st.error(
                        "Binary classification requires exactly "
                        "two target classes after cleaning."
                    )
                    st.stop()

            processed_feature_columns = [
                column
                for column
                in cleaned_df.columns
                if column != target
            ]

            non_numeric = [
                column
                for column
                in processed_feature_columns
                if not pd.api.types.is_numeric_dtype(
                    cleaned_df[
                        column
                    ]
                )
            ]

            if non_numeric:
                st.error(
                    "Some feature columns are still non-numeric: "
                    + ", ".join(
                        non_numeric
                    )
                )
                st.stop()

            remaining_missing = int(
                cleaned_df[
                    processed_feature_columns
                    + [target]
                ]
                .isna()
                .sum()
                .sum()
            )

            if (
                remaining_missing
                > 0
            ):
                st.error(
                    f"The cleaned dataset still contains "
                    f"{remaining_missing} missing values."
                )
                st.stop()

            st.session_state[
                "cleaned_df"
            ] = cleaned_df

            st.session_state[
                "cleaning_metadata"
            ] = (
                cleaning_metadata
            )

            st.session_state[
                "cleaning_plan"
            ] = {
                key:
                    value.copy()
                for (
                    key,
                    value,
                )
                in cleaning_plan.items()
            }

            st.session_state[
                "cleaning_signature"
            ] = (
                cleaning_signature
            )

            st.success(
                "Data cleaning complete."
            )

        except Exception as error:
            st.error(
                f"Data cleaning failed: "
                f"{error}"
            )


cleaning_is_current = (
    "cleaned_df"
    in st.session_state
    and st.session_state.get(
        "cleaning_signature"
    )
    == cleaning_signature
)

if not cleaning_is_current:
    st.info(
        "Apply data cleaning to continue."
    )

    st.stop()


model_df = st.session_state[
    "cleaned_df"
]

cleaning_metadata = (
    st.session_state[
        "cleaning_metadata"
    ]
)


with st.expander(
    "4. Cleaned Dataset",
):
    result1, result2, result3 = (
        st.columns(3)
    )

    result1.metric(
        "Before",
        (
            f"{df.shape[0]} × "
            f"{df.shape[1]}"
        ),
    )

    result2.metric(
        "After",
        (
            f"{model_df.shape[0]} × "
            f"{model_df.shape[1]}"
        ),
    )

    result3.metric(
        "Feature Columns",
        model_df.shape[1] - 1,
    )

    st.dataframe(
        model_df.head(),
        width="stretch",
    )

    dropped_columns = (
        cleaning_metadata.get(
            "dropped_columns",
            [],
        )
    )

    drop_reasons = (
        cleaning_metadata.get(
            "drop_reasons",
            {},
        )
    )

    if dropped_columns:
        st.write(
            "**Dropped Columns**"
        )

        drop_table = (
            pd.DataFrame({
                "Column":
                    dropped_columns,
                "Reason": [
                    drop_reasons.get(
                        column,
                        "Dropped",
                    )
                    for column
                    in dropped_columns
                ],
            })
        )

        st.dataframe(
            drop_table,
            width="stretch",
        )

    binary_mappings = (
        cleaning_metadata.get(
            "binary_mappings",
            {},
        )
    )

    if binary_mappings:
        with st.expander(
            "Binary Encoding Mappings"
        ):
            for (
                column,
                mapping,
            ) in binary_mappings.items():
                st.write(
                    column,
                    mapping,
                )

    onehot_categories = (
        cleaning_metadata.get(
            "onehot_categories",
            {},
        )
    )

    if onehot_categories:
        with st.expander(
            "One-Hot Encodings"
        ):
            for (
                column,
                categories,
            ) in onehot_categories.items():
                st.write(
                    column,
                    categories,
                )

    st.download_button(
        "Download Cleaned Dataset",
        data=(
            model_df
            .to_csv(
                index=False
            )
        ),
        file_name=(
            "minigrad_cleaned_data.csv"
        ),
        mime="text/csv",
    )


available_features = [
    column
    for column
    in model_df.columns
    if column != target
]


with st.expander(
    "5. Model Configuration",
    expanded=True,
):
    features = st.multiselect(
        "Processed input features",
        available_features,
        default=available_features,
    )

    if not features:
        st.error(
            "Select at least one input feature."
        )
        st.stop()

    col1, col2, col3 = (
        st.columns(3)
    )

    with col1:
        hidden_layers = (
            st.text_input(
                "Hidden layers",
                value="4,4",
                help=(
                    "Example: 4,4 creates "
                    "two hidden layers with "
                    "4 neurons each."
                ),
            )
        )

        activation = (
            st.selectbox(
                "Hidden activation",
                [
                    "tanh",
                    "relu",
                ],
            )
        )

        learning_rate = (
            st.number_input(
                "Learning rate",
                min_value=0.0001,
                max_value=1.0,
                value=0.05,
                step=0.01,
                format="%.4f",
            )
        )

    with col2:
        epochs = (
            st.number_input(
                "Epochs",
                min_value=1,
                max_value=5000,
                value=50,
                step=10,
            )
        )

        test_size = (
            st.slider(
                "Test set size",
                min_value=0.1,
                max_value=0.4,
                value=0.2,
                step=0.05,
            )
        )

        scaling_method = (
            st.selectbox(
                "Feature scaling",
                [
                    "StandardScaler",
                    "MinMaxScaler",
                    "None",
                ],
            )
        )

    with col3:
        batch_size = (
            st.selectbox(
                "Batch size",
                [
                    16,
                    32,
                    64,
                    128,
                    256,
                ],
                index=2,
            )
        )

        max_rows = (
            st.number_input(
                "Maximum rows to use",
                min_value=1,
                max_value=len(
                    model_df
                ),
                value=min(
                    5000,
                    len(
                        model_df
                    ),
                ),
                step=1,
            )
        )

    try:
        architecture = [
            int(
                size.strip()
            )
            for size
            in hidden_layers.split(
                ","
            )
            if size.strip()
        ]

        if (
            not architecture
            or any(
                size <= 0
                for size
                in architecture
            )
        ):
            raise ValueError

    except ValueError:
        st.error(
            "Hidden layers must look like: 16,16"
        )
        st.stop()

    output_activation = (
        "tanh"
        if task
        == "Classification"
        else "linear"
    )

    network_string = (
        f"{len(features)} → "
        + " → ".join(
            str(size)
            for size
            in architecture
        )
        + " → 1"
    )

    st.write(
        "Network:",
        network_string,
    )

    st.write(
        "Output activation:",
        output_activation,
    )

    train_button = (
        st.button(
            "Train MiniGrad",
            type="primary",
        )
    )


if train_button:
    random.seed(42)
    np.random.seed(42)

    working_df = (
        model_df[
            features
            + [target]
        ]
        .copy()
    )

    if (
        len(working_df)
        > int(
            max_rows
        )
    ):
        if (
            task
            == "Classification"
        ):
            sampled_parts = []

            for (
                _,
                group,
            ) in working_df.groupby(
                target
            ):
                fraction = (
                    int(
                        max_rows
                    )
                    / len(
                        working_df
                    )
                )

                sample_count = max(
                    1,
                    int(
                        len(
                            group
                        )
                        * fraction
                    ),
                )

                sample_count = min(
                    sample_count,
                    len(
                        group
                    ),
                )

                sampled_parts.append(
                    group.sample(
                        n=sample_count,
                        random_state=42,
                    )
                )

            working_df = (
                pd.concat(
                    sampled_parts
                )
            )

            if (
                len(
                    working_df
                )
                > int(
                    max_rows
                )
            ):
                working_df = (
                    working_df.sample(
                        n=int(
                            max_rows
                        ),
                        random_state=42,
                    )
                )

            working_df = (
                working_df.sample(
                    frac=1,
                    random_state=42,
                )
                .reset_index(
                    drop=True
                )
            )

        else:
            working_df = (
                working_df.sample(
                    n=int(
                        max_rows
                    ),
                    random_state=42,
                )
                .reset_index(
                    drop=True
                )
            )

    X = (
        working_df[
            features
        ]
        .to_numpy(
            dtype=float
        )
    )

    classes = None

    if (
        task
        == "Classification"
    ):
        original_y = (
            working_df[
                target
            ]
            .to_numpy()
        )

        classes = (
            np.unique(
                original_y
            )
        )

        if (
            len(
                classes
            )
            != 2
        ):
            st.error(
                "MiniGrad currently supports "
                "binary classification only."
            )
            st.stop()

        class_to_target = {
            classes[0]:
                -1.0,
            classes[1]:
                1.0,
        }

        y = np.array(
            [
                class_to_target[
                    value
                ]
                for value
                in original_y
            ],
            dtype=float,
        )

    else:
        y = (
            pd.to_numeric(
                working_df[
                    target
                ],
                errors="coerce",
            )
            .to_numpy(
                dtype=float
            )
        )

    try:
        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=(
                y
                if task
                == "Classification"
                else None
            ),
        )

    except ValueError as error:
        st.error(
            f"Could not split "
            f"the dataset: {error}"
        )
        st.stop()

    scaler = None

    if (
        scaling_method
        == "StandardScaler"
    ):
        scaler = (
            StandardScaler()
        )

    elif (
        scaling_method
        == "MinMaxScaler"
    ):
        scaler = (
            MinMaxScaler()
        )

    if scaler is not None:
        X_train = (
            scaler.fit_transform(
                X_train
            )
        )

        X_test = (
            scaler.transform(
                X_test
            )
        )

    model = MLP(
        len(
            features
        ),
        architecture
        + [1],
        activation=activation,
        output_activation=(
            output_activation
        ),
    )

    optimizer = SGD(
        model.parameters(),
        lr=learning_rate,
    )

    training_status = (
        st.status(
            "Training MiniGrad...",
            expanded=True,
        )
    )

    progress_bar = (
        training_status.progress(
            0
        )
    )

    status_text = (
        training_status.empty()
    )

    losses = []

    n_train = len(
        X_train
    )

    for epoch in range(
        int(
            epochs
        )
    ):
        indices = (
            np.random.permutation(
                n_train
            )
        )

        epoch_loss = 0.0
        batch_count = 0

        for start in range(
            0,
            n_train,
            int(
                batch_size
            ),
        ):
            batch_indices = (
                indices[
                    start:
                    start
                    + int(
                        batch_size
                    )
                ]
            )

            X_batch = (
                X_train[
                    batch_indices
                ]
            )

            y_batch = (
                y_train[
                    batch_indices
                ]
            )

            predictions = [
                model(
                    row
                )
                for row
                in X_batch
            ]

            loss = sum(
                (
                    prediction
                    - target_value
                ) ** 2
                for (
                    prediction,
                    target_value,
                )
                in zip(
                    predictions,
                    y_batch,
                )
            ) / len(
                y_batch
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += (
                loss.data
            )

            batch_count += 1

        average_loss = (
            epoch_loss
            / batch_count
        )

        losses.append(
            average_loss
        )

        progress_bar.progress(
            (
                epoch
                + 1
            )
            / int(
                epochs
            )
        )

        status_text.write(
            f"Epoch "
            f"{epoch + 1}/"
            f"{int(epochs)} "
            f"— Loss: "
            f"{average_loss:.6f}"
        )

    training_status.update(
        label=(
            "Training complete"
        ),
        state="complete",
        expanded=False,
    )

    test_predictions = (
        np.array(
            [
                model(
                    row
                ).data
                for row
                in X_test
            ]
        )
    )

    if (
        task
        == "Classification"
    ):
        predicted_classes = (
            np.where(
                test_predictions
                >= 0,
                1.0,
                -1.0,
            )
        )

        accuracy = (
            accuracy_score(
                y_test,
                predicted_classes,
            )
        )

        precision = (
            precision_score(
                y_test,
                predicted_classes,
                pos_label=1.0,
                zero_division=0,
            )
        )

        recall = (
            recall_score(
                y_test,
                predicted_classes,
                pos_label=1.0,
                zero_division=0,
            )
        )

        f1 = (
            f1_score(
                y_test,
                predicted_classes,
                pos_label=1.0,
                zero_division=0,
            )
        )

        cm = (
            confusion_matrix(
                y_test,
                predicted_classes,
                labels=[
                    -1.0,
                    1.0,
                ],
            )
        )

        cm_df = (
            pd.DataFrame(
                cm,
                index=[
                    f"Actual "
                    f"{classes[0]}",
                    f"Actual "
                    f"{classes[1]}",
                ],
                columns=[
                    f"Predicted "
                    f"{classes[0]}",
                    f"Predicted "
                    f"{classes[1]}",
                ],
            )
        )

        predicted_original = (
            np.where(
                test_predictions
                >= 0,
                classes[1],
                classes[0],
            )
        )

        actual_original = (
            np.where(
                y_test
                >= 0,
                classes[1],
                classes[0],
            )
        )

        results_df = (
            pd.DataFrame({
                "Actual":
                    actual_original,
                "Predicted":
                    predicted_original,
                "Raw MiniGrad Output":
                    test_predictions,
            })
        )

        training_results = {
            "task":
                "Classification",
            "metrics": {
                "accuracy":
                    accuracy,
                "precision":
                    precision,
                "recall":
                    recall,
                "f1":
                    f1,
            },
            "confusion_matrix":
                cm_df,
            "losses":
                losses,
            "results_df":
                results_df,
        }

    else:
        mse = (
            mean_squared_error(
                y_test,
                test_predictions,
            )
        )

        rmse = (
            np.sqrt(
                mse
            )
        )

        mae = (
            mean_absolute_error(
                y_test,
                test_predictions,
            )
        )

        r2 = (
            r2_score(
                y_test,
                test_predictions,
            )
        )

        results_df = (
            pd.DataFrame({
                "Actual":
                    y_test,
                "Predicted":
                    test_predictions,
            })
        )

        training_results = {
            "task":
                "Regression",
            "metrics": {
                "mse":
                    mse,
                "rmse":
                    rmse,
                "mae":
                    mae,
                "r2":
                    r2,
            },
            "losses":
                losses,
            "results_df":
                results_df,
            "y_test":
                y_test,
            "test_predictions":
                test_predictions,
        }

    model_signature = {
        "dataset":
            dataset_name,
        "target":
            target,
        "task":
            task,
        "features":
            tuple(
                features
            ),
        "cleaning":
            cleaning_signature,
    }

    st.session_state[
        "trained_model"
    ] = model

    st.session_state[
        "scaler"
    ] = scaler

    st.session_state[
        "features"
    ] = features.copy()

    st.session_state[
        "task"
    ] = task

    st.session_state[
        "target"
    ] = target

    st.session_state[
        "classes"
    ] = classes

    st.session_state[
        "model_signature"
    ] = model_signature

    st.session_state[
        "training_results"
    ] = training_results

    st.session_state[
        "trained_cleaning_metadata"
    ] = cleaning_metadata

    st.session_state[
        "trained_cleaning_plan"
    ] = {
        key:
            value.copy()
        for (
            key,
            value,
        )
        in cleaning_plan.items()
    }

    st.session_state[
        "trained_raw_feature_columns"
    ] = (
        raw_feature_columns.copy()
    )


current_model_signature = {
    "dataset":
        dataset_name,
    "target":
        target,
    "task":
        task,
    "features":
        tuple(
            features
        ),
    "cleaning":
        cleaning_signature,
}

model_is_current = (
    "trained_model"
    in st.session_state
    and st.session_state.get(
        "model_signature"
    )
    == current_model_signature
)


if (
    model_is_current
    and "training_results"
    in st.session_state
):
    with st.expander(
        "6. Model Results",
        expanded=True,
    ):
        render_training_results(
            st.session_state[
                "training_results"
            ]
        )


if model_is_current:
    with st.expander(
        "7. Predict New Data",
        expanded=True,
    ):
        st.write(
            "Enter values in their original form. "
            "The same cleaning and scaling used during training "
            "will be applied automatically."
        )

        raw_input = {}

        prediction_columns = (
            st.columns(2)
        )

        trained_plan = (
            st.session_state[
                "trained_cleaning_plan"
            ]
        )

        trained_raw_columns = (
            st.session_state[
                "trained_raw_feature_columns"
            ]
        )

        visible_index = 0

        for column in trained_raw_columns:
            config = trained_plan[
                column
            ]

            if (
                config.get(
                    "encoding"
                )
                == "drop"
            ):
                continue

            column_type = config[
                "type"
            ]

            with prediction_columns[
                visible_index % 2
            ]:
                if column_type in [
                    "numeric",
                    "numeric_text",
                ]:
                    numeric_series = (
                        pd.to_numeric(
                            df[
                                column
                            ],
                            errors="coerce",
                        )
                    )

                    default_value = (
                        numeric_series
                        .median()
                    )

                    if (
                        pd.isna(
                            default_value
                        )
                    ):
                        default_value = (
                            0.0
                        )

                    raw_input[
                        column
                    ] = (
                        st.number_input(
                            column,
                            value=float(
                                default_value
                            ),
                            key=(
                                f"predict_"
                                f"{column}"
                            ),
                        )
                    )

                elif column_type in [
                    "categorical",
                    "boolean",
                ]:
                    options = (
                        df[
                            column
                        ]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    if options:
                        raw_input[
                            column
                        ] = (
                            st.selectbox(
                                column,
                                options,
                                key=(
                                    f"predict_"
                                    f"{column}"
                                ),
                            )
                        )

                elif (
                    column_type
                    == "datetime"
                ):
                    date_values = (
                        pd.to_datetime(
                            df[
                                column
                            ],
                            errors="coerce",
                        )
                        .dropna()
                    )

                    if (
                        len(
                            date_values
                        )
                        > 0
                    ):
                        default_date = (
                            date_values
                            .iloc[0]
                            .date()
                        )

                    else:
                        default_date = (
                            pd.Timestamp
                            .today()
                            .date()
                        )

                    raw_input[
                        column
                    ] = (
                        st.date_input(
                            column,
                            value=(
                                default_date
                            ),
                            key=(
                                f"predict_"
                                f"{column}"
                            ),
                        )
                    )

                else:
                    raw_input[
                        column
                    ] = (
                        st.text_input(
                            column,
                            key=(
                                f"predict_"
                                f"{column}"
                            ),
                        )
                    )

            visible_index += 1

        if st.button(
            "Predict",
            type="primary",
        ):
            raw_prediction_df = (
                pd.DataFrame(
                    [
                        raw_input
                    ]
                )
            )

            raw_prediction_df[
                target
            ] = np.nan

            try:
                transformed_input = (
                    transform_with_preprocessor(
                        raw_prediction_df,
                        st.session_state[
                            "trained_cleaning_metadata"
                        ],
                    )
                )

                transformed_input = (
                    transformed_input[
                        st.session_state[
                            "features"
                        ]
                    ]
                )

                transformed_values = (
                    transformed_input
                    .to_numpy(
                        dtype=float
                    )
                )

                prediction_scaler = (
                    st.session_state[
                        "scaler"
                    ]
                )

                if (
                    prediction_scaler
                    is not None
                ):
                    transformed_values = (
                        prediction_scaler
                        .transform(
                            transformed_values
                        )
                    )

                prediction = (
                    st.session_state[
                        "trained_model"
                    ](
                        transformed_values[
                            0
                        ]
                    ).data
                )

                if (
                    task
                    == "Regression"
                ):
                    st.metric(
                        f"Predicted "
                        f"{target}",
                        f"{prediction:.4f}",
                    )

                else:
                    classes = (
                        st.session_state[
                            "classes"
                        ]
                    )

                    predicted_class = (
                        classes[1]
                        if prediction
                        >= 0
                        else classes[0]
                    )

                    st.metric(
                        f"Predicted "
                        f"{target}",
                        str(
                            predicted_class
                        ),
                    )

                    st.caption(
                        "Raw MiniGrad output: "
                        f"{prediction:.4f}"
                    )

            except Exception as error:
                st.error(
                    f"Prediction failed: "
                    f"{error}"
                )


elif (
    "trained_model"
    in st.session_state
):
    st.info(
        "The dataset, target, preprocessing, or selected features "
        "changed. Train MiniGrad again before predicting."
    )