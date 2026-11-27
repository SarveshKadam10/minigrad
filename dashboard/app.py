import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import random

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
from sklearn.preprocessing import StandardScaler

from minigrad.nn import MLP
from minigrad.optim import SGD


st.set_page_config(
    page_title="MiniGrad Playground",
    layout="wide",
)

st.title("MiniGrad Playground")

st.write(
    "Upload a dataset, configure a neural network, "
    "train it with MiniGrad, evaluate the model, and make predictions."
)

uploaded_file = st.file_uploader(
    "Upload a CSV dataset",
    type=["csv"],
)


if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    col1, col2 = st.columns(2)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])

    target = st.selectbox(
        "Target column",
        df.columns,
    )

    available_features = [
        column
        for column in df.columns
        if column != target
    ]

    features = st.multiselect(
        "Input features",
        available_features,
        default=available_features,
    )

    task = st.selectbox(
        "Task",
        ["Classification", "Regression"],
    )

    st.subheader("Current Configuration")

    st.write("Target:", target)
    st.write("Features:", features)
    st.write("Task:", task)

    st.subheader("Data Validation")

    if not features:
        st.error("Select at least one input feature.")
        st.stop()

    non_numeric_features = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric_features:
        st.error(
            "MiniGrad currently supports numeric features only: "
            + ", ".join(non_numeric_features)
        )
        st.stop()

    if not pd.api.types.is_numeric_dtype(df[target]):
        st.error(
            "The target column must currently be numeric."
        )
        st.stop()

    selected_columns = features + [target]

    missing_values = (
        df[selected_columns]
        .isnull()
        .sum()
        .sum()
    )

    if missing_values > 0:
        st.error(
            f"The selected data contains "
            f"{missing_values} missing values."
        )
        st.stop()

    st.success("Dataset is ready for MiniGrad.")

    if len(df) > 5000:
        st.warning(
            f"This dataset contains {len(df):,} rows. "
            "MiniGrad uses scalar computation graphs, so training "
            "on very large datasets can be slow. You can limit the "
            "number of rows used for training below."
        )

    st.subheader("Model Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        hidden_layers = st.text_input(
            "Hidden layers",
            value="4,4",
            help=(
                "Example: 4,4 creates two hidden "
                "layers with 4 neurons each."
            ),
        )

        activation = st.selectbox(
            "Hidden activation",
            ["tanh", "relu"],
        )

        learning_rate = st.number_input(
            "Learning rate",
            min_value=0.0001,
            max_value=1.0,
            value=0.05,
            step=0.01,
            format="%.4f",
        )

    with col2:
        epochs = st.number_input(
            "Epochs",
            min_value=1,
            max_value=5000,
            value=50,
            step=10,
        )

        test_size = st.slider(
            "Test set size",
            min_value=0.1,
            max_value=0.4,
            value=0.2,
            step=0.05,
        )

        scale_features = st.checkbox(
            "Standardize features",
            value=True,
        )

    with col3:
        batch_size = st.selectbox(
            "Batch size",
            [16, 32, 64, 128, 256],
            index=2,
        )

        max_rows = st.number_input(
            "Maximum rows to use",
            min_value=100,
            max_value=max(100, len(df)),
            value=min(5000, len(df)),
            step=100,
            help=(
                "MiniGrad is a scalar educational engine. "
                "Limiting large datasets keeps training practical."
            ),
        )

    try:
        architecture = [
            int(size.strip())
            for size in hidden_layers.split(",")
            if size.strip()
        ]

        if (
            not architecture
            or any(size <= 0 for size in architecture)
        ):
            raise ValueError

    except ValueError:
        st.error(
            "Hidden layers must look like: 16,16"
        )
        st.stop()

    output_activation = (
        "tanh"
        if task == "Classification"
        else "linear"
    )

    network_string = (
        f"{len(features)} → "
        + " → ".join(
            str(size)
            for size in architecture
        )
        + " → 1"
    )

    st.write("Network:", network_string)
    st.write("Output activation:", output_activation)
    st.write("Batch size:", batch_size)

    train_button = st.button(
        "Train MiniGrad",
        type="primary",
    )

    if train_button:
        random.seed(42)
        np.random.seed(42)

        model_signature = {
            "filename": uploaded_file.name,
            "target": target,
            "features": tuple(features),
            "task": task,
        }

        working_df = df[selected_columns].copy()

        if len(working_df) > int(max_rows):
            if task == "Classification":
                sampled_parts = []

                for _, group in working_df.groupby(target):
                    fraction = (
                        int(max_rows)
                        / len(working_df)
                    )

                    sample_count = max(
                        1,
                        int(len(group) * fraction),
                    )

                    sample_count = min(
                        sample_count,
                        len(group),
                    )

                    sampled_parts.append(
                        group.sample(
                            n=sample_count,
                            random_state=42,
                        )
                    )

                working_df = pd.concat(
                    sampled_parts
                )

                if len(working_df) > int(max_rows):
                    working_df = working_df.sample(
                        n=int(max_rows),
                        random_state=42,
                    )

                working_df = working_df.sample(
                    frac=1,
                    random_state=42,
                )

            else:
                working_df = working_df.sample(
                    n=int(max_rows),
                    random_state=42,
                )

        st.write(
            "Rows used:",
            len(working_df),
        )

        X = working_df[
            features
        ].to_numpy(
            dtype=float
        )

        y = working_df[
            target
        ].to_numpy(
            dtype=float
        )

        classes = None

        if task == "Classification":
            classes = np.unique(y)

            if len(classes) != 2:
                st.error(
                    "MiniGrad currently supports "
                    "binary classification only."
                )
                st.stop()

            class_to_target = {
                classes[0]: -1.0,
                classes[1]: 1.0,
            }

            y = np.array([
                class_to_target[value]
                for value in y
            ])

        try:
            X_train, X_test, y_train, y_test = (
                train_test_split(
                    X,
                    y,
                    test_size=test_size,
                    random_state=42,
                    stratify=(
                        y
                        if task == "Classification"
                        else None
                    ),
                )
            )

        except ValueError as error:
            st.error(
                f"Could not split the dataset: {error}"
            )
            st.stop()

        scaler = None

        if scale_features:
            scaler = StandardScaler()

            X_train = scaler.fit_transform(
                X_train
            )

            X_test = scaler.transform(
                X_test
            )

        model = MLP(
            len(features),
            architecture + [1],
            activation=activation,
            output_activation=output_activation,
        )

        optimizer = SGD(
            model.parameters(),
            lr=learning_rate,
        )

        parameter_count = len(
            model.parameters()
        )

        st.write(
            "Train samples:",
            len(X_train),
        )

        st.write(
            "Test samples:",
            len(X_test),
        )

        st.write(
            "Trainable parameters:",
            parameter_count,
        )

        losses = []

        progress_bar = st.progress(0)
        status = st.empty()

        n_train = len(X_train)

        for epoch in range(int(epochs)):
            indices = np.random.permutation(
                n_train
            )

            epoch_loss = 0.0
            batch_count = 0

            for start in range(
                0,
                n_train,
                int(batch_size),
            ):
                batch_indices = indices[
                    start:
                    start + int(batch_size)
                ]

                X_batch = X_train[
                    batch_indices
                ]

                y_batch = y_train[
                    batch_indices
                ]

                predictions = [
                    model(row)
                    for row in X_batch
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
                ) / len(y_batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.data
                batch_count += 1

            average_loss = (
                epoch_loss
                / batch_count
            )

            losses.append(
                average_loss
            )

            progress_bar.progress(
                (epoch + 1)
                / int(epochs)
            )

            status.text(
                f"Epoch {epoch + 1}/"
                f"{int(epochs)} "
                f"- Loss: "
                f"{average_loss:.6f}"
            )

        test_predictions = np.array([
            model(row).data
            for row in X_test
        ])

        st.success(
            "Training complete!"
        )

        st.subheader(
            "Model Performance"
        )

        if task == "Classification":
            predicted_classes = np.where(
                test_predictions >= 0,
                1.0,
                -1.0,
            )

            accuracy = accuracy_score(
                y_test,
                predicted_classes,
            )

            precision = precision_score(
                y_test,
                predicted_classes,
                pos_label=1.0,
                zero_division=0,
            )

            recall = recall_score(
                y_test,
                predicted_classes,
                pos_label=1.0,
                zero_division=0,
            )

            f1 = f1_score(
                y_test,
                predicted_classes,
                pos_label=1.0,
                zero_division=0,
            )

            (
                metric1,
                metric2,
                metric3,
                metric4,
            ) = st.columns(4)

            metric1.metric(
                "Accuracy",
                f"{accuracy:.2%}",
            )

            metric2.metric(
                "Precision",
                f"{precision:.2%}",
            )

            metric3.metric(
                "Recall",
                f"{recall:.2%}",
            )

            metric4.metric(
                "F1 Score",
                f"{f1:.2%}",
            )

            cm = confusion_matrix(
                y_test,
                predicted_classes,
                labels=[-1.0, 1.0],
            )

            cm_df = pd.DataFrame(
                cm,
                index=[
                    f"Actual {classes[0]}",
                    f"Actual {classes[1]}",
                ],
                columns=[
                    f"Predicted {classes[0]}",
                    f"Predicted {classes[1]}",
                ],
            )

            st.subheader(
                "Confusion Matrix"
            )

            st.dataframe(cm_df)

            predicted_original = np.where(
                test_predictions >= 0,
                classes[1],
                classes[0],
            )

            actual_original = np.where(
                y_test >= 0,
                classes[1],
                classes[0],
            )

            results_df = pd.DataFrame({
                "Actual":
                    actual_original,
                "Predicted":
                    predicted_original,
                "Raw MiniGrad Output":
                    test_predictions,
            })

        else:
            mse = mean_squared_error(
                y_test,
                test_predictions,
            )

            rmse = np.sqrt(mse)

            mae = mean_absolute_error(
                y_test,
                test_predictions,
            )

            r2 = r2_score(
                y_test,
                test_predictions,
            )

            (
                metric1,
                metric2,
                metric3,
                metric4,
            ) = st.columns(4)

            metric1.metric(
                "MSE",
                f"{mse:.4f}",
            )

            metric2.metric(
                "RMSE",
                f"{rmse:.4f}",
            )

            metric3.metric(
                "MAE",
                f"{mae:.4f}",
            )

            metric4.metric(
                "R²",
                f"{r2:.4f}",
            )

            st.subheader(
                "Actual vs Predicted"
            )

            fig_pred, ax_pred = (
                plt.subplots()
            )

            ax_pred.scatter(
                y_test,
                test_predictions,
            )

            minimum = min(
                y_test.min(),
                test_predictions.min(),
            )

            maximum = max(
                y_test.max(),
                test_predictions.max(),
            )

            ax_pred.plot(
                [minimum, maximum],
                [minimum, maximum],
                linestyle="--",
            )

            ax_pred.set_xlabel(
                "Actual"
            )

            ax_pred.set_ylabel(
                "Predicted"
            )

            ax_pred.set_title(
                "Actual vs Predicted"
            )

            st.pyplot(fig_pred)
            plt.close(fig_pred)

            results_df = pd.DataFrame({
                "Actual":
                    y_test,
                "Predicted":
                    test_predictions,
            })

        st.subheader(
            "Training Loss"
        )

        fig_loss, ax_loss = (
            plt.subplots()
        )

        ax_loss.plot(losses)

        ax_loss.set_xlabel(
            "Epoch"
        )

        ax_loss.set_ylabel(
            "Loss"
        )

        ax_loss.set_title(
            "Training Loss"
        )

        st.pyplot(fig_loss)
        plt.close(fig_loss)

        st.subheader(
            "Test Predictions"
        )

        st.dataframe(
            results_df,
            width="stretch",
        )

        st.download_button(
            "Download Test Predictions",
            data=results_df.to_csv(
                index=False
            ),
            file_name=(
                "minigrad_predictions.csv"
            ),
            mime="text/csv",
        )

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
            "losses"
        ] = losses

        st.session_state[
            "X_test"
        ] = X_test

        st.session_state[
            "y_test"
        ] = y_test

        st.session_state[
            "test_predictions"
        ] = test_predictions

        st.session_state[
            "results_df"
        ] = results_df

        st.session_state[
            "model_signature"
        ] = model_signature

        if task == "Classification":
            st.session_state[
                "classes"
            ] = classes

    current_signature = {
        "filename": uploaded_file.name,
        "target": target,
        "features": tuple(features),
        "task": task,
    }

    model_is_current = (
        "trained_model"
        in st.session_state
        and st.session_state.get(
            "model_signature"
        )
        == current_signature
    )

    if model_is_current:
        st.divider()

        st.subheader(
            "Predict New Data"
        )

        model = st.session_state[
            "trained_model"
        ]

        scaler = st.session_state[
            "scaler"
        ]

        trained_features = (
            st.session_state[
                "features"
            ]
        )

        trained_task = (
            st.session_state[
                "task"
            ]
        )

        trained_target = (
            st.session_state[
                "target"
            ]
        )

        input_values = []

        cols = st.columns(2)

        for i, feature in enumerate(
            trained_features
        ):
            feature_default = float(
                df[feature].median()
            )

            with cols[i % 2]:
                value = st.number_input(
                    feature,
                    value=feature_default,
                    key=(
                        f"prediction_"
                        f"{feature}"
                    ),
                )

                input_values.append(
                    value
                )

        if st.button(
            "Predict",
            type="primary",
        ):
            new_data = np.array(
                [input_values],
                dtype=float,
            )

            if scaler is not None:
                new_data = (
                    scaler.transform(
                        new_data
                    )
                )

            prediction = model(
                new_data[0]
            ).data

            if (
                trained_task
                == "Regression"
            ):
                st.metric(
                    f"Predicted "
                    f"{trained_target}",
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
                    if prediction >= 0
                    else classes[0]
                )

                st.metric(
                    f"Predicted "
                    f"{trained_target}",
                    str(
                        predicted_class
                    ),
                )

                st.caption(
                    "Raw MiniGrad output: "
                    f"{prediction:.4f}"
                )

    elif (
        "trained_model"
        in st.session_state
    ):
        st.info(
            "The dataset or model "
            "configuration has changed. "
            "Train MiniGrad again before "
            "making predictions."
        )