import matplotlib.pyplot as plt
import streamlit as st


def render_training_results(results):
    task = results["task"]
    metrics = results["metrics"]
    losses = results["losses"]
    results_df = results["results_df"]

    if task == "Classification":
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}",
        )

        col2.metric(
            "Precision",
            f"{metrics['precision']:.2%}",
        )

        col3.metric(
            "Recall",
            f"{metrics['recall']:.2%}",
        )

        col4.metric(
            "F1 Score",
            f"{metrics['f1']:.2%}",
        )

        st.subheader("Confusion Matrix")

        st.dataframe(
            results["confusion_matrix"],
            width="stretch",
        )

    else:
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "MSE",
            f"{metrics['mse']:.4f}",
        )

        col2.metric(
            "RMSE",
            f"{metrics['rmse']:.4f}",
        )

        col3.metric(
            "MAE",
            f"{metrics['mae']:.4f}",
        )

        col4.metric(
            "R²",
            f"{metrics['r2']:.4f}",
        )

        st.subheader("Actual vs Predicted")

        y_test = results["y_test"]
        predictions = results[
            "test_predictions"
        ]

        fig, ax = plt.subplots()

        ax.scatter(
            y_test,
            predictions,
        )

        minimum = min(
            y_test.min(),
            predictions.min(),
        )

        maximum = max(
            y_test.max(),
            predictions.max(),
        )

        ax.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--",
        )

        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(
            "Actual vs Predicted"
        )

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Training Loss")

    fig, ax = plt.subplots()

    ax.plot(losses)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Test Predictions")

    st.dataframe(
        results_df,
        width="stretch",
    )

    st.download_button(
        "Download Test Predictions",
        data=results_df.to_csv(
            index=False
        ),
        file_name="minigrad_predictions.csv",
        mime="text/csv",
    )