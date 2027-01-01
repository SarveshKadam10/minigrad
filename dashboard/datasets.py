from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.datasets import make_moons


DATA_DIR = (
    Path(__file__)
    .resolve()
    .parent
    / "data"
)


def load_two_moons():
    X, y = make_moons(
        n_samples=200,
        noise=0.12,
        random_state=42,
    )

    return pd.DataFrame({
        "feature_1": X[:, 0],
        "feature_2": X[:, 1],
        "class": y,
    })


def load_regression():
    rng = np.random.default_rng(
        42
    )

    x = np.linspace(
        -2,
        2,
        200,
    )

    noise = rng.normal(
        0,
        0.15,
        size=len(x),
    )

    y = x**2 + noise

    return pd.DataFrame({
        "x": x,
        "target": y,
    })


def load_customer_demo():
    rng = np.random.default_rng(
        42
    )

    n = 250

    age = rng.integers(
        18,
        70,
        n,
    )

    income = rng.normal(
        65000,
        18000,
        n,
    )

    time_on_site = rng.normal(
        55,
        15,
        n,
    )

    internet_usage = rng.normal(
        170,
        40,
        n,
    )

    score = (
        -0.04 * (age - 35)
        + 0.00002
        * (income - 65000)
        + 0.03
        * (time_on_site - 55)
        + 0.01
        * (internet_usage - 170)
    )

    probability = (
        1
        / (
            1
            + np.exp(
                -score
            )
        )
    )

    clicked = (
        rng.random(n)
        < probability
    ).astype(int)

    return pd.DataFrame({
        "age":
            age,
        "income":
            income.round(2),
        "time_on_site":
            time_on_site.round(2),
        "internet_usage":
            internet_usage.round(2),
        "clicked":
            clicked,
    })


def load_boston():
    path = (
        DATA_DIR
        / "boston.csv"
    )

    return pd.read_csv(
        path
    )


DATASETS = {
    "Two Moons — Classification": {
        "loader":
            load_two_moons,
        "task":
            "Classification",
        "target":
            "class",
        "description": (
            "A nonlinear binary classification dataset "
            "with two interleaving moon-shaped classes."
        ),
    },

    "Synthetic Customer Ads — Classification": {
        "loader":
            load_customer_demo,
        "task":
            "Classification",
        "target":
            "clicked",
        "description": (
            "A small synthetic advertising dataset for "
            "testing binary classification."
        ),
    },

    "Quadratic — Regression": {
        "loader":
            load_regression,
        "task":
            "Regression",
        "target":
            "target",
        "description": (
            "A noisy quadratic regression dataset "
            "based on y = x²."
        ),
    },

    "Boston Housing — Regression": {
        "loader":
            load_boston,
        "task":
            "Regression",
        "target":
            "MEDV",
        "description": (
            "The classic Boston Housing dataset with "
            "506 observations and 13 input features. "
            "The target MEDV represents median home "
            "value in thousands of dollars."
        ),
    },
}