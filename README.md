# MiniGrad

MiniGrad is a small scalar autograd and neural network engine I built in Python to understand backpropagation from the ground up.

Instead of using PyTorch to handle gradients and training, the core of MiniGrad builds a computation graph, calculates gradients with reverse-mode automatic differentiation, and updates neural network parameters using SGD.

The engine works with scalar values, so it is not intended to compete with production deep learning frameworks. The goal of the project is to understand what is actually happening when we call operations such as:

```python
loss.backward()
optimizer.step()
```

## Live Demo

I built an interactive Streamlit playground around MiniGrad so the engine can be tested on built-in examples or user-uploaded datasets.

**Live app:**  
https://minigrad-nn-from-scratch.streamlit.app/

The playground supports an end-to-end machine learning workflow:

```text
Raw dataset
    ↓
Dataset profiling
    ↓
Cleaning recommendations
    ↓
Missing-value handling
    ↓
Categorical / date preprocessing
    ↓
Train / test split
    ↓
Feature scaling
    ↓
MiniGrad MLP
    ↓
Evaluation
    ↓
Prediction on new data
```

The neural network itself still uses MiniGrad's own scalar autograd engine, MLP implementation, and SGD optimizer.

## What's New in v1.1

Version 1.1 expands the Streamlit playground into a more complete data-to-prediction workflow.

### Dataset analysis

The dashboard automatically profiles uploaded datasets and detects:

- Numeric columns
- Numeric values stored as text
- Categorical columns
- Boolean columns
- Datetime columns
- Missing values
- Duplicate rows
- IQR outlier flags
- Identifier-like columns
- High-cardinality categorical columns
- High-missingness columns

### Intelligent preprocessing recommendations

MiniGrad can recommend preprocessing actions based on the structure of the data.

Examples include:

```text
PassengerId → Drop: identifier-like
Name        → Drop: identifier-like
Ticket      → Drop: high cardinality
Cabin       → Drop: high missingness
Age         → Median imputation
Sex         → Binary encoding
Embarked    → Mode imputation + one-hot encoding
```

These are recommendations rather than mandatory transformations. The user can review and override preprocessing decisions from the dashboard.

### Missing-value handling

Depending on the feature type and distribution, the dashboard supports:

- Mean imputation
- Median imputation
- Mode imputation
- Constant-value imputation
- Row removal

For numeric columns, MiniGrad uses skewness and IQR outlier information when recommending mean or median imputation.

### Categorical features

Categorical inputs can now be transformed automatically.

Supported strategies include:

- Binary encoding
- One-hot encoding
- Dropping high-cardinality features

The fitted category mappings are stored and reused when predicting new observations.

### Identifier and high-cardinality detection

Columns that appear to represent identifiers can be automatically detected and recommended for removal.

Examples include:

```text
id
PassengerId
customer_id
student_id
uuid
name
```

High-cardinality categorical columns can also be detected when the number of unique values is large relative to the number of observations.

### Datetime features

Datetime columns can be converted into:

```text
year
month
day
day of week
```

The same transformation is reused during inference.

### Outlier analysis

Numeric features are analyzed using the IQR rule.

The dashboard can:

- Display the number of outlier flags
- Show a boxplot
- Keep the observations
- Clip values to the IQR boundaries
- Remove rows containing outliers

Keeping outliers is the default because an unusual observation is not necessarily an invalid observation.

### Feature scaling

Scaling is performed **after the train/test split** to avoid leaking information from the test set into training.

Available options:

- StandardScaler
- MinMaxScaler
- No scaling

The fitted scaler is stored and reused for future predictions.

### Persistent model results

Training results are stored in the Streamlit session.

This means making a new prediction no longer causes the previous evaluation results to disappear.

### Reusable prediction preprocessing

A preprocessing pipeline is fitted during training and reused during inference.

For example:

```text
Raw input:
Sex = male
Embarked = S

        ↓

Saved categorical mappings
        ↓

Saved one-hot columns
        ↓

Saved feature order
        ↓

Saved scaler
        ↓

MiniGrad MLP
        ↓

Prediction
```

This ensures new observations go through the same transformations as the training data.

## What I Implemented

### Autograd engine

- Scalar `Value` objects
- Computation graph construction
- Reverse-mode automatic differentiation
- Topological backpropagation
- Gradient accumulation
- Addition
- Subtraction
- Multiplication
- Division
- Powers
- Exponential
- `tanh`
- ReLU
- Linear activation

### Neural networks

- `Neuron`
- `Layer`
- `MLP`
- Configurable hidden activations
- Configurable output activation
- Parameter collection
- Gradient reset

### Optimization and training

- SGD optimizer
- Mini-batch training in the Streamlit application
- Classification
- Regression

### Validation

- Numerical finite-difference gradient checking
- PyTorch autograd comparison
- 20 automated pytest tests
- End-to-end learning test

### Visualization

- Computation graph visualization
- Classification decision boundary
- Training loss plots
- Regression fit
- Actual-vs-predicted plots
- Outlier boxplots
- Confusion matrix

## Basic Autograd Example

```python
from minigrad.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

y = (a * b + c).tanh()

y.backward()

print(y.data)
print(a.grad)
print(b.grad)
print(c.grad)
```

Every operation creates another `Value` and keeps track of the values that produced it.

When `backward()` is called, MiniGrad walks through the computation graph in reverse topological order and applies the local derivatives using the chain rule.

## Computation Graph

I added Graphviz visualization to make both the forward values and calculated gradients easier to inspect.

![Computation Graph](images/computation_graph.png)

For example:

```text
e = a * b
d = e + c
f = tanh(d)
```

After calling:

```python
f.backward()
```

each node contains its gradient with respect to the final output.

## Neural Networks

The neural network API is built around:

```text
Neuron → Layer → MLP
```

For example:

```python
from minigrad.nn import MLP

model = MLP(3, [4, 4, 1])
```

creates:

```text
3 → 4 → 4 → 1
```

Hidden and output activations can be configured separately:

```python
model = MLP(
    1,
    [16, 16, 1],
    activation="tanh",
    output_activation="linear",
)
```

This is important for regression because a `tanh` output would restrict predictions to `[-1, 1]`.

## Training

Parameter updates are handled by a small SGD optimizer:

```python
from minigrad.optim import SGD

optimizer = SGD(
    model.parameters(),
    lr=0.05,
)

optimizer.zero_grad()

loss.backward()

optimizer.step()
```

The optimizer is intentionally small. The purpose is to keep the training process visible instead of hiding it behind a large framework API.

The Streamlit application also supports mini-batch training.

The underlying forward and backward operations remain scalar.

## Two Moons Classification

I trained a:

```text
2 → 16 → 16 → 1
```

MLP on the Two Moons dataset.

The model contains 337 trainable parameters and uses `tanh` activations.

Classification labels are mapped from:

```text
0 / 1
```

to:

```text
-1 / +1
```

to match the range of the final `tanh` neuron.

Results:

| Metric | Start | Final |
|---|---:|---:|
| Loss | 1.4999 | 0.1178 |
| Accuracy | 51% | **97%** |

![Two Moons Decision Boundary](images/decision_boundary.png)

The interesting part for me was seeing the network move from an almost random classifier to learning the curved decision boundary using only my own autograd and SGD implementation.

### Training Loss

![Two Moons Training Loss](images/loss_curve.png)

## Regression

I also tested whether the same engine could learn a regression problem.

The example learns:

```text
y = x²
```

using:

```text
1 → 16 → 16 → 1
```

with `tanh` hidden layers and a linear output neuron.

The model contains 321 trainable parameters.

The MSE decreased from:

```text
5.1512 → 0.0584
```

![Regression Fit](images/regression_fit.png)

### Regression Loss

![Regression Loss](images/regression_loss.png)

## Titanic Classification

The v1.1 preprocessing pipeline was also tested on the Titanic dataset.

The raw dataset contains a mixture of numeric, categorical, identifier-like, high-cardinality, and heavily missing columns.

The preprocessing system identified transformations such as:

```text
PassengerId → Drop
Name        → Drop
Ticket      → Drop
Cabin       → Drop
Age         → Median imputation
Sex         → Binary encoding
Embarked    → Mode + one-hot encoding
```

After preprocessing, a MiniGrad MLP was trained using:

```text
9 → 8 → 8 → 1
```

with `tanh` activations.

A test run achieved:

| Metric | Result |
|---|---:|
| Accuracy | **81.01%** |
| Precision | **83.02%** |
| Recall | **63.77%** |
| F1 Score | **72.13%** |

Example confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 101 | 9 |
| Actual 1 | 25 | 44 |

The purpose of this example is not to optimize Titanic performance. It demonstrates that MiniGrad can now take a relatively messy real-world-style CSV through preprocessing, training, evaluation, and inference using the from-scratch neural network engine.

## Interactive Playground

The current workflow is:

```text
1. Choose dataset
       ↓
2. Analyze dataset
       ↓
3. Select target and preprocessing
       ↓
4. Review cleaned dataset
       ↓
5. Configure MiniGrad
       ↓
6. Train and evaluate
       ↓
7. Predict new observations
```

### Built-in datasets

The playground includes built-in examples so visitors can try MiniGrad without finding their own CSV:

- **Two Moons — Classification** — nonlinear binary classification with two interleaving moon-shaped classes.
- **Synthetic Customer Ads — Classification** — synthetic customer behavior data for binary classification.
- **Quadratic — Regression** — a noisy regression problem based on `y = x²`.
- **Boston Housing — Regression** — 506 observations with 13 input features for predicting median home value.

Users can also upload their own CSV files and run them through the same profiling, preprocessing, training, evaluation, and prediction workflow.

## Classification

The dashboard currently supports binary classification using a single `tanh` output neuron.

The two target classes are internally mapped to:

```text
-1
+1
```

The dashboard reports:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix
- Raw MiniGrad output

The decision rule is:

```text
output < 0  → first class
output >= 0 → second class
```

The raw `tanh` output should **not** be interpreted as a calibrated probability.

## Regression

Regression models use a linear final neuron.

The dashboard reports:

- MSE
- RMSE
- MAE
- R²
- Actual-vs-predicted plot
- Training loss

## New-Data Prediction

After training, MiniGrad stores:

```text
trained model
fitted preprocessing metadata
categorical mappings
one-hot categories
feature order
fitted scaler
```

New observations are transformed using the same fitted preprocessing pipeline before being passed to the trained network.

The network does not need to be retrained for each prediction.

## Checking the Gradients

Since the project depends on correct gradients, I did not want to rely only on seeing the loss decrease.

There are currently **20 pytest tests** covering:

- Autograd operations
- Gradient accumulation
- Neural network classes
- SGD
- Numerical gradients
- End-to-end learning

Run them with:

```bash
python -m pytest -v
```

Current result:

```text
20 passed
```

I also implemented finite-difference gradient checking:

```python
def numerical_gradient(f, x, h=1e-6):
    return (
        f(x + h) - f(x - h)
    ) / (2 * h)
```

and compared MiniGrad against PyTorch autograd.

For:

```text
y = tanh(a * b + c)
```

using `float64` in PyTorch:

| | MiniGrad | PyTorch |
|---|---:|---:|
| Output | 0.999329299739067 | 0.999329299739067 |
| `dy/da` | -0.0040228520490775965 | -0.0040228520490775965 |
| `dy/db` | 0.002681901366051731 | 0.002681901366051731 |
| `dy/dc` | 0.0013409506830258655 | 0.0013409506830258655 |

For this expression, the values and gradients matched PyTorch at the displayed precision.

PyTorch is only used for validation. It is **not** used by MiniGrad for forward passes, backpropagation, training, or Streamlit inference.

## Project Structure

```text
minigrad/
│
├── minigrad/
│   ├── __init__.py
│   ├── engine.py
│   ├── nn.py
│   ├── optim.py
│   └── visualize.py
│
├── dashboard/
│   ├── app.py
│   ├── cleaning.py
│   ├── datasets.py
│   ├── preprocessing.py
│   └── ui.py
│
├── examples/
│   ├── moons.py
│   ├── regression.py
│   ├── graph_demo.py
│   └── pytorch_validation.py
│
├── tests/
│   ├── test_gradients.py
│   └── test_nn.py
│
├── notebooks/
│   └── from_scratch.ipynb
│
├── images/
│   ├── computation_graph.png
│   ├── decision_boundary.png
│   ├── loss_curve.png
│   ├── regression_fit.png
│   └── regression_loss.png
│
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── LICENSE
```

## Setup

Clone the repository:

```bash
git clone https://github.com/SarveshKadam10/minigrad.git
cd minigrad
```

Create a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Run the tests:

```bash
python -m pytest -v
```

## Run the Examples

Two Moons:

```bash
python -m examples.moons
```

Regression:

```bash
python -m examples.regression
```

Computation graph:

```bash
python -m examples.graph_demo
```

PyTorch validation requires the development dependencies:

```bash
pip install -r requirements-dev.txt
python -m examples.pytorch_validation
```

## Run the Dashboard Locally

```bash
python -m streamlit run dashboard/app.py
```

Or use the hosted version:

https://minigrad-nn-from-scratch.streamlit.app/

## Limitations

MiniGrad is still fundamentally a **scalar autograd engine**.

Even though the dashboard uses mini-batches, each example inside a batch is processed through scalar `Value` objects instead of vectorized tensor operations.

Because of this, MiniGrad is much slower than libraries such as PyTorch or scikit-learn on large datasets.

Current limitations include:

- Binary classification only
- Scalar rather than tensor operations
- No GPU acceleration
- No model serialization
- SGD is currently the main optimizer
- Limited activation and loss functions
- High-cardinality categorical features are generally better dropped than encoded
- Large datasets can take a long time to train

These limitations are also part of what makes the project useful for learning. The scalar implementation keeps the computation graph, local derivatives, chain rule, and gradient flow easy to inspect.

## Things I Want to Add

- Tensor/vectorized operations
- Adam optimizer
- Momentum SGD
- More loss functions
- Sigmoid and log operations
- Multiclass classification
- Model save/load
- A common `Module` base class
- More gradient validation cases

A tensor-based version would be a natural next step because it would make it possible to compare scalar and vectorized automatic differentiation directly.

## Acknowledgment

I started this project while learning backpropagation from Andrej Karpathy's micrograd material. The scalar autograd design is inspired by micrograd.

After learning the basic implementation, I extended it into this project with a separate neural network module, configurable activations, SGD, automated tests, numerical gradient checking, classification and regression examples, computation graph visualization, PyTorch validation, mini-batch training, an interactive Streamlit application, dataset profiling, reusable preprocessing, and new-data inference.

The goal wasn't to recreate a production framework. It was to make sure I could build and explain the pieces behind one.
