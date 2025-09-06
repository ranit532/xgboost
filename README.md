# XGBoost Regression Project for MLOps Portfolio

This project demonstrates a full proof-of-concept for an XGBoost regression model, designed to be a portfolio piece for MLOps roles. It includes data preparation, model training, experiment tracking with MLflow, and a basic API endpoint.

## 1. XGBoost: The Algorithm

XGBoost, which stands for "Extreme Gradient Boosting," is a powerful and efficient implementation of the gradient boosting algorithm. It's known for its performance and speed, making it a popular choice for competitive machine learning and industry applications.

### Core Concepts

- **Gradient Boosting:** XGBoost is a type of boosting ensemble method. Boosting works by building models sequentially, where each new model corrects the errors of the previous one. It doesn't just train models on random subsets of data; it trains them on the *mistakes* (residuals) of the prior model.
- **Decision Trees:** The underlying models in XGBoost are decision trees.
- **Regularization:** XGBoost includes L1 (Lasso) and L2 (Ridge) regularization terms in its objective function to prevent overfitting, which is a significant advantage over standard gradient boosting.
- **Optimizations:** It employs several optimizations for speed and efficiency, including parallel processing (at the tree node level) and cache-aware access.

### Mathematical Formulation

The core of XGBoost is its objective function, which it tries to minimize at each step of the training process. The objective function is a combination of a loss function and a regularization term.

**Objective Function:**
```
Obj(t) = Σ [l(y_i, ŷ_i^(t-1) + f_t(x_i))] + Ω(f_t)
```
Where:
- `l(y_i, ŷ_i)` is the loss function, which measures the difference between the actual value `y_i` and the predicted value `ŷ_i`. For regression, this is often Mean Squared Error (MSE).
- `ŷ_i^(t-1)` is the prediction from the previous `t-1` models.
- `f_t(x_i)` is the new model (a decision tree) being added at step `t`.
- `Ω(f_t)` is the regularization term, which penalizes the complexity of the new model `f_t`.

**Regularization Term:**
```
Ω(f_t) = γT + ½λΣ(w_j^2)
```
Where:
- `T` is the number of leaves in the tree.
- `w_j` is the score of the j-th leaf.
- `γ` (gamma) and `λ` (lambda) are regularization parameters that control the penalty.

By optimizing this objective function, XGBoost finds the best tree structure that improves upon the previous predictions while keeping the model as simple as possible.

## 2. Industry Use Cases

XGBoost is versatile and used across many industries:

- **Finance:** For credit risk scoring, fraud detection, and algorithmic trading.
- **Retail:** For sales forecasting, customer churn prediction, and recommendation systems.
- **Healthcare:** For predicting disease risk and analyzing clinical trial data.
- **Web & Advertising:** For ad click-through rate prediction and ranking search results.

## 3. Project Setup and Execution

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository
```bash
git clone <your-repo-url>
cd xgboost-project
```

### Step 2: Install Dependencies
Ensure you have Python 3.8+ installed. It's recommended to use a virtual environment.
```bash
# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

# Install the required libraries
pip install -r requirements.txt
```

### Step 3: Generate the Dataset
The first script prepares the dataset for training. It loads the Diabetes dataset from scikit-learn and saves it as a CSV file.
```bash
python src/prepare_data.py
```
This will create a `diabetes_dataset.csv` file in the `data/` directory.

### Step 4: Train the Model
This script trains the XGBoost model and uses MLflow to track the experiment.
```bash
python src/train.py
```
This will:
1.  Load the dataset.
2.  Train an XGBoost regressor.
3.  Save the trained model in the `models/` directory.
4.  Save a feature importance plot in the `images/` directory.
5.  Create an `mlruns` directory to store MLflow experiment data.

### Step 5: Analyze Results with MLflow
To inspect the logged experiments, run the MLflow UI.
```bash
mlflow ui
```
Open your web browser and navigate to `http://127.0.0.1:5000`. You will see the run you just executed, with its parameters, RMSE metric, and the feature importance plot artifact.

## 4. Model Results

The model's performance is evaluated using the Root Mean Squared Error (RMSE). The feature importance plot below shows which features the model found most predictive.

![Feature Importance Plot](images/feature_importance.png)

This plot is generated during the training process and saved in the `images` directory. It provides valuable insight into how the model is making its predictions. For this dataset, features like `s5`, `bmi`, and `bp` are strong indicators.