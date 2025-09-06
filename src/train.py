import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import mlflow
import mlflow.xgboost
import matplotlib.pyplot as plt
import joblib
import os
import numpy as np

def train_model():
    """
    Trains an XGBoost model on the diabetes dataset, logs the experiment with MLflow,
    and saves the model and a feature importance plot.
    """
    # Define paths
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, '..', 'data', 'diabetes_dataset.csv')
    models_dir = os.path.join(base_dir, '..', 'models')
    images_dir = os.path.join(base_dir, '..', 'images')

    # Create directories if they don't exist
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    # Load data
    print("Loading data...")
    df = pd.read_csv(data_path)
    X = df.drop('target', axis=1)
    y = df['target']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Set MLflow experiment
    mlflow.set_experiment("XGBoost Diabetes Regression")

    # Start an MLflow run
    with mlflow.start_run():
        # Define model and parameters
        params = {
            'objective': 'reg:squarederror',
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.1,
            'seed': 42
        }
        model = xgb.XGBRegressor(**params)

        # Train the model
        print("Training model...")
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Evaluate the model
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        print(f"RMSE: {rmse}")

        # Log parameters and metrics to MLflow
        mlflow.log_params(params)
        mlflow.log_metric("rmse", rmse)

        # --- Feature Importance Plot ---
        print("Creating and saving feature importance plot...")
        fig, ax = plt.subplots(figsize=(10, 8))
        xgb.plot_importance(model, ax=ax)
        plt.title('Feature Importance')
        plt.tight_layout()
        plot_path = os.path.join(images_dir, 'feature_importance.png')
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path, 'plots')

        # --- Save and Log Model ---
        # Save with joblib for the FastAPI app
        model_path_joblib = os.path.join(models_dir, f'xgboost_model_{pd.Timestamp.now().strftime("%Y%m%d%H%M%S")}.joblib')
        joblib.dump(model, model_path_joblib)
        print(f"Model saved to {model_path_joblib}")

        # Log model with MLflow
        mlflow.xgboost.log_model(model, "xgboost-model")
        print("Model logged to MLflow.")

        print("\nTo see the results, run 'mlflow ui' in your terminal.")

if __name__ == "__main__":
    train_model()