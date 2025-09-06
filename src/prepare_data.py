import pandas as pd
from sklearn.datasets import load_diabetes
import os

def create_dataset():
    """
    Loads the Diabetes dataset from scikit-learn, converts it to a pandas DataFrame,
    and saves it to a CSV file.
    """
    # Define the path to save the dataset
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    output_path = os.path.join(data_dir, 'diabetes_dataset.csv')

    # Load the dataset
    print("Loading Diabetes dataset...")
    diabetes = load_diabetes()
    
    # Create a pandas DataFrame
    df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    df['target'] = diabetes.target
    
    # Save the DataFrame to a CSV file
    print(f"Saving dataset to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Dataset created successfully.")

if __name__ == "__main__":
    create_dataset()
