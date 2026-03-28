import pandas as pd
import numpy as np
import os
import sys

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_and_explore_dataset(filepath, name):
    """Load dataset and show basic info"""
    try:
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            return None
            
        df = pd.read_csv(filepath)
        print(f"\n{'='*50}")
        print(f"Dataset: {name}")
        print(f"{'='*50}")
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {df.columns.tolist()}")
        print(f"\nData Types:\n{df.dtypes}")
        print(f"\nMissing Values:\n{df.isnull().sum()}")
        print(f"\nFirst 5 rows:\n{df.head()}")
        print(f"\nBasic Statistics:\n{df.describe()}")
        return df
    except Exception as e:
        print(f"Error loading {name}: {e}")
        return None

def clean_data(df):
    """Clean the dataset"""
    if df is None:
        return None
    
    df_clean = df.copy()
    
    # Remove duplicates
    initial_shape = df_clean.shape
    df_clean = df_clean.drop_duplicates()
    print(f"Removed {initial_shape[0] - df_clean.shape[0]} duplicates")
    
    # Handle missing values
    for col in df_clean.columns:
        missing_count = df_clean[col].isnull().sum()
        if missing_count > 0:
            if df_clean[col].dtype in ['int64', 'float64']:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
                print(f"Filled {missing_count} missing values in '{col}' with median")
            else:
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
                print(f"Filled {missing_count} missing values in '{col}' with mode")
    
    return df_clean

def main():
    # Create outputs directory
    os.makedirs('outputs', exist_ok=True)
    
    # List of datasets - check what files actually exist
    datasets = [
        ('data/iris.csv', 'Iris Dataset'),
        ('data/Stock Prices Data Set.csv', 'Stock Prices'),
        ('data/Sentiment dataset.csv', 'Sentiment Dataset'),
        ('data/house Prediction Data Set.csv', 'House Prices'),
        ('data/churn-bigml-20.csv', 'Churn Data (20%)'),
        ('data/churn-bigml-80.csv', 'Churn Data (80%)')
    ]
    
    for filepath, name in datasets:
        print(f"\nProcessing {name}...")
        df = load_and_explore_dataset(filepath, name)
        if df is not None:
            df_clean = clean_data(df)
            if df_clean is not None:
                output_file = f'outputs/cleaned_{os.path.basename(filepath)}'
                df_clean.to_csv(output_file, index=False)
                print(f"Saved cleaned data to {output_file}")
        print("-" * 50)

if __name__ == "__main__":
    main()