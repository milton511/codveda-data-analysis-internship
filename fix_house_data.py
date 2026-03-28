"""
House Price Data Preprocessing
Cleans and reformats the Boston Housing dataset
Author: Data Analysis Intern
Date: 2026-03-28
"""

import pandas as pd
import numpy as np
import os

def load_and_clean_house_data(input_path, output_path):
    """
    Load and clean the house price dataset
    
    Parameters:
    -----------
    input_path : str
        Path to raw house data file
    output_path : str
        Path to save cleaned data
        
    Returns:
    --------
    pd.DataFrame : Cleaned dataframe
    """
    
    # Load data
    df = pd.read_csv(input_path, header=None)
    
    print(f"Original shape: {df.shape}")
    
    # Split single column into multiple columns
    if df.shape[1] == 1:
        # Split by whitespace
        data = df[0].str.split(r'\s+', expand=True)
        data = data.apply(pd.to_numeric, errors='coerce')
        
        print(f"Split into {data.shape[1]} columns")
        
        # Define column names for Boston Housing dataset
        columns = [
            'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
            'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
        ]
        
        # Handle extra column if present
        if data.shape[1] == len(columns):
            data.columns = columns
        elif data.shape[1] == len(columns) + 1:
            # Drop the extra column (usually index)
            data = data.iloc[:, 1:]
            data.columns = columns
            print(f"Dropped extra column, now {data.shape[1]} columns")
        else:
            # Use generic column names
            data.columns = [f'feature_{i}' for i in range(data.shape[1])]
            print(f"Using generic column names")
        
        # Remove rows with NaN values
        initial_rows = len(data)
        data = data.dropna()
        rows_removed = initial_rows - len(data)
        if rows_removed > 0:
            print(f"Removed {rows_removed} rows with NaN values")
        
        # Validate target column
        target_col = data.columns[-1]
        print(f"Target column: {target_col}")
        print(f"Target range: {data[target_col].min():.2f} - {data[target_col].max():.2f}")
        print(f"Target mean: {data[target_col].mean():.2f}")
        print(f"Target median: {data[target_col].median():.2f}")
        
        # Save cleaned data
        data.to_csv(output_path, index=False)
        print(f"\n✓ Cleaned data saved to: {output_path}")
        print(f"✓ Final shape: {data.shape}")
        
        return data
    
    else:
        print("Data already has multiple columns")
        df.to_csv(output_path, index=False)
        return df

def main():
    """Main execution function"""
    
    input_file = 'data/house Prediction Data Set.csv'
    output_file = 'data/house_prediction_clean.csv'
    
    if os.path.exists(input_file):
        cleaned_data = load_and_clean_house_data(input_file, output_file)
        
        # Verify no NaN values
        assert cleaned_data.isnull().sum().sum() == 0, "NaN values still present"
        print(f"\n✓ Data validation passed: No NaN values")
        
    else:
        print(f"Error: {input_file} not found")

if __name__ == "__main__":
    main()