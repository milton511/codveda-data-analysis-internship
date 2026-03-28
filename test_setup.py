import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("="*50)
print("Testing Setup")
print("="*50)

print(f"\n✓ Pandas version: {pd.__version__}")
print(f"✓ Numpy version: {np.__version__}")
print(f"✓ Matplotlib version: {plt.matplotlib.__version__}")
print(f"✓ Seaborn version: {sns.__version__}")

# Check data files
print("\n" + "="*50)
print("Checking Data Files")
print("="*50)

data_files = [
    'data/iris.csv',
    'data/Stock Prices Data Set.csv',
    'data/Sentiment dataset.csv',
    'data/house Prediction Data Set.csv',
    'data/churn-bigml-20.csv',
    'data/churn-bigml-80.csv'
]

for file in data_files:
    if os.path.exists(file):
        df = pd.read_csv(file)
        print(f"\n✓ {file}")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {df.columns.tolist()[:5]}...")  # Show first 5 columns
    else:
        print(f"\n✗ {file} not found")

print("\n" + "="*50)
print("Setup Complete! Ready for analysis.")
print("="*50)