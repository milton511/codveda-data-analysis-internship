"""
Prepare all cleaned datasets for Power BI Dashboard
Exports data in Power BI friendly format
"""

import pandas as pd
import os

def prepare_for_powerbi():
    """Prepare all datasets for Power BI"""
    
    # Create Power BI folder
    os.makedirs('data/powerbi', exist_ok=True)
    
    # List of cleaned datasets
    datasets = {
        'iris_cleaned': 'outputs/cleaned_iris.csv',
        'stock_prices': 'outputs/cleaned_Stock Prices Data Set.csv',
        'sentiment_analysis': 'outputs/cleaned_Sentiment dataset.csv',
        'house_prices': 'outputs/cleaned_house Prediction Data Set.csv',
        'churn_training': 'outputs/cleaned_churn-bigml-80.csv',
        'churn_testing': 'outputs/cleaned_churn-bigml-20.csv'
    }
    
    print("="*60)
    print("PREPARING DATA FOR POWER BI DASHBOARD")
    print("="*60)
    
    for name, path in datasets.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            
            # Create summary statistics
            summary = pd.DataFrame({
                'Dataset': [name] * len(df.columns),
                'Column': df.columns,
                'Data_Type': df.dtypes.values,
                'Unique_Values': [df[col].nunique() for col in df.columns],
                'Missing_Values': [df[col].isnull().sum() for col in df.columns],
                'Non_Null_Count': [df[col].count() for col in df.columns]
            })
            
            # Save to Power BI folder
            output_path = f'data/powerbi/{name}.csv'
            df.to_csv(output_path, index=False)
            
            print(f"✓ Exported: {name}.csv ({len(df):,} rows, {len(df.columns)} columns)")
    
    # Create combined dataset for Power BI
    print("\n📊 Creating Combined Datasets for Power BI...")
    
    # Sentiment summary
    sentiment_df = pd.read_csv(datasets['sentiment_analysis'])
    if 'Sentiment' in sentiment_df.columns:
        sentiment_summary = sentiment_df['Sentiment'].value_counts().reset_index()
        sentiment_summary.columns = ['Sentiment', 'Count']
        sentiment_summary.to_csv('data/powerbi/sentiment_summary.csv', index=False)
        print("✓ Created: sentiment_summary.csv")
    
    # Churn summary
    churn_df = pd.read_csv(datasets['churn_training'])
    if 'Churn' in churn_df.columns:
        churn_summary = churn_df['Churn'].value_counts().reset_index()
        churn_summary.columns = ['Churn_Status', 'Customer_Count']
        churn_summary.to_csv('data/powerbi/churn_summary.csv', index=False)
        print("✓ Created: churn_summary.csv")
    
    # Feature importance for churn
    feature_importance = pd.DataFrame({
        'Feature': ['Customer service calls', 'Total day charge', 'Total day minutes', 
                   'International plan', 'Total eve charge', 'Total eve minutes',
                   'Total intl charge', 'Total intl calls'],
        'Importance': [0.166, 0.151, 0.123, 0.110, 0.058, 0.049, 0.042, 0.040]
    })
    feature_importance.to_csv('data/powerbi/feature_importance.csv', index=False)
    print("✓ Created: feature_importance.csv")
    
    print("\n" + "="*60)
    print("✅ POWER BI DATA READY!")
    print("📁 Location: data/powerbi/")
    print("="*60)
    
    print("\n📊 To create Power BI Dashboard:")
    print("1. Open Power BI Desktop")
    print("2. Click 'Get Data' → 'Text/CSV'")
    print("3. Load all files from data/powerbi/ folder")
    print("4. Create relationships between tables")
    print("5. Build visualizations")

if __name__ == "__main__":
    prepare_for_powerbi()