"""
Comprehensive Data Preview Tool
Allows interactive viewing of all datasets
Author: Data Analysis Intern
Date: 2026-03-28
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

class DataPreview:
    """Interactive data preview tool"""
    
    def __init__(self):
        self.datasets = {}
        self.load_all_datasets()
    
    def load_all_datasets(self):
        """Load all datasets"""
        print("📂 Loading datasets...")
        
        # Define dataset paths
        dataset_configs = {
            'Iris Dataset': {
                'path': 'data/iris.csv',
                'description': 'Flower measurements for 3 species of iris',
                'target': 'species'
            },
            'Stock Prices': {
                'path': 'data/Stock Prices Data Set.csv',
                'description': 'Historical stock prices for multiple companies',
                'target': 'close'
            },
            'Social Media Sentiment': {
                'path': 'data/Sentiment dataset.csv',
                'description': 'Social media posts with sentiment labels',
                'target': 'Sentiment'
            },
            'House Prices (Boston)': {
                'path': 'data/house_prediction_clean.csv',
                'description': 'Boston housing dataset with 14 features',
                'target': 'MEDV'
            },
            'Customer Churn (Training)': {
                'path': 'data/churn-bigml-80.csv',
                'description': '80% of customer data for model training',
                'target': 'Churn'
            },
            'Customer Churn (Testing)': {
                'path': 'data/churn-bigml-20.csv',
                'description': '20% of customer data for model testing',
                'target': 'Churn'
            }
        }
        
        for name, config in dataset_configs.items():
            if os.path.exists(config['path']):
                try:
                    df = pd.read_csv(config['path'])
                    self.datasets[name] = {
                        'data': df,
                        'description': config['description'],
                        'target': config['target'],
                        'path': config['path']
                    }
                    print(f"  ✓ Loaded: {name} ({df.shape[0]:,} rows, {df.shape[1]} columns)")
                except Exception as e:
                    print(f"  ✗ Error loading {name}: {e}")
        
        print(f"\n✓ Total datasets loaded: {len(self.datasets)}")
    
    def preview_all(self):
        """Generate preview for all datasets"""
        print("\n" + "="*100)
        print("COMPREHENSIVE DATA PREVIEW")
        print("="*100)
        
        for name, dataset in self.datasets.items():
            self.preview_dataset(name, dataset)
    
    def preview_dataset(self, name, dataset):
        """Preview a single dataset"""
        df = dataset['data']
        
        print(f"\n{'='*100}")
        print(f"📊 {name}")
        print(f"{'='*100}")
        print(f"Description: {dataset['description']}")
        print(f"Source: {dataset['path']}")
        print(f"\n📏 Dimensions: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Memory usage
        memory_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
        print(f"💾 Memory Usage: {memory_mb:.2f} MB")
        
        # Target variable
        if dataset['target'] in df.columns:
            target_values = df[dataset['target']]
            if target_values.dtype in ['int64', 'float64']:
                print(f"\n🎯 Target Variable: {dataset['target']} (Numerical)")
                print(f"   Range: {target_values.min():.2f} - {target_values.max():.2f}")
                print(f"   Mean: {target_values.mean():.2f}")
                print(f"   Std Dev: {target_values.std():.2f}")
            else:
                print(f"\n🎯 Target Variable: {dataset['target']} (Categorical)")
                value_counts = target_values.value_counts()
                for val, count in value_counts.items():
                    print(f"   {val}: {count} ({count/len(df)*100:.1f}%)")
        
        # Data types
        print(f"\n📋 Data Types:")
        dtype_counts = df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            print(f"   {dtype}: {count} columns")
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\n⚠️ Missing Values:")
            for col, count in missing[missing > 0].items():
                print(f"   {col}: {count} ({count/len(df)*100:.1f}%)")
        else:
            print(f"\n✓ No missing values found")
        
        # Column list
        print(f"\n📑 Columns ({len(df.columns)} total):")
        for i, col in enumerate(df.columns, 1):
            dtype = df[col].dtype
            sample = str(df[col].iloc[0])[:50] if len(df) > 0 else "N/A"
            print(f"   {i:2d}. {col:30s} ({dtype}) - Sample: {sample}")
        
        # Statistical summary for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(f"\n📊 Statistical Summary (Numeric Columns):")
            print(df[numeric_cols].describe().to_string())
        
        # First 5 rows
        print(f"\n🔍 First 5 rows:")
        print(df.head().to_string())
        
        # Last 5 rows
        print(f"\n🔍 Last 5 rows:")
        print(df.tail().to_string())
        
        # Duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            print(f"\n⚠️ Duplicate Rows: {duplicates} ({duplicates/len(df)*100:.2f}%)")
        else:
            print(f"\n✓ No duplicate rows found")
    
    def export_to_csv(self, output_dir='outputs/previews'):
        """Export all datasets to CSV preview files"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n📁 Exporting previews to {output_dir}/")
        
        for name, dataset in self.datasets.items():
            filename = f"{output_dir}/{name.replace(' ', '_')}_preview.csv"
            dataset['data'].to_csv(filename, index=False)
            print(f"  ✓ Saved: {filename}")
        
        print(f"\n✓ Exported {len(self.datasets)} preview files")
    
    def generate_summary_statistics(self):
        """Generate summary statistics for all datasets"""
        print("\n" + "="*100)
        print("SUMMARY STATISTICS")
        print("="*100)
        
        summary_data = []
        
        for name, dataset in self.datasets.items():
            df = dataset['data']
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            summary = {
                'Dataset': name,
                'Rows': df.shape[0],
                'Columns': df.shape[1],
                'Numeric Columns': len(numeric_cols),
                'Missing Values': df.isnull().sum().sum(),
                'Memory (MB)': df.memory_usage(deep=True).sum() / 1024 / 1024,
                'Duplicates': df.duplicated().sum()
            }
            
            # Add target info
            if dataset['target'] in df.columns:
                target = df[dataset['target']]
                if target.dtype in ['int64', 'float64']:
                    summary['Target Type'] = 'Numerical'
                    summary['Target Mean'] = target.mean()
                    summary['Target Std'] = target.std()
                else:
                    summary['Target Type'] = 'Categorical'
                    summary['Target Unique'] = target.nunique()
            
            summary_data.append(summary)
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        
        return summary_df
    
    def interactive_explore(self):
        """Interactive exploration menu"""
        while True:
            print("\n" + "="*100)
            print("DATA EXPLORATION MENU")
            print("="*100)
            print("1. Preview all datasets")
            print("2. Preview specific dataset")
            print("3. View summary statistics")
            print("4. Export previews to CSV")
            print("5. Check data quality")
            print("6. Exit")
            
            choice = input("\nSelect option (1-6): ").strip()
            
            if choice == '1':
                self.preview_all()
            elif choice == '2':
                print("\nAvailable datasets:")
                for i, name in enumerate(self.datasets.keys(), 1):
                    print(f"   {i}. {name}")
                try:
                    idx = int(input("\nSelect dataset number: ")) - 1
                    name = list(self.datasets.keys())[idx]
                    self.preview_dataset(name, self.datasets[name])
                except:
                    print("Invalid selection")
            elif choice == '3':
                self.generate_summary_statistics()
            elif choice == '4':
                self.export_to_csv()
            elif choice == '5':
                self.check_data_quality()
            elif choice == '6':
                print("\n✓ Exiting data preview. Goodbye!")
                break
            else:
                print("Invalid choice. Please select 1-6.")
    
    def check_data_quality(self):
        """Check data quality issues"""
        print("\n" + "="*100)
        print("DATA QUALITY REPORT")
        print("="*100)
        
        for name, dataset in self.datasets.items():
            df = dataset['data']
            print(f"\n📊 {name}")
            print("-" * 50)
            
            # Check for missing values
            missing = df.isnull().sum()
            if missing.sum() > 0:
                print(f"⚠️ Missing Values: {missing.sum()} total")
                for col, count in missing[missing > 0].items():
                    print(f"   • {col}: {count} ({count/len(df)*100:.1f}%)")
            else:
                print("✓ No missing values")
            
            # Check for duplicates
            duplicates = df.duplicated().sum()
            if duplicates > 0:
                print(f"⚠️ Duplicate rows: {duplicates} ({duplicates/len(df)*100:.2f}%)")
            else:
                print("✓ No duplicate rows")
            
            # Check for outliers (using IQR method)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            outliers_found = False
            for col in numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                if len(outliers) > 0:
                    if not outliers_found:
                        print("\n⚠️ Potential Outliers:")
                        outliers_found = True
                    print(f"   • {col}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.1f}%)")
            
            if not outliers_found:
                print("✓ No significant outliers detected")
            
            # Check for constant columns
            constant_cols = []
            for col in df.columns:
                if df[col].nunique() == 1:
                    constant_cols.append(col)
            if constant_cols:
                print(f"⚠️ Constant columns: {constant_cols}")
            else:
                print("✓ No constant columns")
            
            # Data type suggestions
            for col in df.columns:
                if df[col].dtype == 'object':
                    try:
                        pd.to_numeric(df[col])
                        print(f"💡 Suggestion: Column '{col}' might be better as numeric")
                    except:
                        pass

def main():
    """Main execution"""
    print("="*100)
    print("DATA PREVIEW TOOL - Codveda Data Analysis Internship")
    print("="*100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    preview = DataPreview()
    
    # Auto-generate summary statistics
    summary = preview.generate_summary_statistics()
    
    # Export summary to CSV
    summary.to_csv('outputs/dataset_summary.csv', index=False)
    print(f"\n✓ Summary saved to: outputs/dataset_summary.csv")
    
    # Start interactive menu
    preview.interactive_explore()

if __name__ == "__main__":
    main()