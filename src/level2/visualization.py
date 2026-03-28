import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def create_simple_visualizations():
    """Create basic visualizations for all datasets"""
    
    # Create output directories
    os.makedirs('outputs/plots', exist_ok=True)
    
    # List of datasets
    datasets = [
        ('data/iris.csv', 'Iris'),
        ('data/Stock Prices Data Set.csv', 'Stock'),
        ('data/Sentiment dataset.csv', 'Sentiment'),
        ('data/house_prediction_reformatted.csv', 'House'),
        ('data/churn-bigml-20.csv', 'Churn_20'),
        ('data/churn-bigml-80.csv', 'Churn_80')
    ]
    
    for filepath, name in datasets:
        try:
            if not os.path.exists(filepath):
                print(f"Skipping {filepath} - file not found")
                continue
                
            print(f"\nProcessing {name}...")
            df = pd.read_csv(filepath)
            
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {df.columns.tolist()[:5]}...")
            
            # For numerical columns
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(num_cols) > 0:
                # Distribution plots
                n_cols = min(3, len(num_cols))
                n_rows = (len(num_cols) + n_cols - 1) // n_cols
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
                
                if n_rows == 1:
                    axes = [axes] if n_cols == 1 else axes
                
                for idx, col in enumerate(num_cols[:6]):  # Limit to first 6 columns
                    if n_rows == 1 and n_cols == 1:
                        ax = axes
                    else:
                        ax = axes[idx // n_cols, idx % n_cols] if n_rows > 1 else axes[idx]
                    
                    ax.hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
                    ax.set_title(f'{col}')
                    ax.set_xlabel(col)
                    ax.set_ylabel('Frequency')
                    ax.grid(True, alpha=0.3)
                
                # Hide unused subplots
                if n_rows > 1:
                    for idx in range(len(num_cols), n_rows * n_cols):
                        if idx < n_rows * n_cols:
                            axes[idx // n_cols, idx % n_cols].set_visible(False)
                
                plt.suptitle(f'{name} - Numerical Feature Distributions', fontsize=14)
                plt.tight_layout()
                plt.savefig(f'outputs/plots/{name}_distributions.png', dpi=100, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved distributions plot")
                
                # Correlation matrix if multiple numeric columns
                if len(num_cols) > 1:
                    plt.figure(figsize=(10, 8))
                    correlation = df[num_cols].corr()
                    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True)
                    plt.title(f'{name} - Correlation Matrix')
                    plt.tight_layout()
                    plt.savefig(f'outputs/plots/{name}_correlation.png', dpi=100, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ Saved correlation plot")
            
            # Special visualizations for specific datasets
            if name == 'Iris':
                # Pairplot for iris
                if 'species' in df.columns:
                    sns.pairplot(df, hue='species')
                    plt.savefig('outputs/plots/Iris_pairplot.png', dpi=100, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ Saved pairplot")
                    
            elif name == 'Sentiment':
                # Sentiment distribution
                if 'Sentiment' in df.columns:
                    plt.figure(figsize=(8, 6))
                    sentiment_counts = df['Sentiment'].value_counts()
                    plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%')
                    plt.title('Sentiment Distribution')
                    plt.savefig('outputs/plots/Sentiment_pie.png', dpi=100, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ Saved sentiment pie chart")
                    
            elif name == 'House':
                # Target variable distribution
                target_col = df.columns[-1]  # Last column is usually target
                plt.figure(figsize=(10, 6))
                plt.hist(df[target_col], bins=30, edgecolor='black', alpha=0.7)
                plt.title(f'House Price Distribution (MEDV)')
                plt.xlabel('Median Value ($1000s)')
                plt.ylabel('Frequency')
                plt.grid(True, alpha=0.3)
                plt.savefig('outputs/plots/House_price_distribution.png', dpi=100, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved price distribution plot")
                
            elif 'Churn' in name:
                # Churn rate
                if 'Churn' in df.columns:
                    plt.figure(figsize=(8, 6))
                    churn_rate = df['Churn'].value_counts(normalize=True) * 100
                    bars = plt.bar(churn_rate.index.astype(str), churn_rate.values, color=['green', 'red'])
                    plt.title(f'Churn Rate - {name}')
                    plt.xlabel('Churn')
                    plt.ylabel('Percentage (%)')
                    plt.ylim(0, 100)
                    
                    # Add percentage labels
                    for bar in bars:
                        height = bar.get_height()
                        plt.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.1f}%', ha='center', va='bottom')
                    
                    plt.savefig(f'outputs/plots/{name}_churn_rate.png', dpi=100, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ Saved churn rate plot")
                    
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    print("\n" + "="*50)
    print("✓ Visualization complete!")
    print(f"✓ Plots saved in 'outputs/plots/' folder")
    print("="*50)

if __name__ == "__main__":
    create_simple_visualizations()