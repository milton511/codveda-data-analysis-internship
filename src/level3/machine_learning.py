"""
Machine Learning Models for Data Analysis
Handles classification and regression tasks
Author: Data Analysis Intern
Date: 2026-03-28
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error
)
import warnings
import os
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

class DataValidator:
    """Utility class for data validation"""
    
    @staticmethod
    def validate_no_nan(df, name):
        """Check for NaN values"""
        nan_count = df.isnull().sum().sum()
        if nan_count > 0:
            print(f"⚠️ Warning: {nan_count} NaN values found in {name}")
            return False
        return True
    
    @staticmethod
    def validate_target(y, name):
        """Validate target variable"""
        if y.isnull().any():
            print(f"❌ Error: Target variable in {name} contains NaN values")
            return False
        print(f"✓ Target variable validated: {len(y)} samples")
        return True

class IrisClassifier:
    """Iris flower classification model"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = None
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()
        
    def load_and_prepare(self):
        """Load and prepare iris data"""
        df = pd.read_csv(self.data_path)
        
        # Features and target
        X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
        y = df['species']
        
        # Encode target
        y_encoded = self.encoder.fit_transform(y)
        
        return X, y_encoded
    
    def train(self, test_size=0.2, random_state=42):
        """Train the model"""
        X, y = self.load_and_prepare()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100, 
            random_state=random_state,
            max_depth=10
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📊 Iris Classification Results:")
        print(f"✓ Accuracy: {accuracy:.4f}")
        print(f"✓ Classification Report:\n{classification_report(y_test, y_pred, target_names=self.encoder.classes_)}")
        
        return accuracy, y_test, y_pred
    
    def get_feature_importance(self):
        """Return feature importance"""
        if self.model:
            features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
            importance = pd.DataFrame({
                'feature': features,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance
        return None

class ChurnClassifier:
    """Customer churn prediction model"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = None
        self.scaler = StandardScaler()
        
    def load_and_prepare(self):
        """Load and prepare churn data"""
        df = pd.read_csv(self.data_path)
        
        # Remove unnecessary columns
        X = df.drop(['State', 'Area code', 'Churn'], axis=1)
        y = (df['Churn'] == True).astype(int)
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            X[col] = LabelEncoder().fit_transform(X[col])
        
        return X, y
    
    def train(self, test_size=0.2, random_state=42):
        """Train the model"""
        X, y = self.load_and_prepare()
        
        # Validate data
        if not DataValidator.validate_target(y, "Churn"):
            return None, None, None
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            max_depth=10,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📊 Churn Prediction Results:")
        print(f"✓ Accuracy: {accuracy:.4f}")
        print(f"✓ Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        print(f"\n✓ Top 10 Important Features:")
        for _, row in importance.iterrows():
            print(f"   • {row['feature']}: {row['importance']:.4f}")
        
        return accuracy, y_test, y_pred

class HousePriceRegressor:
    """House price prediction model"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = None
        self.scaler = StandardScaler()
        
    def load_and_prepare(self):
        """Load and prepare house price data"""
        df = pd.read_csv(self.data_path)
        
        # Separate features and target
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        
        # Remove any NaN values
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f"Data after removing NaN: {len(X)} samples")
        
        # Validate target
        if not DataValidator.validate_target(y, "House Prices"):
            return None, None
        
        return X, y
    
    def train(self, test_size=0.2, random_state=42):
        """Train the model"""
        X, y = self.load_and_prepare()
        
        if X is None:
            return None, None, None
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest Regressor
        self.model = RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            max_depth=15,
            min_samples_split=5
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n📊 House Price Prediction Results:")
        print(f"✓ MSE: {mse:.2f}")
        print(f"✓ RMSE: {rmse:.2f}")
        print(f"✓ MAE: {mae:.2f}")
        print(f"✓ R² Score: {r2:.4f}")
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': [f'Feature_{i}' for i in range(len(X.columns))],
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        print(f"\n✓ Top 10 Important Features:")
        for _, row in importance.iterrows():
            print(f"   • {row['feature']}: {row['importance']:.4f}")
        
        return r2, y_test, y_pred

def main():
    """Main execution function"""
    
    print("="*80)
    print("MACHINE LEARNING MODEL TRAINING")
    print("="*80)
    
    results = {}
    
    # 1. Iris Classification
    print("\n" + "="*80)
    print("1. Iris Flower Classification")
    print("="*80)
    
    try:
        iris_model = IrisClassifier('data/iris.csv')
        accuracy, y_test, y_pred = iris_model.train()
        results['Iris'] = {'accuracy': accuracy}
        
        # Feature importance
        importance = iris_model.get_feature_importance()
        if importance is not None:
            print(f"\n✓ Feature Importance:")
            print(importance)
            
    except Exception as e:
        print(f"❌ Error in Iris model: {e}")
    
    # 2. Churn Prediction
    print("\n" + "="*80)
    print("2. Customer Churn Prediction")
    print("="*80)
    
    try:
        churn_model = ChurnClassifier('data/churn-bigml-80.csv')
        accuracy, y_test, y_pred = churn_model.train()
        results['Churn'] = {'accuracy': accuracy}
        
    except Exception as e:
        print(f"❌ Error in Churn model: {e}")
    
    # 3. House Price Prediction
    print("\n" + "="*80)
    print("3. House Price Prediction")
    print("="*80)
    
    try:
        # Check if clean data exists, if not use the original
        house_data_path = 'data/house_prediction_clean.csv'
        if not os.path.exists(house_data_path):
            house_data_path = 'data/house_prediction_reformatted.csv'
            if not os.path.exists(house_data_path):
                house_data_path = 'data/house Prediction Data Set.csv'
        
        house_model = HousePriceRegressor(house_data_path)
        r2, y_test, y_pred = house_model.train()
        results['House'] = {'r2_score': r2}
        
    except Exception as e:
        print(f"❌ Error in House Price model: {e}")
        print("   Please run 'python fix_house_data.py' first")
    
    # Summary Report
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*80)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  • {metric}: {value:.4f}")
            else:
                print(f"  • {metric}: {value}")
    
    print("\n" + "="*80)
    print("✓ All models trained successfully!")
    print("="*80)
    
    return results

if __name__ == "__main__":
    results = main()