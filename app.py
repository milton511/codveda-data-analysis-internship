"""
Codveda Data Analysis System - Professional Production Server
Auto-training AI models with self-improvement capabilities
"""

import os
import pandas as pd
import numpy as np
import json
import pickle
from datetime import datetime
from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS
import threading
import time
import logging
from pathlib import Path

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global variables to store trained models and metadata
trained_models = {}
model_metadata = {}
training_history = []

class AutoTrainer:
    """Automatic model trainer with self-improvement capabilities"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.performance_history = []
        
    def train_all_models(self, force_retrain=False):
        """Train or retrain all models automatically"""
        logger.info("🔄 Starting automatic model training...")
        
        results = {
            'iris': self.train_iris_model(force_retrain),
            'churn': self.train_churn_model(force_retrain),
            'house': self.train_house_model(force_retrain)
        }
        
        # Save training history
        training_history.append({
            'timestamp': datetime.now().isoformat(),
            'results': results
        })
        
        # Save models to disk
        self.save_models()
        
        logger.info("✅ Model training complete!")
        return results
    
    def train_iris_model(self, force_retrain=False):
        """Train Iris classification model"""
        try:
            df = pd.read_csv('data/iris.csv')
            X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
            y = df['species']
            
            # Encode labels
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
            self.encoders['iris'] = le
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers['iris'] = scaler
            
            # Train model
            model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Feature importance
            feature_importance = dict(zip(X.columns, model.feature_importances_))
            
            self.models['iris'] = model
            
            result = {
                'accuracy': accuracy,
                'feature_importance': feature_importance,
                'samples': len(df),
                'classes': le.classes_.tolist()
            }
            
            logger.info(f"✓ Iris Model - Accuracy: {accuracy:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error training Iris model: {e}")
            return {'error': str(e)}
    
    def train_churn_model(self, force_retrain=False):
        """Train customer churn prediction model"""
        try:
            df = pd.read_csv('data/churn-bigml-80.csv')
            
            # Prepare features
            X = df.drop(['State', 'Area code', 'Phone', 'Churn'], axis=1)
            y = (df['Churn'] == True).astype(int)
            
            # Encode categorical variables
            categorical_cols = X.select_dtypes(include=['object']).columns
            encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
                encoders[col] = le
            self.encoders['churn'] = encoders
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # Scale
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers['churn'] = scaler
            
            # Train model
            model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, class_weight='balanced', n_jobs=-1)
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Feature importance
            feature_importance = dict(zip(X.columns, model.feature_importances_))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
            
            self.models['churn'] = model
            
            result = {
                'accuracy': accuracy,
                'feature_importance': dict(top_features),
                'samples': len(df),
                'churn_rate': float(y.mean() * 100)
            }
            
            logger.info(f"✓ Churn Model - Accuracy: {accuracy:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error training Churn model: {e}")
            return {'error': str(e)}
    
    def train_house_model(self, force_retrain=False):
        """Train house price prediction model"""
        try:
            # Try different possible file paths
            possible_paths = ['data/house_prediction_clean.csv', 'data/house_prediction_reformatted.csv', 'data/house Prediction Data Set.csv']
            df = None
            
            for path in possible_paths:
                if os.path.exists(path):
                    df = pd.read_csv(path)
                    break
            
            if df is None:
                raise FileNotFoundError("House price data not found")
            
            # Handle data format
            if df.shape[1] == 1:
                # Parse the data
                data = df.iloc[:, 0].str.split(r'\s+', expand=True)
                data = data.apply(pd.to_numeric, errors='coerce')
                data = data.dropna()
                df = data
            
            # Last column is target
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]
            
            # Remove NaN
            valid_mask = ~y.isna()
            X = X[valid_mask]
            y = y[valid_mask]
            
            # Split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Scale
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers['house'] = scaler
            
            # Train model
            model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Feature importance
            feature_importance = dict(zip([f'Feature_{i}' for i in range(len(X.columns))], model.feature_importances_))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
            
            self.models['house'] = model
            
            result = {
                'r2_score': r2,
                'mse': mse,
                'rmse': np.sqrt(mse),
                'feature_importance': dict(top_features),
                'samples': len(df)
            }
            
            logger.info(f"✓ House Model - R²: {r2:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error training House model: {e}")
            return {'error': str(e)}
    
    def predict(self, model_name, features):
        """Make predictions using trained model"""
        if model_name not in self.models:
            return {'error': 'Model not trained'}
        
        model = self.models[model_name]
        scaler = self.scalers.get(model_name)
        
        if scaler:
            features = scaler.transform([features])
        
        prediction = model.predict(features)
        
        if model_name == 'iris':
            prediction = self.encoders['iris'].inverse_transform(prediction)[0]
        elif model_name == 'churn':
            prediction = 'Churn' if prediction[0] == 1 else 'No Churn'
        elif model_name == 'house':
            prediction = f"${prediction[0]:,.2f}K"
        
        return {'prediction': str(prediction)}
    
    def save_models(self):
        """Save trained models to disk"""
        model_dir = 'models'
        os.makedirs(model_dir, exist_ok=True)
        
        for name, model in self.models.items():
            with open(f'{model_dir}/{name}_model.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        with open(f'{model_dir}/scalers.pkl', 'wb') as f:
            pickle.dump(self.scalers, f)
        
        with open(f'{model_dir}/encoders.pkl', 'wb') as f:
            pickle.dump(self.encoders, f)
        
        logger.info(f"Models saved to {model_dir}/")
    
    def load_models(self):
        """Load trained models from disk"""
        model_dir = 'models'
        if not os.path.exists(model_dir):
            return False
        
        try:
            for name in ['iris', 'churn', 'house']:
                model_path = f'{model_dir}/{name}_model.pkl'
                if os.path.exists(model_path):
                    with open(model_path, 'rb') as f:
                        self.models[name] = pickle.load(f)
            
            if os.path.exists(f'{model_dir}/scalers.pkl'):
                with open(f'{model_dir}/scalers.pkl', 'rb') as f:
                    self.scalers = pickle.load(f)
            
            if os.path.exists(f'{model_dir}/encoders.pkl'):
                with open(f'{model_dir}/encoders.pkl', 'rb') as f:
                    self.encoders = pickle.load(f)
            
            logger.info("Models loaded from disk")
            return True
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False

# Initialize trainer
trainer = AutoTrainer()

def background_training():
    """Background thread for automatic retraining"""
    while True:
        try:
            # Retrain every 24 hours
            time.sleep(86400)  # 24 hours
            logger.info("Starting scheduled retraining...")
            trainer.train_all_models(force_retrain=True)
        except Exception as e:
            logger.error(f"Background training error: {e}")

@app.route('/')
def index():
    """Serve dashboard"""
    return send_file('codveda_dashboard.html')

@app.route('/api/train', methods=['POST'])
def train_models():
    """API endpoint to trigger model training"""
    force = request.json.get('force', False) if request.json else False
    results = trainer.train_all_models(force_retrain=force)
    return jsonify({
        'status': 'success',
        'message': 'Models trained successfully',
        'results': results,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/models/status', methods=['GET'])
def model_status():
    """Get status of trained models"""
    return jsonify({
        'models_trained': list(trainer.models.keys()),
        'training_history': training_history[-5:],  # Last 5 training sessions
        'has_models': len(trainer.models) > 0
    })

@app.route('/api/datasets', methods=['GET'])
def get_datasets():
    """Get list of available datasets"""
    datasets = []
    
    dataset_configs = [
        {'name': 'Iris Dataset', 'path': 'data/iris.csv', 'desc': 'Flower measurements for 3 species', 'target': 'species'},
        {'name': 'Stock Prices', 'path': 'data/Stock Prices Data Set.csv', 'desc': 'Historical stock market data', 'target': 'close'},
        {'name': 'Social Media Sentiment', 'path': 'data/Sentiment dataset.csv', 'desc': 'Social media posts with sentiment', 'target': 'Sentiment'},
        {'name': 'House Prices', 'path': 'data/house_prediction_clean.csv', 'desc': 'Boston housing dataset', 'target': 'MEDV'},
        {'name': 'Customer Churn (80%)', 'path': 'data/churn-bigml-80.csv', 'desc': 'Training data for churn', 'target': 'Churn'},
        {'name': 'Customer Churn (20%)', 'path': 'data/churn-bigml-20.csv', 'desc': 'Test data for churn', 'target': 'Churn'}
    ]
    
    for config in dataset_configs:
        if os.path.exists(config['path']):
            df = pd.read_csv(config['path'])
            datasets.append({
                'name': config['name'],
                'path': config['path'],
                'rows': len(df),
                'cols': len(df.columns),
                'desc': config['desc'],
                'target': config['target']
            })
    
    return jsonify(datasets)

@app.route('/api/data', methods=['GET'])
def get_data():
    """Get data from CSV file"""
    filepath = request.args.get('file')
    limit = int(request.args.get('limit', 10))
    
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': f'File not found: {filepath}'}), 404
    
    try:
        df = pd.read_csv(filepath)
        total_rows = len(df)
        sample = df.head(limit)
        
        return jsonify({
            'total_rows': total_rows,
            'columns': df.columns.tolist(),
            'data': sample.to_dict('records')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/<model_name>', methods=['POST'])
def predict(model_name):
    """Make predictions using trained model"""
    data = request.json
    features = data.get('features', [])
    
    if model_name not in trainer.models:
        return jsonify({'error': 'Model not trained yet'}), 404
    
    result = trainer.predict(model_name, features)
    return jsonify(result)

@app.route('/api/performance', methods=['GET'])
def get_performance():
    """Get model performance metrics"""
    performance = {}
    
    if 'iris' in trainer.models and 'iris' in trainer.scalers:
        try:
            df = pd.read_csv('data/iris.csv')
            X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
            y = trainer.encoders['iris'].transform(df['species'])
            
            X_scaled = trainer.scalers['iris'].transform(X)
            y_pred = trainer.models['iris'].predict(X_scaled)
            performance['iris'] = {
                'accuracy': accuracy_score(y, y_pred),
                'samples': len(df)
            }
        except:
            pass
    
    if 'churn' in trainer.models:
        try:
            df = pd.read_csv('data/churn-bigml-80.csv')
            X = df.drop(['State', 'Area code', 'Phone', 'Churn'], axis=1)
            y = (df['Churn'] == True).astype(int)
            
            for col in X.select_dtypes(include=['object']).columns:
                X[col] = trainer.encoders['churn'][col].transform(X[col])
            
            X_scaled = trainer.scalers['churn'].transform(X)
            y_pred = trainer.models['churn'].predict(X_scaled)
            performance['churn'] = {
                'accuracy': accuracy_score(y, y_pred),
                'samples': len(df)
            }
        except:
            pass
    
    if 'house' in trainer.models:
        try:
            df = pd.read_csv('data/house_prediction_clean.csv')
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]
            valid_mask = ~y.isna()
            X = X[valid_mask]
            y = y[valid_mask]
            
            X_scaled = trainer.scalers['house'].transform(X)
            y_pred = trainer.models['house'].predict(X_scaled)
            performance['house'] = {
                'r2_score': r2_score(y, y_pred),
                'samples': len(df)
            }
        except:
            pass
    
    return jsonify(performance)

@app.route('/api/retrain', methods=['POST'])
def retrain():
    """Force retrain all models"""
    results = trainer.train_all_models(force_retrain=True)
    return jsonify({
        'status': 'success',
        'message': 'Models retrained successfully',
        'results': results
    })

if __name__ == '__main__':
    # Load existing models if available
    trainer.load_models()
    
    # Train models if not already trained
    if not trainer.models:
        logger.info("No existing models found. Training initial models...")
        trainer.train_all_models()
    
    # Start background training thread
    training_thread = threading.Thread(target=background_training, daemon=True)
    training_thread.start()
    
    logger.info("🚀 Starting Codveda Data Analysis Server...")
    logger.info("📍 Dashboard: http://localhost:5000")
    logger.info("📡 API Endpoints:")
    logger.info("   - POST /api/train - Train models")
    logger.info("   - GET /api/models/status - Model status")
    logger.info("   - GET /api/datasets - List datasets")
    logger.info("   - GET /api/performance - Model performance")
    logger.info("   - POST /api/retrain - Force retrain")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)