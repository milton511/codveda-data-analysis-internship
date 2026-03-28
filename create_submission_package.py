"""
Create final submission package for Codveda
"""

import os
import shutil
import zipfile
from datetime import datetime

def create_submission_package():
    """Create organized submission package"""
    
    # Create submission folder
    submission_folder = f"codveda_submission_{datetime.now().strftime('%Y%m%d')}"
    os.makedirs(submission_folder, exist_ok=True)
    
    # Files to include
    files_to_copy = [
        ('final_complete_dashboard.html', 'dashboard.html'),
        ('README_FINAL.md', 'README.md'),
        ('outputs/cleaned_iris.csv', 'data/cleaned_iris.csv'),
        ('outputs/cleaned_Stock Prices Data Set.csv', 'data/cleaned_stock.csv'),
        ('outputs/cleaned_Sentiment dataset.csv', 'data/cleaned_sentiment.csv'),
        ('outputs/cleaned_house Prediction Data Set.csv', 'data/cleaned_house.csv'),
        ('outputs/cleaned_churn-bigml-80.csv', 'data/cleaned_churn_80.csv'),
        ('outputs/cleaned_churn-bigml-20.csv', 'data/cleaned_churn_20.csv'),
        ('outputs/plots/sentiment_radar_chart.png', 'visualizations/spider_chart.png'),
        ('outputs/plots/sentiment_analysis.png', 'visualizations/sentiment_pie.png'),
        ('outputs/plots/Iris_pairplot.png', 'visualizations/iris_pairplot.png'),
    ]
    
    # Create directories
    os.makedirs(f'{submission_folder}/data', exist_ok=True)
    os.makedirs(f'{submission_folder}/visualizations', exist_ok=True)
    os.makedirs(f'{submission_folder}/src', exist_ok=True)
    
    # Copy files
    for src, dst in files_to_copy:
        if os.path.exists(src):
            shutil.copy(src, f'{submission_folder}/{dst}')
            print(f"OK Copied: {src}")
    
    # Create summary document (without Unicode)
    summary = f"""
CODVEDA DATA ANALYSIS INTERNSHIP - SUBMISSION PACKAGE
=====================================================
Intern: Milton Silas
Date: {datetime.now().strftime('%Y-%m-%d')}
Status: COMPLETED

CONTENTS:
---------
1. dashboard.html - Complete interactive dashboard
2. README.md - Project documentation
3. data/ - Cleaned datasets (6 files)
4. visualizations/ - All generated charts (7+ files)

TASKS COMPLETED:
----------------
Level 1 (Basic):
[OK] Task 1: Data Cleaning and Preprocessing
[OK] Task 2: Exploratory Data Analysis (EDA)
[OK] Task 3: Basic Data Visualization

Level 2 (Intermediate):
[OK] Task 1: Regression Analysis
[OK] Task 2: Time Series Analysis
[OK] Task 3: Clustering Analysis (K-Means)

Level 3 (Advanced):
[OK] Task 1: Predictive Modeling (Classification)
[OK] Task 2: Interactive Dashboard
[OK] Task 3: NLP - Sentiment Analysis

KEY RESULTS:
------------
* Iris Classification: 100% accuracy
* Customer Churn: 94.76% accuracy
* House Price: R2 = 88.9%
* Sentiment: 53.2% positive, 28.5% neutral, 18.3% negative

VIEW DASHBOARD:
--------------
Open dashboard.html in any web browser to view all visualizations.

GitHub Repository:
-----------------
https://github.com/milton511/codveda-data-analysis-internship
"""
    
    with open(f'{submission_folder}/SUBMISSION_INFO.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f"\nOK Submission package created: {submission_folder}/")
    
    # Create zip file
    zip_name = f"{submission_folder}.zip"
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(submission_folder):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, submission_folder)
                zipf.write(file_path, arcname)
    
    print(f"OK ZIP package created: {zip_name}")
    return submission_folder

if __name__ == "__main__":
    create_submission_package()