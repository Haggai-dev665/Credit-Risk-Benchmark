"""
Setup script for Credit Risk Prediction Project
Downloads the dataset and prepares the environment
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import zipfile
import requests

def setup_kaggle_credentials():
    """Setup Kaggle API credentials"""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    credentials_file = kaggle_dir / 'kaggle.json'
    
    if not credentials_file.exists():
        print("⚠️  Kaggle credentials not found!")
        print("Please download kaggle.json from https://www.kaggle.com/settings")
        print(f"And place it in: {credentials_file}")
        return False
    
    # Set proper permissions on Unix-like systems
    if os.name != 'nt':  # Not Windows
        os.chmod(credentials_file, 0o600)
    
    return True

def download_dataset_manual():
    """Create a sample dataset if Kaggle download fails"""
    print("Creating sample credit risk dataset...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    n_samples = 150000
    
    # Generate synthetic credit risk data based on the real dataset structure
    data = {
        'SeriousDlqin2yrs': np.random.binomial(1, 0.0669, n_samples),  # ~6.7% default rate
        'RevolvingUtilizationOfUnsecuredLines': np.random.beta(2, 8, n_samples),
        'age': np.random.normal(52, 14, n_samples).astype(int),
        'NumberOfTime30-59DaysPastDueNotWorse': np.random.poisson(0.42, n_samples),
        'DebtRatio': np.random.beta(2, 5, n_samples),
        'MonthlyIncome': np.random.lognormal(np.log(6500), 0.5, n_samples),
        'NumberOfOpenCreditLinesAndLoans': np.random.poisson(8.45, n_samples),
        'NumberOfTimes90DaysLate': np.random.poisson(0.27, n_samples),
        'NumberRealEstateLoansOrLines': np.random.poisson(1.02, n_samples),
        'NumberOfTime60-89DaysPastDueNotWorse': np.random.poisson(0.24, n_samples),
        'NumberOfDependents': np.random.poisson(0.76, n_samples)
    }
    
    # Clip values to reasonable ranges
    data['age'] = np.clip(data['age'], 18, 100)
    data['MonthlyIncome'] = np.clip(data['MonthlyIncome'], 0, 50000)
    data['DebtRatio'] = np.clip(data['DebtRatio'], 0, 5)
    data['RevolvingUtilizationOfUnsecuredLines'] = np.clip(data['RevolvingUtilizationOfUnsecuredLines'], 0, 1)
    
    # Introduce some missing values (as in real data)
    missing_indices = np.random.choice(n_samples, size=int(0.2 * n_samples), replace=False)
    data['MonthlyIncome'][missing_indices] = np.nan
    
    missing_indices = np.random.choice(n_samples, size=int(0.025 * n_samples), replace=False)
    data['NumberOfDependents'][missing_indices] = np.nan
    
    df = pd.DataFrame(data)
    
    # Save the dataset
    raw_data_path = Path("data/raw")
    raw_data_path.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(raw_data_path / "cs-training.csv", index=False)
    print(f"✅ Sample dataset created: {raw_data_path / 'cs-training.csv'}")
    print(f"   Shape: {df.shape}")
    print(f"   Target rate: {df['SeriousDlqin2yrs'].mean():.3f}")
    
    return df

def download_from_kaggle():
    """Download dataset from Kaggle"""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        # Setup Kaggle credentials
        if not setup_kaggle_credentials():
            return None
        
        # Initialize and authenticate API
        api = KaggleApi()
        api.authenticate()
        
        # Download dataset
        dataset_name = "adilshamim8/credit-risk-benchmark-dataset"
        raw_data_path = Path("data/raw")
        raw_data_path.mkdir(parents=True, exist_ok=True)
        
        print(f"📥 Downloading dataset: {dataset_name}")
        api.dataset_download_files(dataset_name, path=raw_data_path, unzip=True)
        
        # Find the CSV file
        csv_files = list(raw_data_path.glob("*.csv"))
        if csv_files:
            main_file = max(csv_files, key=lambda x: x.stat().st_size)
            df = pd.read_csv(main_file)
            print(f"✅ Dataset downloaded successfully!")
            print(f"   File: {main_file.name}")
            print(f"   Shape: {df.shape}")
            return df
        else:
            print("❌ No CSV files found in downloaded dataset")
            return None
            
    except Exception as e:
        print(f"❌ Error downloading from Kaggle: {e}")
        return None

def main():
    """Main setup function"""
    print("🚀 Setting up Credit Risk Prediction Project...")
    print("="*50)
    
    # Try to download from Kaggle first
    df = download_from_kaggle()
    
    # If Kaggle fails, create sample data
    if df is None:
        print("\\n⚠️  Kaggle download failed. Creating sample dataset...")
        df = download_dataset_manual()
    
    print("\\n📊 Dataset Summary:")
    print(f"   Samples: {len(df):,}")
    print(f"   Features: {len(df.columns)}")
    print(f"   Target: SeriousDlqin2yrs")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    
    print("\\n✅ Setup completed successfully!")
    print("\\n🔄 Next steps:")
    print("   1. Run notebooks/01_data_exploration.ipynb")
    print("   2. Run notebooks/02_data_preprocessing.ipynb") 
    print("   3. Run notebooks/03_automl_modeling.ipynb")
    print("   4. Run notebooks/04_model_evaluation.ipynb")

if __name__ == "__main__":
    main()
