"""
Data download and preprocessing utilities for Credit Risk Prediction
"""
import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import kaggle


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def download_kaggle_dataset(dataset_name: str, download_path: str) -> None:
    """Download dataset from Kaggle."""
    try:
        # Create directory if it doesn't exist
        os.makedirs(download_path, exist_ok=True)
        
        # Download dataset
        kaggle.api.dataset_download_files(
            dataset_name, 
            path=download_path, 
            unzip=True
        )
        print(f"Dataset downloaded successfully to {download_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Make sure you have Kaggle API credentials set up properly.")


def load_raw_data(data_path: str) -> pd.DataFrame:
    """Load raw data from CSV file."""
    # Try different common filenames
    possible_files = [
        "cs-training.csv",
        "credit_risk_dataset.csv", 
        "train.csv",
        "data.csv"
    ]
    
    for filename in possible_files:
        filepath = os.path.join(data_path, filename)
        if os.path.exists(filepath):
            print(f"Loading data from {filepath}")
            return pd.read_csv(filepath)
    
    # If no specific file found, try to load the first CSV file
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    if csv_files:
        filepath = os.path.join(data_path, csv_files[0])
        print(f"Loading data from {filepath}")
        return pd.read_csv(filepath)
    
    raise FileNotFoundError(f"No CSV files found in {data_path}")


def basic_data_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic data cleaning operations."""
    df_clean = df.copy()
    
    # Remove duplicate rows
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    print(f"Removed {initial_rows - len(df_clean)} duplicate rows")
    
    # Handle extreme outliers (optional, can be refined based on domain knowledge)
    numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
    
    for col in numeric_columns:
        if col != 'SeriousDlqin2yrs':  # Don't modify target variable
            Q1 = df_clean[col].quantile(0.01)
            Q99 = df_clean[col].quantile(0.99)
            df_clean[col] = df_clean[col].clip(lower=Q1, upper=Q99)
    
    return df_clean


def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Handle missing values in the dataset."""
    df_filled = df.copy()
    
    # Identify numeric and categorical columns
    numeric_columns = df_filled.select_dtypes(include=[np.number]).columns
    categorical_columns = df_filled.select_dtypes(include=['object']).columns
    
    # Handle numeric columns
    if strategy == "median":
        df_filled[numeric_columns] = df_filled[numeric_columns].fillna(
            df_filled[numeric_columns].median()
        )
    elif strategy == "mean":
        df_filled[numeric_columns] = df_filled[numeric_columns].fillna(
            df_filled[numeric_columns].mean()
        )
    
    # Handle categorical columns with mode
    for col in categorical_columns:
        mode_value = df_filled[col].mode()
        if len(mode_value) > 0:
            df_filled[col] = df_filled[col].fillna(mode_value[0])
    
    return df_filled


def split_data(df: pd.DataFrame, target_col: str, test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into training and testing sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test


def save_processed_data(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                       y_train: pd.Series, y_test: pd.Series, 
                       output_path: str) -> None:
    """Save processed data to CSV files."""
    os.makedirs(output_path, exist_ok=True)
    
    X_train.to_csv(os.path.join(output_path, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_path, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_path, "y_test.csv"), index=False)
    
    print(f"Processed data saved to {output_path}")
