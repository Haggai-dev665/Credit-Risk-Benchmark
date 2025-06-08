"""
Feature engineering utilities for credit risk prediction
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineering pipeline for credit risk prediction."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize feature engineer with configuration."""
        self.config = config or {}
        self.scalers = {}
        self.encoders = {}
        self.feature_selectors = {}
        self.engineered_features = []
        
    def create_interaction_features(self, df: pd.DataFrame, 
                                   top_n: int = 5) -> pd.DataFrame:
        """Create interaction features between top correlated features."""
        df_new = df.copy()
        numerical_cols = df_new.select_dtypes(include=[np.number]).columns
        
        # Remove target column if present
        target_col = self.config.get('dataset', {}).get('target_column')
        if target_col and target_col in numerical_cols:
            numerical_cols = numerical_cols.drop(target_col)
        
        if len(numerical_cols) < 2:
            return df_new
        
        # Get top correlated features with target (if available)
        if target_col and target_col in df.columns:
            correlations = df[numerical_cols].corrwith(df[target_col]).abs()
            top_features = correlations.nlargest(top_n).index.tolist()
        else:
            # Use first N features
            top_features = numerical_cols[:top_n].tolist()
        
        print(f"Creating interaction features from: {top_features}")
        
        # Create pairwise interactions
        for i in range(len(top_features)):
            for j in range(i+1, len(top_features)):
                feat1, feat2 = top_features[i], top_features[j]
                
                # Multiplication interaction
                interaction_name = f'{feat1}_x_{feat2}'
                df_new[interaction_name] = df_new[feat1] * df_new[feat2]
                self.engineered_features.append(interaction_name)
                
                # Division interaction (avoid division by zero)
                ratio_name = f'{feat1}_div_{feat2}'
                df_new[ratio_name] = df_new[feat1] / (df_new[feat2] + 1e-8)
                self.engineered_features.append(ratio_name)
                
                # Difference
                diff_name = f'{feat1}_minus_{feat2}'
                df_new[diff_name] = df_new[feat1] - df_new[feat2]
                self.engineered_features.append(diff_name)
        
        print(f"Created {len(self.engineered_features)} interaction features")
        return df_new
    
    def create_polynomial_features(self, df: pd.DataFrame, 
                                 features: List[str], degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for specified columns."""
        df_new = df.copy()
        
        for feature in features:
            if feature in df_new.columns:
                for d in range(2, degree + 1):
                    poly_name = f'{feature}_pow_{d}'
                    df_new[poly_name] = df_new[feature] ** d
                    self.engineered_features.append(poly_name)
        
        return df_new
    
    def create_binned_features(self, df: pd.DataFrame, 
                              features: List[str], n_bins: int = 5) -> pd.DataFrame:
        """Create binned categorical features from numerical ones."""
        df_new = df.copy()
        
        for feature in features:
            if feature in df_new.columns:
                binned_name = f'{feature}_binned'
                df_new[binned_name] = pd.cut(df_new[feature], bins=n_bins, 
                                           labels=False, duplicates='drop')
                self.engineered_features.append(binned_name)
        
        return df_new
    
    def create_statistical_features(self, df: pd.DataFrame, 
                                  window_features: List[str]) -> pd.DataFrame:
        """Create rolling statistical features."""
        df_new = df.copy()
        
        for feature in window_features:
            if feature in df_new.columns:
                # Rolling mean (using expanding window since we don't have time series)
                df_new[f'{feature}_expanding_mean'] = df_new[feature].expanding().mean()
                
                # Rolling std
                df_new[f'{feature}_expanding_std'] = df_new[feature].expanding().std()
                
                # Rank features
                df_new[f'{feature}_rank'] = df_new[feature].rank()
                
                self.engineered_features.extend([
                    f'{feature}_expanding_mean',
                    f'{feature}_expanding_std', 
                    f'{feature}_rank'
                ])
        
        return df_new
    
    def encode_categorical_features(self, df: pd.DataFrame, 
                                  method: str = 'label') -> pd.DataFrame:
        """Encode categorical features."""
        df_new = df.copy()
        categorical_cols = df_new.select_dtypes(include=['object']).columns
        
        if len(categorical_cols) == 0:
            return df_new
        
        print(f"Encoding {len(categorical_cols)} categorical features using {method}")
        
        if method == 'label':
            for col in categorical_cols:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df_new[col] = self.encoders[col].fit_transform(df_new[col].astype(str))
                else:
                    df_new[col] = self.encoders[col].transform(df_new[col].astype(str))
        
        elif method == 'onehot':
            df_new = pd.get_dummies(df_new, columns=categorical_cols, prefix=categorical_cols)
        
        return df_new
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, 
                       method: str = 'mutual_info', k: int = 50) -> pd.DataFrame:
        """Select top k features using specified method."""
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=min(k, X.shape[1]))
        elif method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        elif method == 'rfe':
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            selector = RFE(estimator=estimator, n_features_to_select=min(k, X.shape[1]))
        else:
            print(f"Unknown selection method: {method}")
            return X
        
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        print(f"Selected {len(selected_features)} features using {method}")
        
        self.feature_selectors[method] = selector
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame = None,
                      method: str = 'standard') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Scale features using specified method."""
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            print(f"Unknown scaling method: {method}")
            return X_train, X_test
        
        # Fit on training data
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        self.scalers[method] = scaler
        
        # Transform test data if provided
        if X_test is not None:
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled, None
    
    def create_risk_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific risk indicators for credit risk."""
        df_new = df.copy()
        
        # This function creates credit-specific features
        # Customize based on your dataset's columns
        numerical_cols = df_new.select_dtypes(include=[np.number]).columns
        
        # Example risk indicators (adjust column names as needed)
        if 'age' in df_new.columns:
            # Age risk groups
            df_new['age_risk_group'] = pd.cut(df_new['age'], 
                                            bins=[0, 25, 35, 50, 100], 
                                            labels=['young', 'adult', 'middle', 'senior'])
            self.engineered_features.append('age_risk_group')
        
        # Debt-to-income ratios (if relevant columns exist)
        debt_cols = [col for col in numerical_cols if 'debt' in col.lower()]
        income_cols = [col for col in numerical_cols if 'income' in col.lower()]
        
        if debt_cols and income_cols:
            for debt_col in debt_cols:
                for income_col in income_cols:
                    ratio_name = f'{debt_col}_to_{income_col}_ratio'
                    df_new[ratio_name] = df_new[debt_col] / (df_new[income_col] + 1e-8)
                    self.engineered_features.append(ratio_name)
        
        # Credit utilization (if relevant columns exist)
        balance_cols = [col for col in numerical_cols if 'balance' in col.lower()]
        limit_cols = [col for col in numerical_cols if 'limit' in col.lower()]
        
        if balance_cols and limit_cols:
            for balance_col in balance_cols:
                for limit_col in limit_cols:
                    util_name = f'{balance_col}_to_{limit_col}_utilization'
                    df_new[util_name] = df_new[balance_col] / (df_new[limit_col] + 1e-8)
                    self.engineered_features.append(util_name)
        
        return df_new
    
    def full_feature_engineering_pipeline(self, df: pd.DataFrame, 
                                        target_col: str = None) -> pd.DataFrame:
        """Run complete feature engineering pipeline."""
        print("🔧 Running feature engineering pipeline...")
        
        df_processed = df.copy()
        
        # 1. Create domain-specific risk indicators
        df_processed = self.create_risk_indicators(df_processed)
        
        # 2. Create interaction features
        df_processed = self.create_interaction_features(df_processed, top_n=5)
        
        # 3. Create polynomial features for top numerical features
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
        if target_col and target_col in numerical_cols:
            numerical_cols = numerical_cols.drop(target_col)
        
        if len(numerical_cols) > 0:
            top_numerical = numerical_cols[:3].tolist()  # Top 3 for polynomial
            df_processed = self.create_polynomial_features(df_processed, top_numerical, degree=2)
        
        # 4. Create binned features
        if len(numerical_cols) > 0:
            binning_features = numerical_cols[:5].tolist()  # Top 5 for binning
            df_processed = self.create_binned_features(df_processed, binning_features, n_bins=5)
        
        # 5. Encode categorical features
        df_processed = self.encode_categorical_features(df_processed, method='label')
        
        print(f"✅ Feature engineering completed!")
        print(f"   Original features: {df.shape[1]}")
        print(f"   Final features: {df_processed.shape[1]}")
        print(f"   New features created: {len(self.engineered_features)}")
        
        return df_processed
    
    def get_feature_importance_summary(self) -> Dict[str, Any]:
        """Get summary of feature engineering process."""
        return {
            'engineered_features': self.engineered_features,
            'encoders': list(self.encoders.keys()),
            'scalers': list(self.scalers.keys()),
            'feature_selectors': list(self.feature_selectors.keys()),
            'total_new_features': len(self.engineered_features)
        }
