"""
AutoML utilities for credit risk prediction
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import yaml
import joblib
import os
from datetime import datetime

# AutoML Libraries
try:
    import autosklearn.classification
    AUTOSKLEARN_AVAILABLE = True
except ImportError:
    AUTOSKLEARN_AVAILABLE = False

try:
    import flaml
    FLAML_AVAILABLE = True
except ImportError:
    FLAML_AVAILABLE = False

try:
    import h2o
    from h2o.automl import H2OAutoML
    H2O_AVAILABLE = True
except ImportError:
    H2O_AVAILABLE = False

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, log_loss, classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


class CreditRiskAutoML:
    """AutoML wrapper for credit risk prediction."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the AutoML wrapper."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_score = 0
        
    def train_autosklearn(self, X_train: pd.DataFrame, y_train: pd.Series,
                         X_val: pd.DataFrame = None, y_val: pd.Series = None) -> Dict[str, Any]:
        """Train AutoSklearn model."""
        if not AUTOSKLEARN_AVAILABLE:
            print("AutoSklearn not available. Skipping...")
            return {}
        
        print("Training AutoSklearn model...")
        
        automl = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=self.config['automl']['time_budget'],
            per_run_time_limit=self.config['automl']['time_budget'] // 10,
            memory_limit=3072,
            ensemble_size=self.config['training']['ensemble_size'],
            resampling_strategy='cv',
            resampling_strategy_arguments={'folds': self.config['training']['cross_validation']}
        )
        
        automl.fit(X_train, y_train)
        self.models['autosklearn'] = automl
        
        # Evaluate
        if X_val is not None and y_val is not None:
            y_pred = automl.predict(X_val)
            y_pred_proba = automl.predict_proba(X_val)[:, 1]
            
            metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)
            self.results['autosklearn'] = metrics
            
            if metrics['roc_auc'] > self.best_score:
                self.best_score = metrics['roc_auc']
                self.best_model = automl
            
            return metrics
        
        return {}
    
    def train_flaml(self, X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame = None, y_val: pd.Series = None) -> Dict[str, Any]:
        """Train FLAML model."""
        if not FLAML_AVAILABLE:
            print("FLAML not available. Skipping...")
            return {}
        
        print("Training FLAML model...")
        
        automl = flaml.AutoML()
        automl.fit(
            X_train, y_train,
            task="classification",
            metric=self.config['automl']['primary_metric'],
            time_budget=self.config['automl']['time_budget'],
            estimator_list=['lgbm', 'xgboost', 'rf', 'extra_tree'],
            eval_method='cv',
            split_ratio=0.8,
            n_splits=self.config['training']['cross_validation']
        )
        
        self.models['flaml'] = automl
        
        # Evaluate
        if X_val is not None and y_val is not None:
            y_pred = automl.predict(X_val)
            y_pred_proba = automl.predict_proba(X_val)[:, 1]
            
            metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)
            self.results['flaml'] = metrics
            
            if metrics['roc_auc'] > self.best_score:
                self.best_score = metrics['roc_auc']
                self.best_model = automl
            
            return metrics
        
        return {}
    
    def train_h2o(self, X_train: pd.DataFrame, y_train: pd.Series,
                 X_val: pd.DataFrame = None, y_val: pd.Series = None) -> Dict[str, Any]:
        """Train H2O AutoML model."""
        if not H2O_AVAILABLE:
            print("H2O not available. Skipping...")
            return {}
        
        print("Training H2O AutoML model...")
        
        # Initialize H2O
        h2o.init()
        
        # Prepare data
        train_data = pd.concat([X_train, y_train], axis=1)
        train_h2o = h2o.H2OFrame(train_data)
        
        target_col = y_train.name
        feature_cols = list(X_train.columns)
        
        # Set target as factor for classification
        train_h2o[target_col] = train_h2o[target_col].asfactor()
        
        # Train AutoML
        automl = H2OAutoML(
            max_runtime_secs=self.config['automl']['time_budget'],
            max_models=20,
            seed=42,
            nfolds=self.config['training']['cross_validation']
        )
        
        automl.train(x=feature_cols, y=target_col, training_frame=train_h2o)
        self.models['h2o'] = automl
        
        # Evaluate
        if X_val is not None and y_val is not None:
            val_data = pd.concat([X_val, y_val], axis=1)
            val_h2o = h2o.H2OFrame(val_data)
            val_h2o[target_col] = val_h2o[target_col].asfactor()
            
            predictions = automl.leader.predict(val_h2o)
            y_pred = predictions['predict'].as_data_frame().values.ravel()
            y_pred_proba = predictions['p1'].as_data_frame().values.ravel()
            
            metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)
            self.results['h2o'] = metrics
            
            if metrics['roc_auc'] > self.best_score:
                self.best_score = metrics['roc_auc']
                self.best_model = automl.leader
            
            return metrics
        
        return {}
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                          y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'log_loss': log_loss(y_true, y_pred_proba)
        }
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all trained models."""
        if not self.results:
            print("No models trained yet.")
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(self.results).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        
        return comparison_df
    
    def save_models(self, output_path: str) -> None:
        """Save trained models."""
        os.makedirs(output_path, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for name, model in self.models.items():
            if name != 'h2o':  # H2O models need special handling
                model_path = os.path.join(output_path, f"{name}_model_{timestamp}.pkl")
                joblib.dump(model, model_path)
                print(f"Saved {name} model to {model_path}")
        
        # Save results
        results_path = os.path.join(output_path, f"results_{timestamp}.yaml")
        with open(results_path, 'w') as file:
            yaml.dump(self.results, file)
        print(f"Saved results to {results_path}")
    
    def plot_model_comparison(self, save_path: str = None) -> None:
        """Plot model comparison."""
        if not self.results:
            print("No results to plot.")
            return
        
        comparison_df = self.compare_models()
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('AutoML Model Comparison - Credit Risk Prediction', fontsize=16)
        
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'log_loss']
        
        for i, metric in enumerate(metrics):
            ax = axes[i // 3, i % 3]
            
            if metric in comparison_df.columns:
                bars = ax.bar(comparison_df.index, comparison_df[metric])
                ax.set_title(f'{metric.upper()}')
                ax.set_ylabel(metric)
                ax.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
