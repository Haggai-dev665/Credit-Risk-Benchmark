"""
Visualization utilities for credit risk prediction project
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_data_overview(df: pd.DataFrame, target_col: str, save_path: str = None) -> None:
    """Create comprehensive data overview plots."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Dataset Overview', fontsize=16)
    
    # Missing values heatmap
    sns.heatmap(df.isnull(), cbar=True, yticklabels=False, 
                cmap='viridis', ax=axes[0, 0])
    axes[0, 0].set_title('Missing Values Pattern')
    
    # Target distribution
    if target_col in df.columns:
        df[target_col].value_counts().plot(kind='bar', ax=axes[0, 1])
        axes[0, 1].set_title(f'Target Distribution: {target_col}')
        axes[0, 1].set_xlabel('Class')
        axes[0, 1].set_ylabel('Count')
    
    # Data types distribution
    dtype_counts = df.dtypes.value_counts()
    axes[1, 0].pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%')
    axes[1, 0].set_title('Data Types Distribution')
    
    # Missing values percentage
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    if len(missing_pct) > 0:
        missing_pct.head(10).plot(kind='bar', ax=axes[1, 1])
        axes[1, 1].set_title('Top 10 Features with Missing Values (%)')
        axes[1, 1].set_ylabel('Missing Percentage')
        axes[1, 1].tick_params(axis='x', rotation=45)
    else:
        axes[1, 1].text(0.5, 0.5, 'No Missing Values', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Missing Values')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Data overview plot saved to {save_path}")
    
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, target_col: str = None, 
                           top_features: int = 20, save_path: str = None) -> None:
    """Plot correlation heatmap for numerical features."""
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numerical_cols) > top_features:
        if target_col and target_col in numerical_cols:
            # Select top features based on correlation with target
            correlations = df[numerical_cols].corrwith(df[target_col]).abs()
            top_cols = correlations.nlargest(top_features).index.tolist()
        else:
            # Select first N features
            top_cols = numerical_cols[:top_features].tolist()
        
        correlation_data = df[top_cols].corr()
        title = f'Correlation Heatmap (Top {top_features} Features)'
    else:
        correlation_data = df[numerical_cols].corr()
        title = 'Correlation Heatmap (All Numerical Features)'
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_data, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation heatmap saved to {save_path}")
    
    plt.show()


def plot_feature_distributions(df: pd.DataFrame, features: List[str], 
                             target_col: str = None, save_path: str = None) -> None:
    """Plot distribution of selected features."""
    n_features = len(features)
    n_cols = min(3, n_features)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    fig.suptitle('Feature Distributions', fontsize=16)
    
    if n_rows == 1:
        axes = [axes] if n_features == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, feature in enumerate(features):
        if i < len(axes):
            if target_col and target_col in df.columns:
                # Plot distribution by target class
                for class_val in df[target_col].unique():
                    subset = df[df[target_col] == class_val][feature]
                    axes[i].hist(subset, alpha=0.7, label=f'Class {class_val}', bins=30)
                axes[i].legend()
            else:
                # Plot overall distribution
                df[feature].hist(ax=axes[i], bins=30, alpha=0.7)
            
            axes[i].set_title(f'Distribution of {feature}')
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Frequency')
            axes[i].grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature distributions plot saved to {save_path}")
    
    plt.show()


def plot_model_performance_comparison(results_df: pd.DataFrame, 
                                    metrics: List[str] = None,
                                    save_path: str = None) -> None:
    """Plot comprehensive model performance comparison."""
    if metrics is None:
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    available_metrics = [m for m in metrics if m in results_df.columns]
    
    n_metrics = len(available_metrics)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    fig.suptitle('Model Performance Comparison', fontsize=16)
    
    if n_rows == 1:
        axes = [axes] if n_metrics == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, metric in enumerate(available_metrics):
        if i < len(axes):
            bars = axes[i].bar(results_df.index, results_df[metric])
            axes[i].set_title(f'{metric.upper()}')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom')
    
    # Hide empty subplots
    for i in range(n_metrics, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")
    
    plt.show()


def create_interactive_dashboard(df: pd.DataFrame, target_col: str) -> None:
    """Create an interactive dashboard using Plotly."""
    # This would create an interactive HTML dashboard
    # For now, we'll create a few interactive plots
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if target_col in numerical_cols:
        numerical_cols = numerical_cols.drop(target_col)
    
    # Interactive correlation heatmap
    if len(numerical_cols) > 0:
        corr_matrix = df[numerical_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0
        ))
        
        fig.update_layout(
            title='Interactive Correlation Heatmap',
            xaxis_title='Features',
            yaxis_title='Features'
        )
        
        fig.show()
    
    # Interactive target distribution
    if target_col in df.columns:
        target_counts = df[target_col].value_counts()
        
        fig = go.Figure(data=[
            go.Bar(x=target_counts.index, y=target_counts.values)
        ])
        
        fig.update_layout(
            title=f'Interactive {target_col} Distribution',
            xaxis_title='Class',
            yaxis_title='Count'
        )
        
        fig.show()


def save_all_plots(df: pd.DataFrame, target_col: str, output_dir: str) -> None:
    """Save all visualization plots to specified directory."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Data overview
    plot_data_overview(df, target_col, f"{output_dir}/data_overview.png")
    
    # Correlation heatmap
    plot_correlation_heatmap(df, target_col, save_path=f"{output_dir}/correlation_heatmap.png")
    
    # Feature distributions (top 9 features)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if target_col in numerical_cols:
        numerical_cols = numerical_cols.drop(target_col)
    
    if len(numerical_cols) > 0:
        top_features = numerical_cols[:9].tolist()
        plot_feature_distributions(df, top_features, target_col, 
                                 f"{output_dir}/feature_distributions.png")
    
    print(f"All plots saved to {output_dir}/")
