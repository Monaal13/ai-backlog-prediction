"""Visualization module for model analysis."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc
import joblib

def plot_feature_importance(model, feature_names, filepath=None):
    """Plot feature importance."""
    importance = model.feature_importances_
    indices = sorted(range(len(importance)), key=lambda i: importance[i], reverse=True)
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importance")
    plt.bar(range(len(importance)), importance[indices])
    plt.xticks(range(len(importance)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    
    if filepath:
        plt.savefig(filepath)
    plt.show()

def plot_confusion_matrix(y_test, y_pred, filepath=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    
    if filepath:
        plt.savefig(filepath)
    plt.show()

def plot_data_distribution(df, target_col='backlog_risk', filepath=None):
    """Plot data distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    for idx, col in enumerate([c for c in df.columns if c != target_col]):
        ax = axes[idx // 2, idx % 2]
        df.groupby(target_col)[col].hist(ax=ax, alpha=0.6, label=[0, 1])
        ax.set_title(f'{col} by {target_col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
    
    plt.tight_layout()
    
    if filepath:
        plt.savefig(filepath)
    plt.show()