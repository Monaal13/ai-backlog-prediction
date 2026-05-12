"""Data loading and preprocessing module."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(filepath):
    """Load dataset from CSV file."""
    return pd.read_csv(filepath)

def preprocess_data(df):
    """Preprocess the data: handle missing values, encode categorical, etc."""
    # Drop student_id as it's not a feature
    df = df.drop('student_id', axis=1)
    # Assume no missing values for now
    return df

def split_data(df, target_column, test_size=0.2):
    """Split data into train and test sets."""
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=42)

def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler