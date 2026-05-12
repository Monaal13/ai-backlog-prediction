"""Model training and prediction module."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import numpy as np

def train_model(X_train, y_train):
    """Train a Random Forest model."""
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the model."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    return accuracy, report

def save_model(model, filepath):
    """Save the trained model."""
    joblib.dump(model, filepath)

def load_model(filepath):
    """Load a trained model."""
    return joblib.load(filepath)

def predict_backlog_risk(model, scaler, features):
    """Predict backlog risk for new data."""
    # features should be a dict or list: [gpa, attendance, difficulty, study_hours]
    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)
    probability = model.predict_proba(features_scaled)[0][1]
    return prediction[0], probability