"""Main module for backlog prediction."""

from .data_loader import load_data, preprocess_data, split_data, scale_features
from .model import train_model, evaluate_model, save_model, load_model, predict_backlog_risk
from .visualizer import plot_feature_importance, plot_data_distribution
import os
import joblib

def main():
    print("="*50)
    print("Backlog Risk Prediction Project")
    print("="*50)

    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'backlog_model.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'scaler.pkl')
    feature_names = ['previous_gpa', 'attendance_percentage', 'course_difficulty', 'study_hours_per_week']

    if not os.path.exists(model_path):
        print("\n[1/5] Loading data...")
        data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'student_data.csv')
        df = load_data(data_path)
        print(f"Loaded {len(df)} samples")

        print("\n[2/5] Preprocessing data...")
        df = preprocess_data(df)
        X_train, X_test, y_train, y_test = split_data(df, 'backlog_risk')
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        print(f"Train set: {len(X_train)}, Test set: {len(X_test)}")

        print("\n[3/5] Training model...")
        model = train_model(X_train_scaled, y_train)
        print("Model trained successfully")

        print("\n[4/5] Evaluating model...")
        accuracy, report = evaluate_model(model, X_test_scaled, y_test)
        print(f"Model Accuracy: {accuracy:.2%}")
        print("\nClassification Report:")
        print(report)

        print("\n[5/5] Saving model and artifacts...")
        save_model(model, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"Model saved to {model_path}")
    else:
        print("\nLoading existing model...")
        model = load_model(model_path)
        scaler = joblib.load(scaler_path)
        print("Model loaded successfully")

    print("\n" + "="*50)
    print("Sample Predictions")
    print("="*50)
    
    samples = [
        [3.5, 85, 2, 12],  # Good student
        [2.5, 60, 4, 5],   # At-risk student
        [3.0, 75, 3, 8],   # Average student
    ]
    
    labels = ["Good Student", "At-Risk Student", "Average Student"]
    
    for sample, label in zip(samples, labels):
        risk, prob = predict_backlog_risk(model, scaler, sample)
        risk_label = "HIGH RISK" if risk == 1 else "LOW RISK"
        print(f"{label}: {risk_label} (Probability: {prob:.2%})")

    print("\n" + "="*50)

if __name__ == "__main__":
    main()