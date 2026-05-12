"""Command-line interface for backlog prediction."""

import argparse
import os
import joblib
from .model import load_model, predict_backlog_risk

def predict_command(args):
    """Predict backlog risk for a student."""
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'backlog_model.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'scaler.pkl')
    
    if not os.path.exists(model_path):
        print("Model not found. Train the model first using: python -m backlog_prediction.main")
        return
    
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    
    features = [args.gpa, args.attendance, args.difficulty, args.study_hours]
    risk, prob = predict_backlog_risk(model, scaler, features)
    
    risk_label = "HIGH RISK" if risk == 1 else "LOW RISK"
    print(f"\nPrediction: {risk_label}")
    print(f"Risk Probability: {prob:.2%}\n")

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description='Backlog Risk Prediction CLI')
    subparsers = parser.add_subparsers(dest='command')
    
    predict_parser = subparsers.add_parser('predict', help='Predict backlog risk')
    predict_parser.add_argument('--gpa', type=float, required=True, help='Previous GPA')
    predict_parser.add_argument('--attendance', type=float, required=True, help='Attendance percentage (0-100)')
    predict_parser.add_argument('--difficulty', type=int, required=True, help='Course difficulty (1-5)')
    predict_parser.add_argument('--study-hours', type=float, required=True, help='Study hours per week')
    predict_parser.set_defaults(func=predict_command)
    
    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()