# Backlog Risk Prediction for Core CSE Courses

A machine learning project to predict the risk of students getting backlogs in core Computer Science and Engineering (CSE) courses.

## Features

- Random Forest classification model
- Data preprocessing and feature scaling
- Model evaluation with classification metrics
- CLI interface for predictions
- Visualization of feature importance and data distribution
- Unit testing framework
- Jupyter notebook for exploratory analysis
- **Beautiful web dashboard** with interactive predictions
- REST API endpoints for integration

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## Quick Start

### Train and Evaluate Model

```bash
python -m backlog_prediction.main
```

This will:
1. Load and preprocess the training data
2. Train a Random Forest model
3. Evaluate performance on test set
4. Show sample predictions

### Make Predictions via CLI

```bash
python -m backlog_prediction.cli predict --gpa 3.5 --attendance 85 --difficulty 2 --study-hours 12
```

Output:
```
Prediction: LOW RISK
Risk Probability: 5.00%
```

### Launch Web App

```bash
python app.py
```

Open your browser to `http://localhost:5000` for an interactive prediction dashboard with a beautiful web interface.

### API Endpoints

The Flask app provides REST API endpoints:

```bash
# Health check
GET /api/health

# Make prediction
POST /predict
Content-Type: application/json

{
  "gpa": 3.5,
  "attendance": 85,
  "difficulty": 2,
  "study_hours": 12
}
```

## Data

Sample data in `data/student_data.csv` contains:
- **previous_gpa**: Student's GPA (0-4.0)
- **attendance_percentage**: Class attendance (0-100%)
- **course_difficulty**: Course difficulty level (1-5)
- **study_hours_per_week**: Weekly study hours
- **backlog_risk**: Target (0=No risk, 1=At risk)

## Running Tests

```bash
python -m pytest tests/
```

## Project Structure

```
.
├── src/backlog_prediction/
│   ├── __init__.py
│   ├── main.py              # Main script
│   ├── cli.py              # Command-line interface
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── model.py            # Model training and prediction
│   └── visualizer.py       # Visualization utilities
├── tests/
│   └── test_backlog.py     # Unit tests
├── data/
│   └── student_data.csv    # Training data
├── models/                 # Trained models (generated)
├── notebooks/
│   └── analysis.ipynb      # Data exploration notebook
├── templates/
│   └── index.html          # Flask web template
├── app.py                  # Flask web application
├── pyproject.toml          # Project configuration
├── requirements.txt        # Dependencies
└── README.md
```

## Model Performance

The Random Forest model achieves ~70% accuracy on the test set with:
- Good precision and recall for at-risk students
- Feature importance ranking by GPA, attendance, and study hours

## Future Enhancements

- Add more training data
- Try alternative models (XGBoost, Neural Networks)
- Build REST API for predictions
- Add cross-validation and hyperparameter tuning
- Create web dashboard for visualization