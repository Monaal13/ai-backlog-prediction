"""Unit tests for backlog prediction."""

import unittest
import os
import sys
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from backlog_prediction.data_loader import load_data, preprocess_data, split_data, scale_features
from backlog_prediction.model import train_model, evaluate_model

class TestDataLoader(unittest.TestCase):
    """Test data loading and preprocessing."""
    
    def test_load_data(self):
        """Test loading data."""
        df = load_data('data/student_data.csv')
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)
    
    def test_preprocess_data(self):
        """Test preprocessing."""
        df = load_data('data/student_data.csv')
        df_processed = preprocess_data(df)
        self.assertNotIn('student_id', df_processed.columns)
    
    def test_split_data(self):
        """Test data splitting."""
        df = load_data('data/student_data.csv')
        df = preprocess_data(df)
        X_train, X_test, y_train, y_test = split_data(df, 'backlog_risk', test_size=0.2)
        self.assertEqual(len(X_train) + len(X_test), len(df))

class TestModel(unittest.TestCase):
    """Test model training and evaluation."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test data."""
        df = load_data('data/student_data.csv')
        df = preprocess_data(df)
        X_train, X_test, y_train, y_test = split_data(df, 'backlog_risk')
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        
        cls.X_train = X_train_scaled
        cls.X_test = X_test_scaled
        cls.y_train = y_train
        cls.y_test = y_test
    
    def test_train_model(self):
        """Test model training."""
        model = train_model(self.X_train, self.y_train)
        self.assertIsNotNone(model)
        self.assertGreater(len(model.feature_importances_), 0)
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        model = train_model(self.X_train, self.y_train)
        accuracy, report = evaluate_model(model, self.X_test, self.y_test)
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
        self.assertIn('accuracy', report)

if __name__ == '__main__':
    unittest.main()