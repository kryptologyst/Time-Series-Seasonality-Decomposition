"""
Unit tests for time series analysis components.

This module contains comprehensive tests for all major components
of the time series analysis pipeline.
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import tempfile
import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_utils import DataLoader, SyntheticDataGenerator, preprocess_data
from models import (
    TimeSeriesDecomposer, TimeSeriesForecaster, DeepLearningForecaster,
    AnomalyDetector, check_stationarity
)


class TestSyntheticDataGenerator(unittest.TestCase):
    """Test cases for SyntheticDataGenerator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'data': {
                'synthetic': {
                    'n_samples': 100,
                    'trend_strength': 0.1,
                    'seasonal_strength': 0.3,
                    'noise_level': 0.1,
                    'seasonal_periods': 12
                }
            }
        }
        self.generator = SyntheticDataGenerator(self.config)
    
    def test_generate_time_series(self):
        """Test time series generation."""
        ts = self.generator.generate_time_series()
        
        # Check basic properties
        self.assertIsInstance(ts, pd.Series)
        self.assertEqual(len(ts), 100)
        self.assertIsInstance(ts.index, pd.DatetimeIndex)
        
        # Check for reasonable values
        self.assertGreater(ts.min(), 0)
        self.assertLess(ts.max(), 200)
    
    def test_generate_multiple_series(self):
        """Test multiple series generation."""
        series_list = self.generator.generate_multiple_series(n_series=3)
        
        self.assertEqual(len(series_list), 3)
        for i, ts in enumerate(series_list):
            self.assertIsInstance(ts, pd.Series)
            self.assertEqual(ts.name, f'series_{i+1}')


class TestDataLoader(unittest.TestCase):
    """Test cases for DataLoader."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'data': {
                'sources': {
                    'yfinance': {
                        'start_date': '2020-01-01',
                        'end_date': '2021-01-01'
                    }
                }
            }
        }
        self.loader = DataLoader(self.config)
    
    def test_resample_data(self):
        """Test data resampling."""
        # Create test data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        data = pd.Series(np.random.randn(100), index=dates)
        
        # Test monthly resampling
        monthly = self.loader.resample_data(data, 'M')
        self.assertLess(len(monthly), len(data))
        self.assertIsInstance(monthly.index, pd.DatetimeIndex)


class TestTimeSeriesDecomposer(unittest.TestCase):
    """Test cases for TimeSeriesDecomposer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'models': {
                'stl': {
                    'seasonal_periods': 12
                }
            }
        }
        self.decomposer = TimeSeriesDecomposer(self.config)
        
        # Create test data with known components
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        trend = np.linspace(100, 200, 100)
        seasonal = 10 * np.sin(2 * np.pi * np.arange(100) / 12)
        noise = np.random.normal(0, 5, 100)
        self.test_data = pd.Series(trend + seasonal + noise, index=dates)
    
    def test_stl_decomposition(self):
        """Test STL decomposition."""
        decomposition = self.decomposer.stl_decomposition(self.test_data)
        
        # Check structure
        self.assertIn('original', decomposition)
        self.assertIn('trend', decomposition)
        self.assertIn('seasonal', decomposition)
        self.assertIn('residual', decomposition)
        
        # Check data types
        for key, value in decomposition.items():
            self.assertIsInstance(value, pd.Series)
    
    def test_classical_decomposition(self):
        """Test classical decomposition."""
        decomposition = self.decomposer.classical_decomposition(self.test_data)
        
        # Check structure
        self.assertIn('original', decomposition)
        self.assertIn('trend', decomposition)
        self.assertIn('seasonal', decomposition)
        self.assertIn('residual', decomposition)


class TestTimeSeriesForecaster(unittest.TestCase):
    """Test cases for TimeSeriesForecaster."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'models': {
                'arima': {
                    'order': [1, 1, 1],
                    'seasonal_order': [1, 1, 1, 12],
                    'auto_arima': True
                },
                'prophet': {
                    'yearly_seasonality': True,
                    'weekly_seasonality': False,
                    'daily_seasonality': False,
                    'seasonality_mode': 'additive'
                }
            }
        }
        self.forecaster = TimeSeriesForecaster(self.config)
        
        # Create test data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        trend = np.linspace(100, 200, 100)
        seasonal = 10 * np.sin(2 * np.pi * np.arange(100) / 12)
        noise = np.random.normal(0, 5, 100)
        self.test_data = pd.Series(trend + seasonal + noise, index=dates)
    
    def test_arima_forecast(self):
        """Test ARIMA forecasting."""
        result = self.forecaster.arima_forecast(self.test_data, steps=10)
        
        # Check structure
        self.assertIn('forecast', result)
        self.assertIsInstance(result['forecast'], pd.Series)
        self.assertEqual(len(result['forecast']), 10)
    
    def test_prophet_forecast(self):
        """Test Prophet forecasting."""
        result = self.forecaster.prophet_forecast(self.test_data, steps=10)
        
        # Check structure
        self.assertIn('forecast', result)
        self.assertIsInstance(result['forecast'], pd.Series)
        self.assertEqual(len(result['forecast']), 10)


class TestAnomalyDetector(unittest.TestCase):
    """Test cases for AnomalyDetector."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {}
        self.detector = AnomalyDetector(self.config)
        
        # Create test data with known anomalies
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        normal_data = np.random.normal(100, 10, 100)
        
        # Add some anomalies
        normal_data[20] = 200  # Outlier
        normal_data[50] = 50   # Outlier
        
        self.test_data = pd.Series(normal_data, index=dates)
    
    def test_isolation_forest_detection(self):
        """Test Isolation Forest anomaly detection."""
        result = self.detector.isolation_forest_detection(self.test_data)
        
        # Check structure
        self.assertIn('anomaly_labels', result)
        self.assertIn('anomaly_scores', result)
        self.assertIn('is_anomaly', result)
        
        # Check data types
        self.assertIsInstance(result['is_anomaly'], pd.Series)
        self.assertTrue(result['is_anomaly'].dtype == bool)
    
    def test_statistical_detection(self):
        """Test statistical anomaly detection."""
        result = self.detector.statistical_detection(self.test_data)
        
        # Check structure
        self.assertIn('z_scores', result)
        self.assertIn('is_anomaly', result)
        self.assertIn('rolling_mean', result)
        self.assertIn('rolling_std', result)


class TestStationarityCheck(unittest.TestCase):
    """Test cases for stationarity checking."""
    
    def test_stationary_data(self):
        """Test with stationary data."""
        # Create stationary data (white noise)
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        stationary_data = pd.Series(np.random.normal(0, 1, 100), index=dates)
        
        result = check_stationarity(stationary_data)
        
        # Check structure
        self.assertIn('adf_statistic', result)
        self.assertIn('p_value', result)
        self.assertIn('is_stationary', result)
    
    def test_non_stationary_data(self):
        """Test with non-stationary data."""
        # Create non-stationary data (with trend)
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        trend = np.linspace(0, 100, 100)
        noise = np.random.normal(0, 1, 100)
        non_stationary_data = pd.Series(trend + noise, index=dates)
        
        result = check_stationarity(non_stationary_data)
        
        # Check structure
        self.assertIn('adf_statistic', result)
        self.assertIn('p_value', result)
        self.assertIn('is_stationary', result)


class TestDataPreprocessing(unittest.TestCase):
    """Test cases for data preprocessing functions."""
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        # Create test data with missing values and outliers
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        data = pd.Series(np.random.normal(100, 10, 100), index=dates)
        
        # Add missing values
        data.iloc[10:15] = np.nan
        
        # Add outliers
        data.iloc[50] = 300
        data.iloc[75] = -100
        
        # Preprocess data
        processed = preprocess_data(data, remove_outliers=True, fill_missing=True)
        
        # Check that missing values are filled
        self.assertFalse(processed.isnull().any())
        
        # Check that outliers are removed
        self.assertLess(len(processed), len(data))


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'data': {
                'synthetic': {
                    'n_samples': 100,
                    'trend_strength': 0.1,
                    'seasonal_strength': 0.3,
                    'noise_level': 0.1,
                    'seasonal_periods': 12
                }
            },
            'models': {
                'stl': {'seasonal_periods': 12},
                'arima': {'auto_arima': True},
                'prophet': {'yearly_seasonality': True}
            }
        }
    
    def test_complete_pipeline(self):
        """Test the complete analysis pipeline."""
        # Generate data
        generator = SyntheticDataGenerator(self.config)
        data = generator.generate_time_series()
        
        # Preprocess data
        data = preprocess_data(data)
        
        # Decompose
        decomposer = TimeSeriesDecomposer(self.config)
        decomposition = decomposer.stl_decomposition(data)
        
        # Forecast
        forecaster = TimeSeriesForecaster(self.config)
        arima_result = forecaster.arima_forecast(data, steps=10)
        
        # Detect anomalies
        detector = AnomalyDetector(self.config)
        anomalies = detector.isolation_forest_detection(data)
        
        # Check stationarity
        stationarity = check_stationarity(data)
        
        # Verify all components work together
        self.assertIsInstance(data, pd.Series)
        self.assertIsInstance(decomposition, dict)
        self.assertIsInstance(arima_result, dict)
        self.assertIsInstance(anomalies, dict)
        self.assertIsInstance(stationarity, dict)


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestSyntheticDataGenerator,
        TestDataLoader,
        TestTimeSeriesDecomposer,
        TestTimeSeriesForecaster,
        TestAnomalyDetector,
        TestStationarityCheck,
        TestDataPreprocessing,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)
