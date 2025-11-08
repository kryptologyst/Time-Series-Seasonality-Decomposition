#!/usr/bin/env python3
"""
Quick test script to verify the modernized time series analysis project works.
"""

import sys
import os
import logging

# Add src to path
sys.path.append('src')

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def test_basic_functionality():
    """Test basic functionality of the modernized project."""
    try:
        logger.info("Testing basic imports...")
        
        # Test data utilities
        from data_utils import SyntheticDataGenerator, load_config
        logger.info("✓ Data utilities imported successfully")
        
        # Test models
        from models import TimeSeriesDecomposer, TimeSeriesForecaster, AnomalyDetector
        logger.info("✓ Models imported successfully")
        
        # Test visualization
        from visualization import TimeSeriesVisualizer
        logger.info("✓ Visualization imported successfully")
        
        # Test configuration loading
        config = load_config("config/config.yaml")
        logger.info("✓ Configuration loaded successfully")
        
        # Test synthetic data generation
        generator = SyntheticDataGenerator(config)
        data = generator.generate_time_series(n_samples=100)
        logger.info(f"✓ Generated synthetic data: {len(data)} points")
        
        # Test decomposition
        decomposer = TimeSeriesDecomposer(config)
        decomposition = decomposer.stl_decomposition(data)
        logger.info("✓ STL decomposition completed")
        
        # Test forecasting
        forecaster = TimeSeriesForecaster(config)
        arima_result = forecaster.arima_forecast(data, steps=10)
        logger.info("✓ ARIMA forecasting completed")
        
        # Test anomaly detection
        detector = AnomalyDetector(config)
        anomalies = detector.isolation_forest_detection(data)
        logger.info("✓ Anomaly detection completed")
        
        logger.info("🎉 All basic functionality tests passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Test failed: {str(e)}")
        return False

def test_project_structure():
    """Test that all required directories and files exist."""
    required_dirs = ['src', 'config', 'tests', 'notebooks', 'data', 'models', 'results', 'logs']
    required_files = ['requirements.txt', 'README.md', '.gitignore', 'main.py']
    
    logger.info("Testing project structure...")
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            logger.info(f"✓ Directory {dir_name} exists")
        else:
            logger.error(f"❌ Directory {dir_name} missing")
            return False
    
    for file_name in required_files:
        if os.path.exists(file_name):
            logger.info(f"✓ File {file_name} exists")
        else:
            logger.error(f"❌ File {file_name} missing")
            return False
    
    logger.info("✓ Project structure is correct")
    return True

def main():
    """Run all tests."""
    logger.info("="*50)
    logger.info("TIME SERIES ANALYSIS PROJECT - QUICK TEST")
    logger.info("="*50)
    
    # Test project structure
    structure_ok = test_project_structure()
    
    # Test basic functionality
    functionality_ok = test_basic_functionality()
    
    logger.info("="*50)
    if structure_ok and functionality_ok:
        logger.info("🎉 ALL TESTS PASSED! Project is ready to use.")
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Install dependencies: pip install -r requirements.txt")
        logger.info("2. Run main analysis: python main.py")
        logger.info("3. Launch Streamlit app: streamlit run src/streamlit_app.py")
        logger.info("4. Run tests: python tests/test_components.py")
    else:
        logger.error("❌ SOME TESTS FAILED! Please check the errors above.")
        return 1
    
    logger.info("="*50)
    return 0

if __name__ == "__main__":
    sys.exit(main())
