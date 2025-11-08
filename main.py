"""
Main time series analysis script.

This script demonstrates the complete time series analysis pipeline including
data loading, decomposition, forecasting, and anomaly detection.
"""

import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_utils import DataLoader, SyntheticDataGenerator, load_config, preprocess_data
from models import (
    TimeSeriesDecomposer, TimeSeriesForecaster, DeepLearningForecaster,
    AnomalyDetector, check_stationarity
)
from visualization import TimeSeriesVisualizer, InteractiveVisualizer, create_summary_dashboard

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/time_series_analysis.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class TimeSeriesAnalysisPipeline:
    """Main pipeline for comprehensive time series analysis."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the analysis pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.data = None
        self.decomposition = None
        self.forecasts = {}
        self.anomalies = None
        self.results = {}
        
        # Initialize components
        self.data_loader = DataLoader(self.config)
        self.synthetic_generator = SyntheticDataGenerator(self.config)
        self.decomposer = TimeSeriesDecomposer(self.config)
        self.forecaster = TimeSeriesForecaster(self.config)
        self.dl_forecaster = DeepLearningForecaster(self.config)
        self.anomaly_detector = AnomalyDetector(self.config)
        self.visualizer = TimeSeriesVisualizer(self.config)
        self.interactive_viz = InteractiveVisualizer(self.config)
        
        logger.info("Time Series Analysis Pipeline initialized")
    
    def load_data(
        self, 
        source: str = "synthetic",
        symbol: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Load time series data from various sources.
        
        Args:
            source: Data source ('synthetic', 'yfinance', 'csv')
            symbol: Stock symbol for yfinance
            start_date: Start date for data
            end_date: End date for data
            
        Returns:
            Loaded time series data
        """
        try:
            if source == "synthetic":
                logger.info("Generating synthetic time series data")
                self.data = self.synthetic_generator.generate_time_series()
                
            elif source == "yfinance":
                if not symbol:
                    symbol = "AAPL"  # Default to Apple
                
                logger.info(f"Loading stock data for {symbol}")
                df = self.data_loader.load_yfinance_data(symbol, start_date, end_date)
                self.data = self.data_loader.resample_data(df['Close'], 'M')
                
            else:
                raise ValueError(f"Unknown data source: {source}")
            
            # Preprocess data
            self.data = preprocess_data(self.data)
            
            logger.info(f"Data loaded successfully: {len(self.data)} points")
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def perform_decomposition(
        self, 
        method: str = "STL",
        seasonal_periods: Optional[int] = None
    ) -> Dict[str, pd.Series]:
        """
        Perform time series decomposition.
        
        Args:
            method: Decomposition method ('STL', 'classical_additive', 'classical_multiplicative')
            seasonal_periods: Number of seasonal periods
            
        Returns:
            Decomposition results
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Call load_data() first.")
            
            logger.info(f"Performing {method} decomposition")
            
            if method == "STL":
                self.decomposition = self.decomposer.stl_decomposition(
                    self.data, seasonal_periods
                )
            elif method == "classical_additive":
                self.decomposition = self.decomposer.classical_decomposition(
                    self.data, "additive", seasonal_periods
                )
            elif method == "classical_multiplicative":
                self.decomposition = self.decomposer.classical_decomposition(
                    self.data, "multiplicative", seasonal_periods
                )
            else:
                raise ValueError(f"Unknown decomposition method: {method}")
            
            logger.info("Decomposition completed successfully")
            return self.decomposition
            
        except Exception as e:
            logger.error(f"Error in decomposition: {str(e)}")
            raise
    
    def generate_forecasts(
        self, 
        methods: List[str] = None,
        steps: int = 30
    ) -> Dict[str, pd.Series]:
        """
        Generate forecasts using multiple methods.
        
        Args:
            methods: List of forecasting methods to use
            steps: Number of steps to forecast
            
        Returns:
            Dictionary of forecasts from different methods
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Call load_data() first.")
            
            if methods is None:
                methods = ["ARIMA", "Prophet"]
            
            logger.info(f"Generating forecasts using {methods}")
            
            for method in methods:
                try:
                    if method == "ARIMA":
                        result = self.forecaster.arima_forecast(self.data, steps)
                        self.forecasts["ARIMA"] = result["forecast"]
                        
                    elif method == "Prophet":
                        result = self.forecaster.prophet_forecast(self.data, steps)
                        self.forecasts["Prophet"] = result["forecast"]
                        
                    elif method == "LSTM":
                        logger.info("Training LSTM model...")
                        self.dl_forecaster.train_lstm(self.data)
                        lstm_forecast = self.dl_forecaster.forecast_lstm(self.data, steps)
                        self.forecasts["LSTM"] = lstm_forecast
                        
                    else:
                        logger.warning(f"Unknown forecasting method: {method}")
                        
                except Exception as e:
                    logger.error(f"Error with {method} forecasting: {str(e)}")
            
            logger.info(f"Forecasts generated for {len(self.forecasts)} methods")
            return self.forecasts
            
        except Exception as e:
            logger.error(f"Error generating forecasts: {str(e)}")
            raise
    
    def detect_anomalies(
        self, 
        method: str = "isolation_forest",
        **kwargs
    ) -> Dict[str, pd.Series]:
        """
        Detect anomalies in the time series.
        
        Args:
            method: Anomaly detection method
            **kwargs: Additional parameters for the detection method
            
        Returns:
            Anomaly detection results
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Call load_data() first.")
            
            logger.info(f"Detecting anomalies using {method}")
            
            if method == "isolation_forest":
                contamination = kwargs.get('contamination', 0.1)
                self.anomalies = self.anomaly_detector.isolation_forest_detection(
                    self.data, contamination
                )
            elif method == "statistical":
                threshold = kwargs.get('threshold', 3.0)
                self.anomalies = self.anomaly_detector.statistical_detection(
                    self.data, threshold
                )
            else:
                raise ValueError(f"Unknown anomaly detection method: {method}")
            
            logger.info("Anomaly detection completed")
            return self.anomalies
            
        except Exception as e:
            logger.error(f"Error in anomaly detection: {str(e)}")
            raise
    
    def check_data_stationarity(self) -> Dict[str, float]:
        """
        Check if the time series is stationary.
        
        Returns:
            Stationarity test results
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Call load_data() first.")
            
            logger.info("Checking stationarity")
            stationarity = check_stationarity(self.data)
            
            logger.info(f"Stationarity test: p-value={stationarity['p_value']:.4f}")
            return stationarity
            
        except Exception as e:
            logger.error(f"Error checking stationarity: {str(e)}")
            raise
    
    def create_visualizations(self, save_plots: bool = True) -> None:
        """
        Create comprehensive visualizations.
        
        Args:
            save_plots: Whether to save plots to files
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Call load_data() first.")
            
            logger.info("Creating visualizations")
            
            # Create output directory
            os.makedirs("results", exist_ok=True)
            
            # Plot original time series
            self.visualizer.plot_time_series(
                self.data,
                "Original Time Series",
                "results/original_series.png" if save_plots else None
            )
            
            # Plot decomposition if available
            if self.decomposition is not None:
                self.visualizer.plot_decomposition(
                    self.decomposition,
                    "Time Series Decomposition",
                    "results/decomposition.png" if save_plots else None
                )
            
            # Plot forecasts if available
            if self.forecasts:
                for method, forecast in self.forecasts.items():
                    self.visualizer.plot_forecast(
                        self.data,
                        forecast,
                        title=f"{method} Forecast",
                        save_path=f"results/{method.lower()}_forecast.png" if save_plots else None
                    )
                
                # Plot multiple forecasts comparison
                self.visualizer.plot_multiple_forecasts(
                    self.data,
                    self.forecasts,
                    "Multiple Forecast Comparison",
                    "results/forecast_comparison.png" if save_plots else None
                )
            
            # Plot anomalies if available
            if self.anomalies is not None:
                self.visualizer.plot_anomalies(
                    self.data,
                    self.anomalies['is_anomaly'],
                    self.anomalies.get('anomaly_scores'),
                    "Anomaly Detection Results",
                    "results/anomalies.png" if save_plots else None
                )
            
            # Create summary dashboard
            create_summary_dashboard(
                self.data,
                self.decomposition or {},
                self.forecasts,
                self.anomalies
            )
            
            logger.info("Visualizations created successfully")
            
        except Exception as e:
            logger.error(f"Error creating visualizations: {str(e)}")
            raise
    
    def run_complete_analysis(
        self,
        data_source: str = "synthetic",
        symbol: Optional[str] = None,
        decomposition_method: str = "STL",
        forecast_methods: List[str] = None,
        anomaly_method: str = "isolation_forest"
    ) -> Dict:
        """
        Run complete time series analysis pipeline.
        
        Args:
            data_source: Source of data ('synthetic', 'yfinance')
            symbol: Stock symbol for yfinance
            decomposition_method: Method for decomposition
            forecast_methods: List of forecasting methods
            anomaly_method: Method for anomaly detection
            
        Returns:
            Complete analysis results
        """
        try:
            logger.info("Starting complete time series analysis")
            
            # Load data
            self.load_data(data_source, symbol)
            
            # Check stationarity
            stationarity = self.check_data_stationarity()
            
            # Perform decomposition
            self.perform_decomposition(decomposition_method)
            
            # Generate forecasts
            if forecast_methods is None:
                forecast_methods = ["ARIMA", "Prophet"]
            self.generate_forecasts(forecast_methods)
            
            # Detect anomalies
            self.detect_anomalies(anomaly_method)
            
            # Create visualizations
            self.create_visualizations()
            
            # Compile results
            self.results = {
                'data_info': {
                    'length': len(self.data),
                    'date_range': (self.data.index[0], self.data.index[-1]),
                    'mean': self.data.mean(),
                    'std': self.data.std()
                },
                'stationarity': stationarity,
                'decomposition_method': decomposition_method,
                'forecast_methods': list(self.forecasts.keys()),
                'anomaly_method': anomaly_method,
                'anomaly_count': self.anomalies['is_anomaly'].sum() if self.anomalies else 0
            }
            
            logger.info("Complete analysis finished successfully")
            return self.results
            
        except Exception as e:
            logger.error(f"Error in complete analysis: {str(e)}")
            raise


def main():
    """Main function to run the analysis."""
    try:
        # Create logs directory
        os.makedirs("logs", exist_ok=True)
        
        # Initialize pipeline
        pipeline = TimeSeriesAnalysisPipeline()
        
        # Run complete analysis
        results = pipeline.run_complete_analysis(
            data_source="synthetic",
            decomposition_method="STL",
            forecast_methods=["ARIMA", "Prophet"],
            anomaly_method="isolation_forest"
        )
        
        # Print results summary
        print("\n" + "="*50)
        print("TIME SERIES ANALYSIS RESULTS")
        print("="*50)
        print(f"Data Points: {results['data_info']['length']}")
        print(f"Date Range: {results['data_info']['date_range'][0]} to {results['data_info']['date_range'][1]}")
        print(f"Mean Value: {results['data_info']['mean']:.2f}")
        print(f"Standard Deviation: {results['data_info']['std']:.2f}")
        print(f"Stationary: {'Yes' if results['stationarity']['is_stationary'] else 'No'}")
        print(f"Decomposition Method: {results['decomposition_method']}")
        print(f"Forecast Methods: {', '.join(results['forecast_methods'])}")
        print(f"Anomaly Detection: {results['anomaly_method']}")
        print(f"Anomalies Detected: {results['anomaly_count']}")
        print("="*50)
        
        logger.info("Analysis completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main analysis: {str(e)}")
        raise


if __name__ == "__main__":
    main()
