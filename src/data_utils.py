"""
Data utilities for time series analysis.

This module provides functions for loading, generating, and preprocessing
time series data from various sources.
"""

import logging
import numpy as np
import pandas as pd
import yfinance as yf
from typing import List, Optional, Tuple, Union
from datetime import datetime, timedelta
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class DataLoader:
    """Class for loading time series data from various sources."""
    
    def __init__(self, config: dict):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config: Configuration dictionary containing data source settings
        """
        self.config = config
    
    def load_yfinance_data(
        self, 
        symbol: str, 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load stock data from Yahoo Finance.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            start = start_date or self.config['data']['sources']['yfinance']['start_date']
            end = end_date or self.config['data']['sources']['yfinance']['end_date']
            
            logger.info(f"Loading data for {symbol} from {start} to {end}")
            data = yf.download(symbol, start=start, end=end)
            
            if data.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            return data
            
        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {str(e)}")
            raise
    
    def resample_data(
        self, 
        data: pd.Series, 
        freq: str = 'M'
    ) -> pd.Series:
        """
        Resample time series data to specified frequency.
        
        Args:
            data: Time series data
            freq: Resampling frequency ('D', 'W', 'M', 'Q', 'Y')
            
        Returns:
            Resampled time series
        """
        if freq == 'M':
            return data.resample('M').mean()
        elif freq == 'W':
            return data.resample('W').mean()
        elif freq == 'D':
            return data.resample('D').mean()
        else:
            return data.resample(freq).mean()


class SyntheticDataGenerator:
    """Class for generating realistic synthetic time series data."""
    
    def __init__(self, config: dict):
        """
        Initialize SyntheticDataGenerator with configuration.
        
        Args:
            config: Configuration dictionary containing synthetic data settings
        """
        self.config = config
    
    def generate_time_series(
        self,
        n_samples: int = 1000,
        trend_strength: float = 0.1,
        seasonal_strength: float = 0.3,
        noise_level: float = 0.1,
        seasonal_periods: int = 12,
        start_date: Optional[str] = None
    ) -> pd.Series:
        """
        Generate synthetic time series with trend, seasonality, and noise.
        
        Args:
            n_samples: Number of data points
            trend_strength: Strength of trend component
            seasonal_strength: Strength of seasonal component
            noise_level: Level of noise
            seasonal_periods: Number of periods in seasonal cycle
            start_date: Start date for the time series
            
        Returns:
            Generated time series as pandas Series
        """
        # Use config defaults if not provided
        config = self.config['data']['synthetic']
        n_samples = n_samples or config['n_samples']
        trend_strength = trend_strength or config['trend_strength']
        seasonal_strength = seasonal_strength or config['seasonal_strength']
        noise_level = noise_level or config['noise_level']
        seasonal_periods = seasonal_periods or config['seasonal_periods']
        
        # Generate time index
        if start_date:
            start = pd.to_datetime(start_date)
        else:
            start = pd.Timestamp('2020-01-01')
        
        dates = pd.date_range(start=start, periods=n_samples, freq='D')
        
        # Generate components
        trend = np.linspace(100, 100 + trend_strength * n_samples, n_samples)
        
        # Seasonal component
        seasonal = seasonal_strength * 10 * np.sin(2 * np.pi * np.arange(n_samples) / seasonal_periods)
        
        # Add multiple seasonal components for realism
        seasonal += 0.5 * seasonal_strength * 10 * np.sin(2 * np.pi * np.arange(n_samples) / (seasonal_periods / 2))
        
        # Noise component
        noise = np.random.normal(0, noise_level * 10, n_samples)
        
        # Combine components
        values = trend + seasonal + noise
        
        # Create pandas Series
        ts = pd.Series(values, index=dates, name='synthetic_data')
        
        logger.info(f"Generated synthetic time series with {n_samples} points")
        return ts
    
    def generate_multiple_series(
        self, 
        n_series: int = 3,
        **kwargs
    ) -> List[pd.Series]:
        """
        Generate multiple synthetic time series with different characteristics.
        
        Args:
            n_series: Number of series to generate
            **kwargs: Additional arguments passed to generate_time_series
            
        Returns:
            List of generated time series
        """
        series_list = []
        
        for i in range(n_series):
            # Vary parameters for each series
            kwargs_copy = kwargs.copy()
            kwargs_copy['trend_strength'] = kwargs_copy.get('trend_strength', 0.1) * (1 + i * 0.2)
            kwargs_copy['seasonal_strength'] = kwargs_copy.get('seasonal_strength', 0.3) * (1 + i * 0.1)
            kwargs_copy['noise_level'] = kwargs_copy.get('noise_level', 0.1) * (1 + i * 0.1)
            
            ts = self.generate_time_series(**kwargs_copy)
            ts.name = f'series_{i+1}'
            series_list.append(ts)
        
        return series_list


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    import yaml
    
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logger.warning(f"Configuration file {config_path} not found, using defaults")
        return {}
    except Exception as e:
        logger.error(f"Error loading configuration: {str(e)}")
        return {}


def preprocess_data(
    data: pd.Series,
    remove_outliers: bool = True,
    fill_missing: bool = True,
    smooth: bool = False
) -> pd.Series:
    """
    Preprocess time series data.
    
    Args:
        data: Input time series
        remove_outliers: Whether to remove outliers using IQR method
        fill_missing: Whether to fill missing values
        smooth: Whether to apply smoothing
        
    Returns:
        Preprocessed time series
    """
    processed_data = data.copy()
    
    # Fill missing values
    if fill_missing and processed_data.isnull().any():
        processed_data = processed_data.fillna(method='ffill').fillna(method='bfill')
        logger.info("Filled missing values")
    
    # Remove outliers using IQR method
    if remove_outliers:
        Q1 = processed_data.quantile(0.25)
        Q3 = processed_data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_mask = (processed_data < lower_bound) | (processed_data > upper_bound)
        if outliers_mask.any():
            processed_data = processed_data[~outliers_mask]
            logger.info(f"Removed {outliers_mask.sum()} outliers")
    
    # Apply smoothing
    if smooth:
        processed_data = processed_data.rolling(window=7, center=True).mean()
        logger.info("Applied smoothing")
    
    return processed_data
