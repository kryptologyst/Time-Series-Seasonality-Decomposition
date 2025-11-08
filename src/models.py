"""
Time series analysis models and forecasting methods.

This module provides implementations of various time series analysis techniques
including decomposition, forecasting, and anomaly detection.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import warnings

# Time series libraries
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import pmdarima as pm
from prophet import Prophet

# Deep learning
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Anomaly detection
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Suppress warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class TimeSeriesDecomposer:
    """Class for time series decomposition using various methods."""
    
    def __init__(self, config: dict):
        """
        Initialize TimeSeriesDecomposer with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
    
    def stl_decomposition(
        self, 
        data: pd.Series, 
        seasonal_periods: Optional[int] = None
    ) -> Dict[str, pd.Series]:
        """
        Perform STL decomposition on time series data.
        
        Args:
            data: Input time series
            seasonal_periods: Number of seasonal periods
            
        Returns:
            Dictionary containing trend, seasonal, and residual components
        """
        try:
            seasonal_periods = seasonal_periods or self.config['models']['stl']['seasonal_periods']
            
            # Ensure data has no missing values
            data_clean = data.dropna()
            
            stl = STL(data_clean, seasonal=seasonal_periods, robust=True)
            result = stl.fit()
            
            decomposition = {
                'original': data_clean,
                'trend': result.trend,
                'seasonal': result.seasonal,
                'residual': result.resid
            }
            
            logger.info("STL decomposition completed successfully")
            return decomposition
            
        except Exception as e:
            logger.error(f"Error in STL decomposition: {str(e)}")
            raise
    
    def classical_decomposition(
        self, 
        data: pd.Series, 
        model: str = 'additive',
        period: Optional[int] = None
    ) -> Dict[str, pd.Series]:
        """
        Perform classical seasonal decomposition.
        
        Args:
            data: Input time series
            model: Decomposition model ('additive' or 'multiplicative')
            period: Seasonal period
            
        Returns:
            Dictionary containing trend, seasonal, and residual components
        """
        try:
            period = period or 12  # Default monthly seasonality
            
            decomposition = seasonal_decompose(
                data.dropna(), 
                model=model, 
                period=period
            )
            
            result = {
                'original': data.dropna(),
                'trend': decomposition.trend,
                'seasonal': decomposition.seasonal,
                'residual': decomposition.resid
            }
            
            logger.info(f"Classical {model} decomposition completed")
            return result
            
        except Exception as e:
            logger.error(f"Error in classical decomposition: {str(e)}")
            raise


class TimeSeriesForecaster:
    """Class for time series forecasting using various methods."""
    
    def __init__(self, config: dict):
        """
        Initialize TimeSeriesForecaster with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.models = {}
    
    def arima_forecast(
        self, 
        data: pd.Series, 
        steps: int = 30,
        order: Optional[Tuple[int, int, int]] = None,
        seasonal_order: Optional[Tuple[int, int, int, int]] = None
    ) -> Dict[str, pd.Series]:
        """
        Perform ARIMA forecasting.
        
        Args:
            data: Input time series
            steps: Number of steps to forecast
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal ARIMA order (P, D, Q, s)
            
        Returns:
            Dictionary containing forecast and confidence intervals
        """
        try:
            # Auto ARIMA if order not specified
            if order is None or self.config['models']['arima']['auto_arima']:
                logger.info("Using auto ARIMA to find optimal parameters")
                model = pm.auto_arima(
                    data.dropna(),
                    seasonal=True,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore'
                )
                order = model.order
                seasonal_order = model.seasonal_order
            
            # Manual ARIMA
            else:
                order = order or tuple(self.config['models']['arima']['order'])
                seasonal_order = seasonal_order or tuple(self.config['models']['arima']['seasonal_order'])
                
                model = ARIMA(data.dropna(), order=order, seasonal_order=seasonal_order)
                model = model.fit()
            
            # Generate forecast
            forecast_result = model.predict(n_periods=steps, return_conf_int=True)
            
            # Create forecast series
            last_date = data.dropna().index[-1]
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=steps,
                freq=data.index.freq or 'D'
            )
            
            forecast = pd.Series(forecast_result[0], index=forecast_dates)
            conf_int = pd.DataFrame(
                forecast_result[1], 
                index=forecast_dates,
                columns=['lower', 'upper']
            )
            
            result = {
                'forecast': forecast,
                'confidence_interval': conf_int,
                'model': model
            }
            
            logger.info(f"ARIMA forecast completed for {steps} steps")
            return result
            
        except Exception as e:
            logger.error(f"Error in ARIMA forecasting: {str(e)}")
            raise
    
    def prophet_forecast(
        self, 
        data: pd.Series, 
        steps: int = 30
    ) -> Dict[str, pd.Series]:
        """
        Perform Prophet forecasting.
        
        Args:
            data: Input time series
            steps: Number of steps to forecast
            
        Returns:
            Dictionary containing forecast and confidence intervals
        """
        try:
            # Prepare data for Prophet
            df = pd.DataFrame({
                'ds': data.dropna().index,
                'y': data.dropna().values
            })
            
            # Configure Prophet model
            prophet_config = self.config['models']['prophet']
            model = Prophet(
                yearly_seasonality=prophet_config['yearly_seasonality'],
                weekly_seasonality=prophet_config['weekly_seasonality'],
                daily_seasonality=prophet_config['daily_seasonality'],
                seasonality_mode=prophet_config['seasonality_mode']
            )
            
            # Fit model
            model.fit(df)
            
            # Create future dataframe
            future = model.make_future_dataframe(periods=steps)
            
            # Generate forecast
            forecast_df = model.predict(future)
            
            # Extract forecast components
            forecast = forecast_df['yhat'].iloc[-steps:]
            forecast.index = pd.date_range(
                start=data.dropna().index[-1] + pd.Timedelta(days=1),
                periods=steps,
                freq=data.index.freq or 'D'
            )
            
            # Confidence intervals
            conf_int = pd.DataFrame({
                'lower': forecast_df['yhat_lower'].iloc[-steps:],
                'upper': forecast_df['yhat_upper'].iloc[-steps:]
            }, index=forecast.index)
            
            result = {
                'forecast': forecast,
                'confidence_interval': conf_int,
                'model': model,
                'components': {
                    'trend': forecast_df['trend'].iloc[-steps:],
                    'seasonal': forecast_df['seasonal'].iloc[-steps:]
                }
            }
            
            logger.info(f"Prophet forecast completed for {steps} steps")
            return result
            
        except Exception as e:
            logger.error(f"Error in Prophet forecasting: {str(e)}")
            raise


class LSTMForecaster(nn.Module):
    """LSTM-based time series forecaster."""
    
    def __init__(self, input_size: int = 1, hidden_size: int = 50, 
                 num_layers: int = 2, dropout: float = 0.2):
        """
        Initialize LSTM forecaster.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(LSTMForecaster, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """Forward pass through LSTM."""
        lstm_out, _ = self.lstm(x)
        # Take the last output
        last_output = lstm_out[:, -1, :]
        output = self.fc(self.dropout(last_output))
        return output


class DeepLearningForecaster:
    """Class for deep learning-based time series forecasting."""
    
    def __init__(self, config: dict):
        """
        Initialize DeepLearningForecaster with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
    
    def prepare_data(
        self, 
        data: pd.Series, 
        sequence_length: int = 60
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare data for LSTM training.
        
        Args:
            data: Input time series
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (X, y) tensors
        """
        # Clean data
        data_clean = data.dropna().values
        
        # Normalize data
        data_scaled = self.scaler.fit_transform(data_clean.reshape(-1, 1)).flatten()
        
        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(data_scaled)):
            X.append(data_scaled[i-sequence_length:i])
            y.append(data_scaled[i])
        
        return torch.FloatTensor(X).unsqueeze(-1), torch.FloatTensor(y)
    
    def train_lstm(
        self, 
        data: pd.Series, 
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001
    ) -> None:
        """
        Train LSTM model.
        
        Args:
            data: Training time series
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        try:
            lstm_config = self.config['models']['lstm']
            sequence_length = lstm_config['sequence_length']
            
            # Prepare data
            X, y = self.prepare_data(data, sequence_length)
            
            # Create data loader
            dataset = TensorDataset(X, y)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Initialize model
            self.model = LSTMForecaster(
                input_size=1,
                hidden_size=lstm_config['hidden_size'],
                num_layers=lstm_config['num_layers'],
                dropout=lstm_config['dropout']
            )
            
            # Loss and optimizer
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
            
            # Training loop
            self.model.train()
            for epoch in range(epochs):
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                if epoch % 20 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {total_loss/len(dataloader):.4f}")
            
            logger.info("LSTM training completed")
            
        except Exception as e:
            logger.error(f"Error in LSTM training: {str(e)}")
            raise
    
    def forecast_lstm(self, data: pd.Series, steps: int = 30) -> pd.Series:
        """
        Generate forecasts using trained LSTM model.
        
        Args:
            data: Input time series
            steps: Number of steps to forecast
            
        Returns:
            Forecast series
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_lstm first.")
        
        self.model.eval()
        
        # Get last sequence
        sequence_length = self.config['models']['lstm']['sequence_length']
        data_scaled = self.scaler.transform(data.dropna().values.reshape(-1, 1)).flatten()
        last_sequence = data_scaled[-sequence_length:]
        
        forecasts = []
        current_sequence = last_sequence.copy()
        
        with torch.no_grad():
            for _ in range(steps):
                # Prepare input
                input_tensor = torch.FloatTensor(current_sequence).unsqueeze(0).unsqueeze(-1)
                
                # Predict next value
                prediction = self.model(input_tensor)
                forecast_value = prediction.item()
                
                forecasts.append(forecast_value)
                
                # Update sequence
                current_sequence = np.append(current_sequence[1:], forecast_value)
        
        # Inverse transform
        forecasts_scaled = self.scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()
        
        # Create forecast series
        last_date = data.dropna().index[-1]
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=steps,
            freq=data.index.freq or 'D'
        )
        
        forecast = pd.Series(forecasts_scaled, index=forecast_dates)
        
        logger.info(f"LSTM forecast completed for {steps} steps")
        return forecast


class AnomalyDetector:
    """Class for time series anomaly detection."""
    
    def __init__(self, config: dict):
        """
        Initialize AnomalyDetector with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.models = {}
    
    def isolation_forest_detection(
        self, 
        data: pd.Series, 
        contamination: float = 0.1
    ) -> Dict[str, pd.Series]:
        """
        Detect anomalies using Isolation Forest.
        
        Args:
            data: Input time series
            contamination: Expected proportion of anomalies
            
        Returns:
            Dictionary containing anomaly scores and labels
        """
        try:
            # Prepare features (rolling statistics)
            features = pd.DataFrame({
                'value': data.dropna(),
                'rolling_mean': data.dropna().rolling(window=7).mean(),
                'rolling_std': data.dropna().rolling(window=7).std(),
                'rolling_max': data.dropna().rolling(window=7).max(),
                'rolling_min': data.dropna().rolling(window=7).min()
            }).dropna()
            
            # Fit Isolation Forest
            model = IsolationForest(contamination=contamination, random_state=42)
            anomaly_labels = model.fit_predict(features)
            anomaly_scores = model.score_samples(features)
            
            # Create results
            result = {
                'anomaly_labels': pd.Series(anomaly_labels, index=features.index),
                'anomaly_scores': pd.Series(anomaly_scores, index=features.index),
                'is_anomaly': pd.Series(anomaly_labels == -1, index=features.index)
            }
            
            logger.info(f"Isolation Forest detected {result['is_anomaly'].sum()} anomalies")
            return result
            
        except Exception as e:
            logger.error(f"Error in Isolation Forest detection: {str(e)}")
            raise
    
    def statistical_detection(
        self, 
        data: pd.Series, 
        threshold: float = 3.0
    ) -> Dict[str, pd.Series]:
        """
        Detect anomalies using statistical methods (Z-score).
        
        Args:
            data: Input time series
            threshold: Z-score threshold for anomaly detection
            
        Returns:
            Dictionary containing anomaly information
        """
        try:
            data_clean = data.dropna()
            
            # Calculate rolling statistics
            rolling_mean = data_clean.rolling(window=30).mean()
            rolling_std = data_clean.rolling(window=30).std()
            
            # Calculate Z-scores
            z_scores = (data_clean - rolling_mean) / rolling_std
            
            # Detect anomalies
            is_anomaly = np.abs(z_scores) > threshold
            
            result = {
                'z_scores': z_scores,
                'is_anomaly': is_anomaly,
                'rolling_mean': rolling_mean,
                'rolling_std': rolling_std
            }
            
            logger.info(f"Statistical method detected {is_anomaly.sum()} anomalies")
            return result
            
        except Exception as e:
            logger.error(f"Error in statistical anomaly detection: {str(e)}")
            raise


def check_stationarity(data: pd.Series) -> Dict[str, float]:
    """
    Check stationarity of time series using Augmented Dickey-Fuller test.
    
    Args:
        data: Input time series
        
    Returns:
        Dictionary containing test statistics
    """
    try:
        result = adfuller(data.dropna())
        
        stationarity_info = {
            'adf_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
        
        logger.info(f"ADF test: statistic={result[0]:.4f}, p-value={result[1]:.4f}")
        return stationarity_info
        
    except Exception as e:
        logger.error(f"Error in stationarity test: {str(e)}")
        raise
