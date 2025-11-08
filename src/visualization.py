"""
Visualization utilities for time series analysis.

This module provides comprehensive plotting functions for time series data,
decomposition components, forecasts, and anomaly detection results.
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class TimeSeriesVisualizer:
    """Class for creating comprehensive time series visualizations."""
    
    def __init__(self, config: dict):
        """
        Initialize TimeSeriesVisualizer with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.setup_style()
    
    def setup_style(self) -> None:
        """Setup matplotlib and seaborn styles."""
        try:
            # Set matplotlib style
            plt.style.use(self.config.get('visualization', {}).get('style', 'default'))
            
            # Set figure parameters
            plt.rcParams['figure.figsize'] = self.config.get('visualization', {}).get('figure_size', [12, 8])
            plt.rcParams['figure.dpi'] = self.config.get('visualization', {}).get('dpi', 100)
            
            # Set color palette
            colors = self.config.get('visualization', {}).get('colors', {})
            self.colors = {
                'primary': colors.get('primary', '#1f77b4'),
                'secondary': colors.get('secondary', '#ff7f0e'),
                'tertiary': colors.get('tertiary', '#2ca02c')
            }
            
            logger.info("Visualization style configured")
            
        except Exception as e:
            logger.warning(f"Could not configure visualization style: {str(e)}")
            self.colors = {
                'primary': '#1f77b4',
                'secondary': '#ff7f0e',
                'tertiary': '#2ca02c'
            }
    
    def plot_time_series(
        self, 
        data: pd.Series, 
        title: str = "Time Series Plot",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot a single time series.
        
        Args:
            data: Time series data
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            plt.figure(figsize=self.config.get('visualization', {}).get('figure_size', [12, 8]))
            
            plt.plot(data.index, data.values, color=self.colors['primary'], linewidth=2)
            plt.title(title, fontsize=16, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Value', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting time series: {str(e)}")
            raise
    
    def plot_decomposition(
        self, 
        decomposition: Dict[str, pd.Series], 
        title: str = "Time Series Decomposition",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series decomposition components.
        
        Args:
            decomposition: Dictionary containing decomposition components
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            fig, axes = plt.subplots(4, 1, figsize=(12, 10))
            fig.suptitle(title, fontsize=16, fontweight='bold')
            
            # Original series
            axes[0].plot(decomposition['original'].index, decomposition['original'].values, 
                        color=self.colors['primary'], linewidth=2)
            axes[0].set_title('Original', fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # Trend component
            axes[1].plot(decomposition['trend'].index, decomposition['trend'].values, 
                        color=self.colors['secondary'], linewidth=2)
            axes[1].set_title('Trend', fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            # Seasonal component
            axes[2].plot(decomposition['seasonal'].index, decomposition['seasonal'].values, 
                        color=self.colors['tertiary'], linewidth=2)
            axes[2].set_title('Seasonal', fontweight='bold')
            axes[2].grid(True, alpha=0.3)
            
            # Residual component
            axes[3].plot(decomposition['residual'].index, decomposition['residual'].values, 
                        color='red', linewidth=1, alpha=0.7)
            axes[3].set_title('Residual', fontweight='bold')
            axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Decomposition plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting decomposition: {str(e)}")
            raise
    
    def plot_forecast(
        self, 
        original_data: pd.Series,
        forecast: pd.Series,
        confidence_interval: Optional[pd.DataFrame] = None,
        title: str = "Time Series Forecast",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series with forecast.
        
        Args:
            original_data: Original time series
            forecast: Forecasted values
            confidence_interval: Confidence interval data
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            plt.figure(figsize=(12, 8))
            
            # Plot original data
            plt.plot(original_data.index, original_data.values, 
                    color=self.colors['primary'], linewidth=2, label='Original')
            
            # Plot forecast
            plt.plot(forecast.index, forecast.values, 
                    color=self.colors['secondary'], linewidth=2, label='Forecast')
            
            # Plot confidence interval if provided
            if confidence_interval is not None:
                plt.fill_between(
                    forecast.index,
                    confidence_interval['lower'],
                    confidence_interval['upper'],
                    color=self.colors['secondary'],
                    alpha=0.3,
                    label='Confidence Interval'
                )
            
            plt.title(title, fontsize=16, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Value', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Forecast plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting forecast: {str(e)}")
            raise
    
    def plot_anomalies(
        self, 
        data: pd.Series,
        anomaly_labels: pd.Series,
        anomaly_scores: Optional[pd.Series] = None,
        title: str = "Anomaly Detection",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series with detected anomalies.
        
        Args:
            data: Original time series
            anomaly_labels: Boolean series indicating anomalies
            anomaly_scores: Anomaly scores (optional)
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            fig.suptitle(title, fontsize=16, fontweight='bold')
            
            # Main time series plot
            axes[0].plot(data.index, data.values, color=self.colors['primary'], linewidth=2)
            
            # Highlight anomalies
            anomalies = data[anomaly_labels]
            if not anomalies.empty:
                axes[0].scatter(anomalies.index, anomalies.values, 
                               color='red', s=50, alpha=0.8, label='Anomalies')
            
            axes[0].set_title('Time Series with Anomalies', fontweight='bold')
            axes[0].set_ylabel('Value')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Anomaly scores plot
            if anomaly_scores is not None:
                axes[1].plot(anomaly_scores.index, anomaly_scores.values, 
                            color='orange', linewidth=1)
                axes[1].set_title('Anomaly Scores', fontweight='bold')
                axes[1].set_xlabel('Date')
                axes[1].set_ylabel('Score')
                axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Anomaly plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting anomalies: {str(e)}")
            raise
    
    def plot_multiple_forecasts(
        self, 
        original_data: pd.Series,
        forecasts: Dict[str, pd.Series],
        title: str = "Multiple Forecast Comparison",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot multiple forecasting methods comparison.
        
        Args:
            original_data: Original time series
            forecasts: Dictionary of forecasts from different methods
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            plt.figure(figsize=(14, 8))
            
            # Plot original data
            plt.plot(original_data.index, original_data.values, 
                    color=self.colors['primary'], linewidth=2, label='Original')
            
            # Plot forecasts
            colors = ['red', 'green', 'purple', 'orange', 'brown']
            for i, (method, forecast) in enumerate(forecasts.items()):
                color = colors[i % len(colors)]
                plt.plot(forecast.index, forecast.values, 
                        color=color, linewidth=2, label=f'{method} Forecast')
            
            plt.title(title, fontsize=16, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Value', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Multiple forecasts plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting multiple forecasts: {str(e)}")
            raise


class InteractiveVisualizer:
    """Class for creating interactive Plotly visualizations."""
    
    def __init__(self, config: dict):
        """
        Initialize InteractiveVisualizer with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
    
    def create_interactive_decomposition(
        self, 
        decomposition: Dict[str, pd.Series],
        title: str = "Interactive Time Series Decomposition"
    ) -> go.Figure:
        """
        Create interactive decomposition plot.
        
        Args:
            decomposition: Dictionary containing decomposition components
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        try:
            fig = make_subplots(
                rows=4, cols=1,
                subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'),
                vertical_spacing=0.05
            )
            
            # Original series
            fig.add_trace(
                go.Scatter(
                    x=decomposition['original'].index,
                    y=decomposition['original'].values,
                    mode='lines',
                    name='Original',
                    line=dict(color='#1f77b4', width=2)
                ),
                row=1, col=1
            )
            
            # Trend component
            fig.add_trace(
                go.Scatter(
                    x=decomposition['trend'].index,
                    y=decomposition['trend'].values,
                    mode='lines',
                    name='Trend',
                    line=dict(color='#ff7f0e', width=2)
                ),
                row=2, col=1
            )
            
            # Seasonal component
            fig.add_trace(
                go.Scatter(
                    x=decomposition['seasonal'].index,
                    y=decomposition['seasonal'].values,
                    mode='lines',
                    name='Seasonal',
                    line=dict(color='#2ca02c', width=2)
                ),
                row=3, col=1
            )
            
            # Residual component
            fig.add_trace(
                go.Scatter(
                    x=decomposition['residual'].index,
                    y=decomposition['residual'].values,
                    mode='lines',
                    name='Residual',
                    line=dict(color='red', width=1)
                ),
                row=4, col=1
            )
            
            fig.update_layout(
                title=title,
                height=800,
                showlegend=False,
                template='plotly_white'
            )
            
            logger.info("Interactive decomposition plot created")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating interactive decomposition: {str(e)}")
            raise
    
    def create_interactive_forecast(
        self, 
        original_data: pd.Series,
        forecast: pd.Series,
        confidence_interval: Optional[pd.DataFrame] = None,
        title: str = "Interactive Forecast"
    ) -> go.Figure:
        """
        Create interactive forecast plot.
        
        Args:
            original_data: Original time series
            forecast: Forecasted values
            confidence_interval: Confidence interval data
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        try:
            fig = go.Figure()
            
            # Original data
            fig.add_trace(
                go.Scatter(
                    x=original_data.index,
                    y=original_data.values,
                    mode='lines',
                    name='Original',
                    line=dict(color='#1f77b4', width=2)
                )
            )
            
            # Forecast
            fig.add_trace(
                go.Scatter(
                    x=forecast.index,
                    y=forecast.values,
                    mode='lines',
                    name='Forecast',
                    line=dict(color='#ff7f0e', width=2)
                )
            )
            
            # Confidence interval
            if confidence_interval is not None:
                fig.add_trace(
                    go.Scatter(
                        x=forecast.index,
                        y=confidence_interval['upper'],
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False
                    )
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=forecast.index,
                        y=confidence_interval['lower'],
                        mode='lines',
                        line=dict(width=0),
                        fill='tonexty',
                        fillcolor='rgba(255, 127, 14, 0.3)',
                        name='Confidence Interval'
                    )
                )
            
            fig.update_layout(
                title=title,
                xaxis_title='Date',
                yaxis_title='Value',
                template='plotly_white',
                hovermode='x unified'
            )
            
            logger.info("Interactive forecast plot created")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating interactive forecast: {str(e)}")
            raise


def create_summary_dashboard(
    data: pd.Series,
    decomposition: Dict[str, pd.Series],
    forecasts: Dict[str, pd.Series],
    anomalies: Optional[Dict[str, pd.Series]] = None
) -> None:
    """
    Create a comprehensive summary dashboard.
    
    Args:
        data: Original time series
        decomposition: Decomposition results
        forecasts: Dictionary of forecasts
        anomalies: Anomaly detection results (optional)
    """
    try:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Time Series Analysis Dashboard', fontsize=20, fontweight='bold')
        
        # Original time series
        axes[0, 0].plot(data.index, data.values, color='#1f77b4', linewidth=2)
        axes[0, 0].set_title('Original Time Series', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Decomposition
        axes[0, 1].plot(decomposition['trend'].index, decomposition['trend'].values, 
                       color='#ff7f0e', linewidth=2, label='Trend')
        axes[0, 1].plot(decomposition['seasonal'].index, decomposition['seasonal'].values, 
                       color='#2ca02c', linewidth=2, label='Seasonal')
        axes[0, 1].set_title('Trend and Seasonal Components', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Forecasts comparison
        axes[1, 0].plot(data.index, data.values, color='#1f77b4', linewidth=2, label='Original')
        colors = ['red', 'green', 'purple']
        for i, (method, forecast) in enumerate(forecasts.items()):
            color = colors[i % len(colors)]
            axes[1, 0].plot(forecast.index, forecast.values, 
                           color=color, linewidth=2, label=f'{method}')
        axes[1, 0].set_title('Forecast Comparison', fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Anomalies or residuals
        if anomalies is not None:
            axes[1, 1].plot(data.index, data.values, color='#1f77b4', linewidth=2)
            anomaly_data = data[anomalies['is_anomaly']]
            if not anomaly_data.empty:
                axes[1, 1].scatter(anomaly_data.index, anomaly_data.values, 
                                 color='red', s=50, alpha=0.8, label='Anomalies')
            axes[1, 1].set_title('Anomaly Detection', fontweight='bold')
            axes[1, 1].legend()
        else:
            axes[1, 1].plot(decomposition['residual'].index, decomposition['residual'].values, 
                           color='red', linewidth=1, alpha=0.7)
            axes[1, 1].set_title('Residual Component', fontweight='bold')
        
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        logger.info("Summary dashboard created")
        
    except Exception as e:
        logger.error(f"Error creating summary dashboard: {str(e)}")
        raise
