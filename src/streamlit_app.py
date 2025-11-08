"""
Streamlit web interface for time series analysis.

This module provides a comprehensive web interface for exploring time series
data, performing decomposition, forecasting, and anomaly detection.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from datetime import datetime, timedelta
import logging
import sys
import os

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_utils import DataLoader, SyntheticDataGenerator, load_config, preprocess_data
from models import (
    TimeSeriesDecomposer, TimeSeriesForecaster, DeepLearningForecaster, 
    AnomalyDetector, check_stationarity
)
from visualization import TimeSeriesVisualizer, InteractiveVisualizer, create_summary_dashboard

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

def load_configuration():
    """Load configuration from YAML file."""
    try:
        config = load_config("config/config.yaml")
        return config
    except Exception as e:
        st.error(f"Error loading configuration: {str(e)}")
        return {}

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Time Series Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Load configuration
    config = load_configuration()
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Data source selection
    data_source = st.sidebar.selectbox(
        "Select Data Source",
        ["Synthetic Data", "Yahoo Finance", "Upload CSV"]
    )
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'decomposition' not in st.session_state:
        st.session_state.decomposition = None
    if 'forecasts' not in st.session_state:
        st.session_state.forecasts = {}
    if 'anomalies' not in st.session_state:
        st.session_state.anomalies = None
    
    # Data loading section
    st.header("📊 Data Loading")
    
    if data_source == "Synthetic Data":
        col1, col2 = st.columns(2)
        
        with col1:
            n_samples = st.number_input("Number of Samples", min_value=100, max_value=5000, value=1000)
            trend_strength = st.slider("Trend Strength", 0.0, 1.0, 0.1)
            seasonal_strength = st.slider("Seasonal Strength", 0.0, 1.0, 0.3)
        
        with col2:
            noise_level = st.slider("Noise Level", 0.0, 1.0, 0.1)
            seasonal_periods = st.number_input("Seasonal Periods", min_value=2, max_value=365, value=12)
            start_date = st.date_input("Start Date", value=datetime(2020, 1, 1))
        
        if st.button("Generate Synthetic Data"):
            with st.spinner("Generating synthetic time series..."):
                try:
                    generator = SyntheticDataGenerator(config)
                    data = generator.generate_time_series(
                        n_samples=n_samples,
                        trend_strength=trend_strength,
                        seasonal_strength=seasonal_strength,
                        noise_level=noise_level,
                        seasonal_periods=seasonal_periods,
                        start_date=start_date.strftime('%Y-%m-%d')
                    )
                    st.session_state.data = data
                    st.success("Synthetic data generated successfully!")
                except Exception as e:
                    st.error(f"Error generating data: {str(e)}")
    
    elif data_source == "Yahoo Finance":
        col1, col2 = st.columns(2)
        
        with col1:
            symbol = st.selectbox(
                "Stock Symbol",
                ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "META", "NVDA"]
            )
            start_date = st.date_input("Start Date", value=datetime(2020, 1, 1))
        
        with col2:
            end_date = st.date_input("End Date", value=datetime.now())
            resample_freq = st.selectbox("Resample Frequency", ["D", "W", "M"])
        
        if st.button("Load Stock Data"):
            with st.spinner("Loading stock data..."):
                try:
                    loader = DataLoader(config)
                    df = loader.load_yfinance_data(symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                    data = loader.resample_data(df['Close'], resample_freq)
                    st.session_state.data = data
                    st.success(f"Stock data for {symbol} loaded successfully!")
                except Exception as e:
                    st.error(f"Error loading stock data: {str(e)}")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                # Column selection
                col1, col2 = st.columns(2)
                
                with col1:
                    date_col = st.selectbox("Select Date Column", df.columns)
                    value_col = st.selectbox("Select Value Column", df.columns)
                
                with col2:
                    if st.button("Process Uploaded Data"):
                        try:
                            df[date_col] = pd.to_datetime(df[date_col])
                            data = df.set_index(date_col)[value_col].sort_index()
                            st.session_state.data = data
                            st.success("Data uploaded and processed successfully!")
                        except Exception as e:
                            st.error(f"Error processing data: {str(e)}")
            except Exception as e:
                st.error(f"Error reading CSV file: {str(e)}")
    
    # Display loaded data
    if st.session_state.data is not None:
        st.subheader("📈 Loaded Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Data Points", len(st.session_state.data))
        
        with col2:
            st.metric("Date Range", f"{st.session_state.data.index[0].strftime('%Y-%m-%d')} to {st.session_state.data.index[-1].strftime('%Y-%m-%d')}")
        
        with col3:
            st.metric("Mean Value", f"{st.session_state.data.mean():.2f}")
        
        # Plot loaded data
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=st.session_state.data.index,
            y=st.session_state.data.values,
            mode='lines',
            name='Time Series',
            line=dict(color='#1f77b4', width=2)
        ))
        
        fig.update_layout(
            title="Loaded Time Series Data",
            xaxis_title="Date",
            yaxis_title="Value",
            template="plotly_white",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Data preprocessing options
        st.subheader("🔧 Data Preprocessing")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            remove_outliers = st.checkbox("Remove Outliers", value=True)
        
        with col2:
            fill_missing = st.checkbox("Fill Missing Values", value=True)
        
        with col3:
            smooth_data = st.checkbox("Apply Smoothing", value=False)
        
        if st.button("Apply Preprocessing"):
            with st.spinner("Preprocessing data..."):
                try:
                    processed_data = preprocess_data(
                        st.session_state.data,
                        remove_outliers=remove_outliers,
                        fill_missing=fill_missing,
                        smooth=smooth_data
                    )
                    st.session_state.data = processed_data
                    st.success("Data preprocessing completed!")
                except Exception as e:
                    st.error(f"Error in preprocessing: {str(e)}")
    
    # Analysis section
    if st.session_state.data is not None:
        st.header("🔍 Time Series Analysis")
        
        # Create tabs for different analyses
        tab1, tab2, tab3, tab4 = st.tabs(["Decomposition", "Forecasting", "Anomaly Detection", "Summary"])
        
        with tab1:
            st.subheader("📊 Time Series Decomposition")
            
            col1, col2 = st.columns(2)
            
            with col1:
                decomposition_method = st.selectbox(
                    "Decomposition Method",
                    ["STL", "Classical Additive", "Classical Multiplicative"]
                )
            
            with col2:
                seasonal_periods = st.number_input("Seasonal Periods", min_value=2, max_value=365, value=12)
            
            if st.button("Perform Decomposition"):
                with st.spinner("Performing decomposition..."):
                    try:
                        decomposer = TimeSeriesDecomposer(config)
                        
                        if decomposition_method == "STL":
                            decomposition = decomposer.stl_decomposition(
                                st.session_state.data, seasonal_periods
                            )
                        else:
                            model = "additive" if "Additive" in decomposition_method else "multiplicative"
                            decomposition = decomposer.classical_decomposition(
                                st.session_state.data, model, seasonal_periods
                            )
                        
                        st.session_state.decomposition = decomposition
                        st.success("Decomposition completed!")
                    except Exception as e:
                        st.error(f"Error in decomposition: {str(e)}")
            
            # Display decomposition results
            if st.session_state.decomposition is not None:
                # Create interactive decomposition plot
                visualizer = InteractiveVisualizer(config)
                fig = visualizer.create_interactive_decomposition(
                    st.session_state.decomposition,
                    f"{decomposition_method} Decomposition"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Component statistics
                st.subheader("Component Statistics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Trend Mean", f"{st.session_state.decomposition['trend'].mean():.2f}")
                
                with col2:
                    st.metric("Seasonal Std", f"{st.session_state.decomposition['seasonal'].std():.2f}")
                
                with col3:
                    st.metric("Residual Std", f"{st.session_state.decomposition['residual'].std():.2f}")
                
                with col4:
                    st.metric("Signal-to-Noise", f"{st.session_state.decomposition['trend'].std() / st.session_state.decomposition['residual'].std():.2f}")
        
        with tab2:
            st.subheader("🔮 Forecasting")
            
            col1, col2 = st.columns(2)
            
            with col1:
                forecast_steps = st.number_input("Forecast Steps", min_value=1, max_value=365, value=30)
                forecast_methods = st.multiselect(
                    "Select Forecasting Methods",
                    ["ARIMA", "Prophet", "LSTM"],
                    default=["ARIMA", "Prophet"]
                )
            
            with col2:
                if "LSTM" in forecast_methods:
                    lstm_epochs = st.number_input("LSTM Epochs", min_value=10, max_value=500, value=100)
                    lstm_batch_size = st.number_input("LSTM Batch Size", min_value=8, max_value=128, value=32)
            
            if st.button("Generate Forecasts"):
                with st.spinner("Generating forecasts..."):
                    try:
                        forecaster = TimeSeriesForecaster(config)
                        forecasts = {}
                        
                        if "ARIMA" in forecast_methods:
                            arima_result = forecaster.arima_forecast(st.session_state.data, forecast_steps)
                            forecasts["ARIMA"] = arima_result["forecast"]
                        
                        if "Prophet" in forecast_methods:
                            prophet_result = forecaster.prophet_forecast(st.session_state.data, forecast_steps)
                            forecasts["Prophet"] = prophet_result["forecast"]
                        
                        if "LSTM" in forecast_methods:
                            dl_forecaster = DeepLearningForecaster(config)
                            dl_forecaster.train_lstm(st.session_state.data, epochs=lstm_epochs, batch_size=lstm_batch_size)
                            lstm_forecast = dl_forecaster.forecast_lstm(st.session_state.data, forecast_steps)
                            forecasts["LSTM"] = lstm_forecast
                        
                        st.session_state.forecasts = forecasts
                        st.success(f"Forecasts generated for {len(forecasts)} methods!")
                    except Exception as e:
                        st.error(f"Error in forecasting: {str(e)}")
            
            # Display forecasts
            if st.session_state.forecasts:
                # Create forecast comparison plot
                fig = go.Figure()
                
                # Original data
                fig.add_trace(go.Scatter(
                    x=st.session_state.data.index,
                    y=st.session_state.data.values,
                    mode='lines',
                    name='Original',
                    line=dict(color='#1f77b4', width=2)
                ))
                
                # Forecasts
                colors = ['red', 'green', 'purple', 'orange']
                for i, (method, forecast) in enumerate(st.session_state.forecasts.items()):
                    fig.add_trace(go.Scatter(
                        x=forecast.index,
                        y=forecast.values,
                        mode='lines',
                        name=f'{method} Forecast',
                        line=dict(color=colors[i % len(colors)], width=2)
                    ))
                
                fig.update_layout(
                    title="Forecast Comparison",
                    xaxis_title="Date",
                    yaxis_title="Value",
                    template="plotly_white",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Forecast metrics
                st.subheader("Forecast Metrics")
                
                for method, forecast in st.session_state.forecasts.items():
                    with st.expander(f"{method} Forecast Details"):
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Mean Forecast", f"{forecast.mean():.2f}")
                        
                        with col2:
                            st.metric("Forecast Std", f"{forecast.std():.2f}")
                        
                        with col3:
                            st.metric("Trend Direction", "↗️" if forecast.iloc[-1] > forecast.iloc[0] else "↘️")
        
        with tab3:
            st.subheader("🚨 Anomaly Detection")
            
            col1, col2 = st.columns(2)
            
            with col1:
                anomaly_method = st.selectbox(
                    "Anomaly Detection Method",
                    ["Isolation Forest", "Statistical (Z-score)"]
                )
            
            with col2:
                if anomaly_method == "Statistical (Z-score)":
                    z_threshold = st.slider("Z-score Threshold", 1.0, 5.0, 3.0)
                else:
                    contamination = st.slider("Contamination Rate", 0.01, 0.5, 0.1)
            
            if st.button("Detect Anomalies"):
                with st.spinner("Detecting anomalies..."):
                    try:
                        detector = AnomalyDetector(config)
                        
                        if anomaly_method == "Isolation Forest":
                            anomaly_result = detector.isolation_forest_detection(
                                st.session_state.data, contamination
                            )
                        else:
                            anomaly_result = detector.statistical_detection(
                                st.session_state.data, z_threshold
                            )
                        
                        st.session_state.anomalies = anomaly_result
                        st.success("Anomaly detection completed!")
                    except Exception as e:
                        st.error(f"Error in anomaly detection: {str(e)}")
            
            # Display anomaly results
            if st.session_state.anomalies is not None:
                # Create anomaly plot
                fig = go.Figure()
                
                # Original data
                fig.add_trace(go.Scatter(
                    x=st.session_state.data.index,
                    y=st.session_state.data.values,
                    mode='lines',
                    name='Time Series',
                    line=dict(color='#1f77b4', width=2)
                ))
                
                # Anomalies
                anomalies = st.session_state.data[st.session_state.anomalies['is_anomaly']]
                if not anomalies.empty:
                    fig.add_trace(go.Scatter(
                        x=anomalies.index,
                        y=anomalies.values,
                        mode='markers',
                        name='Anomalies',
                        marker=dict(color='red', size=8, symbol='x')
                    ))
                
                fig.update_layout(
                    title="Anomaly Detection Results",
                    xaxis_title="Date",
                    yaxis_title="Value",
                    template="plotly_white",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Anomaly statistics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Anomalies", st.session_state.anomalies['is_anomaly'].sum())
                
                with col2:
                    anomaly_rate = st.session_state.anomalies['is_anomaly'].mean() * 100
                    st.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")
                
                with col3:
                    if 'anomaly_scores' in st.session_state.anomalies:
                        st.metric("Mean Anomaly Score", f"{st.session_state.anomalies['anomaly_scores'].mean():.3f}")
        
        with tab4:
            st.subheader("📋 Analysis Summary")
            
            if st.session_state.decomposition is not None or st.session_state.forecasts or st.session_state.anomalies is not None:
                # Create summary dashboard
                try:
                    create_summary_dashboard(
                        st.session_state.data,
                        st.session_state.decomposition or {},
                        st.session_state.forecasts,
                        st.session_state.anomalies
                    )
                except Exception as e:
                    st.error(f"Error creating summary dashboard: {str(e)}")
            
            # Stationarity test
            if st.button("Check Stationarity"):
                with st.spinner("Checking stationarity..."):
                    try:
                        stationarity = check_stationarity(st.session_state.data)
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("ADF Statistic", f"{stationarity['adf_statistic']:.4f}")
                        
                        with col2:
                            st.metric("P-value", f"{stationarity['p_value']:.4f}")
                        
                        with col3:
                            status = "Stationary" if stationarity['is_stationary'] else "Non-stationary"
                            st.metric("Status", status)
                        
                        if not stationarity['is_stationary']:
                            st.warning("⚠️ The time series is non-stationary. Consider differencing or detrending.")
                        else:
                            st.success("✅ The time series is stationary.")
                            
                    except Exception as e:
                        st.error(f"Error checking stationarity: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("Built with Streamlit | Time Series Analysis Dashboard")

if __name__ == "__main__":
    main()
