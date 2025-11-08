# Time Series Seasonality Decomposition

A comprehensive time series analysis toolkit featuring decomposition, forecasting, anomaly detection, and interactive visualization capabilities.

## Features

- **Multiple Data Sources**: Synthetic data generation, Yahoo Finance integration, CSV upload support
- **Advanced Decomposition**: STL and classical seasonal decomposition methods
- **State-of-the-Art Forecasting**: ARIMA, Prophet, and LSTM-based forecasting
- **Anomaly Detection**: Isolation Forest and statistical methods
- **Interactive Visualization**: Streamlit web interface with Plotly charts
- **Comprehensive Testing**: Unit tests for all components
- **Modern Architecture**: Type hints, logging, configuration management

## Project Structure

```
├── src/                    # Source code modules
│   ├── data_utils.py       # Data loading and generation utilities
│   ├── models.py           # Time series analysis models
│   ├── visualization.py    # Plotting and visualization functions
│   └── streamlit_app.py    # Streamlit web interface
├── config/                 # Configuration files
│   └── config.yaml         # Main configuration
├── tests/                  # Unit tests
│   └── test_components.py  # Test cases
├── notebooks/              # Jupyter notebooks (optional)
├── data/                   # Data storage directory
├── models/                 # Saved model artifacts
├── results/                # Analysis results and plots
├── logs/                   # Log files
├── main.py                 # Main analysis script
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore rules
└── README.md              # This file
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Time-Series-Seasonality-Decomposition.git
   cd Time-Series-Seasonality-Decomposition
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Command Line Interface

Run the complete analysis pipeline:

```bash
python main.py
```

This will:
- Generate synthetic time series data
- Perform STL decomposition
- Generate ARIMA and Prophet forecasts
- Detect anomalies using Isolation Forest
- Create comprehensive visualizations

### Streamlit Web Interface

Launch the interactive web dashboard:

```bash
streamlit run src/streamlit_app.py
```

The web interface provides:
- Data source selection (synthetic, Yahoo Finance, CSV upload)
- Interactive parameter tuning
- Real-time visualization updates
- Comprehensive analysis results

### Programmatic Usage

```python
from src.data_utils import SyntheticDataGenerator, load_config
from src.models import TimeSeriesDecomposer, TimeSeriesForecaster
from src.visualization import TimeSeriesVisualizer

# Load configuration
config = load_config("config/config.yaml")

# Generate synthetic data
generator = SyntheticDataGenerator(config)
data = generator.generate_time_series()

# Perform decomposition
decomposer = TimeSeriesDecomposer(config)
decomposition = decomposer.stl_decomposition(data)

# Generate forecasts
forecaster = TimeSeriesForecaster(config)
arima_result = forecaster.arima_forecast(data, steps=30)
prophet_result = forecaster.prophet_forecast(data, steps=30)

# Create visualizations
visualizer = TimeSeriesVisualizer(config)
visualizer.plot_decomposition(decomposition)
visualizer.plot_forecast(data, arima_result["forecast"])
```

## Configuration

The project uses YAML configuration files for easy customization. Key settings include:

### Data Sources
```yaml
data:
  sources:
    yfinance:
      symbols: ["AAPL", "GOOGL", "MSFT", "TSLA"]
      start_date: "2018-01-01"
      end_date: "2023-12-31"
  
  synthetic:
    n_samples: 1000
    trend_strength: 0.1
    seasonal_strength: 0.3
    noise_level: 0.1
```

### Model Parameters
```yaml
models:
  stl:
    seasonal_periods: 13
    robust: true
  
  arima:
    auto_arima: true
  
  prophet:
    yearly_seasonality: true
    weekly_seasonality: true
    seasonality_mode: "multiplicative"
```

## Available Methods

### Time Series Decomposition
- **STL Decomposition**: Robust seasonal-trend decomposition
- **Classical Decomposition**: Additive and multiplicative models

### Forecasting Methods
- **ARIMA**: Auto-ARIMA with automatic parameter selection
- **Prophet**: Facebook's forecasting tool with seasonality handling
- **LSTM**: Deep learning approach with PyTorch

### Anomaly Detection
- **Isolation Forest**: Unsupervised anomaly detection
- **Statistical Methods**: Z-score based outlier detection

## Testing

Run the comprehensive test suite:

```bash
python -m pytest tests/ -v
```

Or run specific test modules:

```bash
python tests/test_components.py
```

## Examples

### Stock Data Analysis

```python
from src.data_utils import DataLoader

# Load Apple stock data
loader = DataLoader(config)
df = loader.load_yfinance_data("AAPL", "2020-01-01", "2023-01-01")
monthly_data = loader.resample_data(df['Close'], 'M')

# Analyze the data
decomposition = decomposer.stl_decomposition(monthly_data)
forecasts = forecaster.arima_forecast(monthly_data, steps=12)
```

### Custom Data Analysis

```python
import pandas as pd

# Load your own data
data = pd.read_csv("your_data.csv", index_col=0, parse_dates=True)

# Preprocess
from src.data_utils import preprocess_data
clean_data = preprocess_data(data, remove_outliers=True)

# Analyze
decomposition = decomposer.stl_decomposition(clean_data)
```

## Output and Results

The analysis generates:

- **Plots**: High-quality visualizations saved to `results/` directory
- **Logs**: Detailed analysis logs in `logs/` directory
- **Models**: Trained model artifacts in `models/` directory
- **Data**: Processed datasets in `data/` directory

## Dependencies

### Core Libraries
- `numpy>=1.24.0`: Numerical computing
- `pandas>=2.0.0`: Data manipulation
- `scipy>=1.10.0`: Scientific computing

### Time Series Analysis
- `statsmodels>=0.14.0`: Statistical models
- `pmdarima>=2.0.0`: Auto-ARIMA
- `prophet>=1.1.0`: Facebook Prophet
- `tslearn>=0.6.0`: Time series machine learning
- `darts>=0.24.0`: Forecasting library
- `sktime>=0.21.0`: Scikit-learn for time series

### Deep Learning
- `torch>=2.0.0`: PyTorch framework
- `transformers>=4.30.0`: Transformer models

### Visualization
- `matplotlib>=3.7.0`: Static plotting
- `seaborn>=0.12.0`: Statistical visualization
- `plotly>=5.15.0`: Interactive plotting

### Web Interface
- `streamlit>=1.25.0`: Web application framework

## Performance Considerations

- **LSTM Training**: Can be computationally intensive; adjust epochs and batch size in config
- **Large Datasets**: Consider data sampling for initial exploration
- **Memory Usage**: Monitor memory usage with large time series (>10k points)

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed and virtual environment is activated
2. **Memory Issues**: Reduce batch size for LSTM training or use smaller datasets
3. **Prophet Installation**: May require additional system dependencies on some platforms

### Getting Help

- Check the logs in `logs/` directory for detailed error messages
- Run tests to verify installation: `python tests/test_components.py`
- Ensure Python version >= 3.10

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Run tests: `python -m pytest tests/`
5. Commit changes: `git commit -m "Add feature"`
6. Push to branch: `git push origin feature-name`
7. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with modern Python libraries and best practices
- Inspired by comprehensive time series analysis methodologies
- Uses state-of-the-art forecasting and anomaly detection techniques
# Time-Series-Seasonality-Decomposition
