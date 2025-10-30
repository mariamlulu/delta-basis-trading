# Delta Basis Trading System

A comprehensive, reproducible delta-neutral spot ↔ perpetual-futures basis mean-reversion trading system for cryptocurrency pairs (BTC/USDT and ETH/USDT) using Binance and Bybit exchanges.

## 🎯 Overview

This system implements a sophisticated statistical arbitrage strategy that exploits temporary price discrepancies between spot and perpetual futures markets while maintaining market-neutral exposure. The strategy uses z-score based signals to identify mean-reversion opportunities in the basis spread, providing a complete framework from data collection to performance analysis.

### Key Features

- **🔄 Delta-Neutral Strategy**: Maintains market-neutral exposure through simultaneous spot-perp positions
- **📊 Multi-Exchange Data**: Collects and validates data from Binance and Bybit
- **⚡ Real-Time Processing**: Efficient data processing with statistical indicators
- **🎯 Signal Generation**: Z-score based entry/exit signals with risk management
- **💰 Realistic Simulation**: Comprehensive backtesting with fees, slippage, and funding
- **📈 Performance Analysis**: Detailed metrics, visualizations, and PDF reports
- **🔧 Configurable**: Fully parameterized system via YAML configuration
- **📝 Reproducible**: Complete documentation and version control

## 🏗️ Project Structure

```
delta_basis_project/
├── 📁 data/
│   ├── raw/           # Raw OHLCV and funding rate data (Parquet)
│   ├── processed/     # Basis spreads, z-scores, signals (Parquet)
│   └── results/       # Backtest results and exports (CSV/JSON)
├── 📁 src/            # Source code modules
│   ├── config.py      # Configuration management
│   ├── data/          # Data collection and exchange connectors
│   ├── processing/    # Data processing and statistical analysis
│   ├── signals/       # Signal generation and position management
│   ├── backtest/      # Backtesting engine and portfolio management
│   └── reporting/     # Performance analysis and report generation
├── 📁 notebooks/      # Jupyter analysis notebooks
│   ├── 01_complete_strategy_analysis.ipynb
│   └── 02_exploratory_data_analysis.ipynb
├── 📁 figs/          # Generated visualizations and plots
├── 📄 requirements.txt # Python dependencies
├── 📄 src/config.yaml # Strategy configuration parameters
└── 📄 README.md       # This comprehensive guide
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+ 
- Git
- 4GB+ RAM (for data processing)
- Internet connection (for data collection)

### Installation

1. **Clone and Setup**:
```bash
git clone <repository-url>
cd delta_basis_project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

2. **Verify Installation**:
```bash
python -c "import sys; sys.path.append('src'); from config import Config; print('✅ Installation successful!')"
```

## ⚙️ Configuration

The system is fully configurable via `src/config.yaml`. Key parameters:

### Strategy Parameters
```yaml
strategy:
  lookback_hours: 336      # 14-day rolling window for z-score
  z_entry: 2.0            # Entry threshold (±2 standard deviations)
  z_exit: 0.5             # Exit threshold (±0.5 standard deviations)
  z_stop: 4.0             # Stop-loss threshold (±4 standard deviations)
  max_hold_hours: 336     # Maximum position holding period
  notional_fraction: 0.5  # Position size (50% of NAV per trade)
  perp_leverage: 3        # Leverage for perpetual futures
```

### Market Configuration
```yaml
general:
  assets: ["BTC/USDT", "ETH/USDT"]
  exchanges: ["binance", "bybit"]
  timeframe: "1h"
  history_days: 180
```

### Cost Parameters
```yaml
fees:
  maker: 0.0002          # 0.02% maker fee
  taker: 0.0005          # 0.05% taker fee
  slippage_pct: 0.0005   # 0.05% slippage per side
```

## 📊 Usage

### Method 1: Complete Analysis (Recommended)

Run the comprehensive Jupyter notebook for interactive analysis:

```bash
jupyter lab notebooks/01_complete_strategy_analysis.ipynb
```

This notebook provides:
- ✅ Complete workflow demonstration
- 📊 Interactive visualizations
- 📈 Real-time performance metrics
- 🔍 Detailed explanations

### Method 2: Command Line Interface

```bash
# Complete pipeline (data → processing → backtesting → reporting)
python src/main.py --mode all

# Individual steps
python src/main.py --mode collect    # Data collection
python src/main.py --mode process    # Data processing
python src/main.py --mode backtest   # Strategy backtesting
python src/main.py --mode report     # Generate reports
```

### Method 3: Python API

```python
from src.config import Config
from src.backtest.backtest_engine import BacktestEngine
from src.reporting.performance_analyzer import PerformanceAnalyzer

# Load configuration
config = Config('src/config.yaml')

# Run backtest
engine = BacktestEngine(config)
results = engine.run_backtest(processed_data, funding_data)

# Analyze performance
analyzer = PerformanceAnalyzer()
metrics = analyzer.calculate_metrics(results)
```

## 📈 Strategy Logic

### Signal Generation

1. **Basis Calculation**: `basis_spread = perp_price - spot_price`
2. **Z-Score Computation**: `z_score = (basis_spread - rolling_mean) / rolling_std`
3. **Signal Rules**:
   - **Entry**: `|z_score| > 2.0` → Open delta-neutral position
   - **Exit**: `|z_score| < 0.5` → Close position (mean reversion)
   - **Stop**: `|z_score| > 4.0` → Emergency exit (risk management)
   - **Time**: Close after 336 hours (14 days maximum hold)

### Position Management

- **Long Basis**: Buy spot + Sell perpetual (expect basis to decrease)
- **Short Basis**: Sell spot + Buy perpetual (expect basis to increase)
- **Leverage**: 1x spot, 3x perpetual futures
- **Size**: 50% of NAV per position
- **Risk**: No overlapping positions per asset

## 📊 Output Files

### Data Exports
| File | Description | Format |
|------|-------------|---------|
| `trades_YYYYMMDD_HHMMSS.csv` | Trade-by-trade execution details | CSV |
| `positions_YYYYMMDD_HHMMSS.csv` | Position lifecycle and P&L | CSV |
| `equity_curve_YYYYMMDD_HHMMSS.csv` | Portfolio NAV over time | CSV |
| `results_summary_YYYYMMDD_HHMMSS.json` | Key performance metrics | JSON |

### Visualizations
| File | Description |
|------|-------------|
| `equity_curve.png` | Portfolio performance and drawdown |
| `basis_evolution.png` | Basis spread and z-score evolution |
| `trade_distribution.png` | Trade statistics and P&L distribution |
| `performance_dashboard.png` | Comprehensive performance overview |

### Reports
| File | Description |
|------|-------------|
| `strategy_report_YYYYMMDD_HHMMSS.pdf` | Professional LaTeX-compiled report |
| `export_manifest_YYYYMMDD_HHMMSS.json` | File inventory and metadata |

## 📊 Performance Metrics

The system calculates 25+ comprehensive metrics:

### Return Metrics
- Total Return, Annualized Return, Excess Return
- Monthly returns, Best/Worst month performance

### Risk Metrics  
- Volatility, Downside volatility, Maximum drawdown
- Value at Risk (VaR), Conditional VaR (CVaR)

### Risk-Adjusted Metrics
- Sharpe Ratio, Sortino Ratio, Calmar Ratio, Omega Ratio

### Trading Metrics
- Win Rate, Profit Factor, Average trade duration
- Trade distribution, Position statistics

## 🔧 Advanced Configuration

### Custom Strategy Parameters

```python
# Modify strategy parameters programmatically
config = Config('src/config.yaml')
config.strategy.z_entry = 1.5      # More aggressive entry
config.strategy.z_exit = 0.3       # Tighter exit
config.strategy.notional_fraction = 0.3  # Smaller position size
```

### Multi-Asset Analysis

```yaml
# Add more trading pairs
general:
  assets: ["BTC/USDT", "ETH/USDT", "BNB/USDT", "ADA/USDT"]
```

### Exchange Configuration

```yaml
# Add more exchanges (requires implementing connector)
general:
  exchanges: ["binance", "bybit", "okx"]
```

## 🛠️ Development

### Adding New Exchanges

1. Create connector in `src/data/`:
```python
class NewExchangeConnector(ExchangeConnector):
    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        # Implement exchange-specific logic
        pass
```

2. Register in `src/data/data_collector.py`

### Custom Indicators

1. Add to `src/processing/statistical_indicators.py`:
```python
def calculate_custom_indicator(self, data, params):
    # Implement custom technical indicator
    pass
```

### Strategy Modifications

1. Modify signal logic in `src/signals/threshold_strategy.py`
2. Update position management in `src/signals/position_manager.py`

## 🐛 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **Import Errors** | Ensure `src/` is in Python path: `sys.path.append('src')` |
| **API Rate Limits** | Reduce collection frequency or add delays |
| **Memory Issues** | Process data in smaller chunks, increase system RAM |
| **Missing Data** | Check exchange connectivity and symbol availability |
| **LaTeX Errors** | Install LaTeX distribution (TeX Live, MiKTeX) |

### Debug Mode

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Data Validation

```python
from src.processing.data_validator import DataValidator
validator = DataValidator()
results = validator.validate_processed_data(processed_data)
print(validator.generate_validation_report(results))
```

## 📚 Documentation

### Jupyter Notebooks

1. **`01_complete_strategy_analysis.ipynb`**: 
   - Complete workflow demonstration
   - Interactive performance analysis
   - Visualization gallery

2. **`02_exploratory_data_analysis.ipynb`**:
   - Data quality assessment
   - Statistical properties analysis
   - Cross-exchange validation

### API Documentation

All modules include comprehensive docstrings:

```python
help(BacktestEngine.run_backtest)  # Detailed method documentation
```

## 🔬 Research Applications

### Academic Research
- Statistical arbitrage analysis
- Market microstructure studies
- Risk management research

### Strategy Development
- Parameter optimization
- Multi-asset strategies
- Alternative signal generation

### Risk Management
- Drawdown analysis
- Stress testing
- Portfolio optimization

## ⚠️ Risk Disclaimers

- **Educational Purpose**: This system is for research and educational use only
- **No Investment Advice**: Past performance does not guarantee future results
- **Market Risk**: Cryptocurrency markets are highly volatile and risky
- **Regulatory Compliance**: Ensure compliance with local regulations
- **API Limits**: Respect exchange rate limits and terms of service

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-feature`
3. Commit changes: `git commit -am 'Add new feature'`
4. Push branch: `git push origin feature/new-feature`
5. Submit pull request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add comprehensive docstrings
- Include unit tests for new features
- Update documentation

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

**Educational Use Only**: This software is provided for educational and research purposes. Users are responsible for ensuring compliance with applicable laws and regulations.

## 🙏 Acknowledgments

- **CCXT Library**: Multi-exchange cryptocurrency trading library
- **Pandas/NumPy**: Data analysis and numerical computing
- **Matplotlib/Seaborn**: Visualization libraries
- **Jupyter**: Interactive development environment

---

**📧 Support**: For questions or issues, please check the troubleshooting section or create an issue in the repository.

**⭐ Star this repo** if you find it useful for your research or learning!
## 🏃 
Performance Benchmarking

The system includes comprehensive performance benchmarking capabilities to monitor and optimize computational performance:

```bash
# Run performance benchmarks through main interface
python src/main.py --mode benchmark

# Or use the dedicated benchmark runner
python run_benchmark.py
```

### Benchmarking Features

- **Data Collection Performance**: Measures API response times and throughput across exchanges
- **Processing Pipeline Efficiency**: Tests performance with different data sizes (1K to 100K records)
- **Signal Generation Speed**: Benchmarks z-score calculations and signal logic
- **Backtesting Engine Performance**: Measures simulation speed and memory usage
- **Memory Usage Monitoring**: Tracks memory consumption and identifies optimization opportunities
- **CPU Usage Analysis**: Monitors processor utilization across different operations
- **Scalability Testing**: Tests performance with large historical datasets

### Benchmark Outputs

- **Performance Report**: Visual charts showing execution time and memory scaling
- **JSON Results**: Detailed metrics for programmatic analysis
- **System Information**: Hardware and environment context for results
- **Optimization Recommendations**: Suggestions for improving performance

Results are saved to `benchmark_results/` directory with timestamps for tracking performance over time.

## 🎯 Project Status

### ✅ Completed Features

- **Complete Data Pipeline**: Multi-exchange data collection with validation
- **Statistical Processing**: Basis spread calculation and z-score analysis
- **Signal Generation**: Threshold-based entry/exit with position management
- **Backtesting Engine**: Realistic simulation with costs and funding
- **Performance Analysis**: 25+ comprehensive trading metrics
- **Visualization System**: Professional charts and equity curves
- **Reporting Suite**: LaTeX PDF reports and CSV exports
- **Analysis Notebooks**: Jupyter notebooks for exploration and analysis
- **Testing Framework**: Unit tests and integration validation
- **Performance Benchmarking**: Comprehensive performance monitoring
- **Documentation**: Complete setup and usage instructions

### 🚀 Ready for Production

The delta basis trading system is now **feature-complete** and ready for:

1. **Historical Analysis**: Comprehensive backtesting on historical data
2. **Strategy Optimization**: Parameter tuning and performance enhancement
3. **Live Trading**: Implementation with real market data (with appropriate risk management)
4. **Research Extension**: Foundation for additional statistical arbitrage strategies

### 📊 Key Capabilities

- **Multi-Exchange Support**: Binance and Bybit with extensible architecture
- **Robust Data Handling**: Comprehensive validation and error handling
- **Professional Reporting**: LaTeX reports with publication-quality figures
- **Scalable Performance**: Optimized for large datasets with benchmarking
- **Research-Grade Analysis**: Statistical validation and comprehensive metrics

---

**🎉 The Delta Basis Trading System is now complete and ready for deployment!**