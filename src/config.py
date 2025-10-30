"""
Configuration management for the Delta Basis Trading System.

This module provides centralized configuration loading and validation
for all system parameters including trading strategy, data sources,
and execution settings.
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass
class GeneralConfig:
    """General configuration parameters."""
    assets: List[str]
    exchanges: List[str]
    timeframe: str
    history_days: int
    start_date: Optional[str] = None
    end_date: Optional[str] = None


@dataclass
class StrategyConfig:
    """Strategy-specific configuration parameters."""
    lookback_hours: int
    z_entry: float
    z_exit: float
    z_stop: float
    max_hold_hours: int
    notional_fraction: float
    perp_leverage: int


@dataclass
class FeesConfig:
    """Trading fees configuration."""
    maker: float
    taker: float
    slippage_pct: float


@dataclass
class ExecutionConfig:
    """Execution configuration parameters."""
    enter_at: str
    exit_at: str


@dataclass
class BacktestConfig:
    """Backtesting configuration parameters."""
    initial_capital: float
    funding_interval_hours: int


class Config:
    """Main configuration container with validation."""
    
    def __init__(self, config_path: str = "src/config.yaml"):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to the configuration YAML file
        """
        self.config_path = Path(config_path)
        self._raw_config = self._load_config()
        self._validate_config()
        
        # Parse configuration sections
        self.general = GeneralConfig(**self._raw_config['general'])
        self.strategy = StrategyConfig(**self._raw_config['strategy'])
        self.fees = FeesConfig(**self._raw_config['fees'])
        self.execution = ExecutionConfig(**self._raw_config['execution'])
        self.backtest = BacktestConfig(**self._raw_config['backtest'])
        
        # Set up logging
        self._setup_logging()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in configuration file: {e}")
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        validator = ConfigValidator(self._raw_config)
        validator.validate()
    
    def _setup_logging(self) -> None:
        """Set up logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('delta_basis_trading.log'),
                logging.StreamHandler()
            ]
        )
    
    def get_assets(self) -> List[str]:
        """Get list of trading assets."""
        return self.general.assets
    
    def get_exchanges(self) -> List[str]:
        """Get list of exchanges."""
        return self.general.exchanges
    
    def get_strategy_params(self) -> Dict[str, Any]:
        """Get strategy parameters as dictionary."""
        return {
            'lookback_hours': self.strategy.lookback_hours,
            'z_entry': self.strategy.z_entry,
            'z_exit': self.strategy.z_exit,
            'z_stop': self.strategy.z_stop,
            'max_hold_hours': self.strategy.max_hold_hours,
            'notional_fraction': self.strategy.notional_fraction,
            'perp_leverage': self.strategy.perp_leverage
        }
    
    def get_date_range(self) -> tuple[datetime, datetime]:
        """
        Get the date range for data collection.
        
        Returns:
            Tuple of (start_date, end_date)
        """
        end_date = datetime.now()
        if self.general.end_date:
            end_date = datetime.fromisoformat(self.general.end_date)
        
        start_date = end_date - timedelta(days=self.general.history_days)
        if self.general.start_date:
            start_date = datetime.fromisoformat(self.general.start_date)
        
        return start_date, end_date


class ConfigValidator:
    """Validates configuration parameters."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def validate(self) -> None:
        """Perform comprehensive configuration validation."""
        self._validate_general()
        self._validate_strategy()
        self._validate_fees()
        self._validate_execution()
        self._validate_backtest()
    
    def _validate_general(self) -> None:
        """Validate general configuration parameters."""
        general = self.config.get('general', {})
        
        # Validate assets
        assets = general.get('assets', [])
        if not assets or not isinstance(assets, list):
            raise ValueError("Assets must be a non-empty list")
        
        valid_assets = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'ADA/USDT', 'SOL/USDT']
        for asset in assets:
            if asset not in valid_assets:
                logging.warning(f"Asset {asset} may not be supported on all exchanges")
        
        # Validate exchanges
        exchanges = general.get('exchanges', [])
        if not exchanges or not isinstance(exchanges, list):
            raise ValueError("Exchanges must be a non-empty list")
        
        valid_exchanges = ['binance', 'bybit', 'okx', 'huobi']
        for exchange in exchanges:
            if exchange not in valid_exchanges:
                raise ValueError(f"Unsupported exchange: {exchange}")
        
        # Validate timeframe
        timeframe = general.get('timeframe')
        valid_timeframes = ['1m', '5m', '15m', '30m', '1h', '4h', '1d']
        if timeframe not in valid_timeframes:
            raise ValueError(f"Invalid timeframe: {timeframe}")
        
        # Validate history days
        history_days = general.get('history_days', 0)
        if not isinstance(history_days, int) or history_days <= 0:
            raise ValueError("History days must be a positive integer")
        if history_days > 365:
            logging.warning("History period > 365 days may cause API rate limit issues")
    
    def _validate_strategy(self) -> None:
        """Validate strategy configuration parameters."""
        strategy = self.config.get('strategy', {})
        
        # Validate lookback hours
        lookback_hours = strategy.get('lookback_hours', 0)
        if not isinstance(lookback_hours, int) or lookback_hours <= 0:
            raise ValueError("Lookback hours must be a positive integer")
        
        # Validate z-score thresholds
        z_entry = strategy.get('z_entry', 0)
        z_exit = strategy.get('z_exit', 0)
        z_stop = strategy.get('z_stop', 0)
        
        if not all(isinstance(z, (int, float)) for z in [z_entry, z_exit, z_stop]):
            raise ValueError("Z-score thresholds must be numeric")
        
        if z_entry <= z_exit:
            raise ValueError("Z-entry threshold must be greater than z-exit threshold")
        
        if z_stop <= z_entry:
            raise ValueError("Z-stop threshold must be greater than z-entry threshold")
        
        # Validate position parameters
        notional_fraction = strategy.get('notional_fraction', 0)
        if not 0 < notional_fraction <= 1:
            raise ValueError("Notional fraction must be between 0 and 1")
        
        perp_leverage = strategy.get('perp_leverage', 0)
        if not isinstance(perp_leverage, int) or not 1 <= perp_leverage <= 10:
            raise ValueError("Perpetual leverage must be an integer between 1 and 10")
    
    def _validate_fees(self) -> None:
        """Validate fees configuration parameters."""
        fees = self.config.get('fees', {})
        
        for fee_type in ['maker', 'taker', 'slippage_pct']:
            fee_value = fees.get(fee_type, 0)
            if not isinstance(fee_value, (int, float)) or fee_value < 0:
                raise ValueError(f"{fee_type} fee must be a non-negative number")
            if fee_value > 0.01:  # 1%
                logging.warning(f"{fee_type} fee of {fee_value:.4f} seems unusually high")
    
    def _validate_execution(self) -> None:
        """Validate execution configuration parameters."""
        execution = self.config.get('execution', {})
        
        valid_execution_types = ['next_open', 'next_close', 'immediate']
        for exec_type in ['enter_at', 'exit_at']:
            exec_value = execution.get(exec_type)
            if exec_value not in valid_execution_types:
                raise ValueError(f"Invalid {exec_type}: {exec_value}")
    
    def _validate_backtest(self) -> None:
        """Validate backtest configuration parameters."""
        backtest = self.config.get('backtest', {})
        
        initial_capital = backtest.get('initial_capital', 0)
        if not isinstance(initial_capital, (int, float)) or initial_capital <= 0:
            raise ValueError("Initial capital must be a positive number")
        
        funding_interval = backtest.get('funding_interval_hours', 0)
        if funding_interval not in [1, 8, 24]:
            raise ValueError("Funding interval must be 1, 8, or 24 hours")