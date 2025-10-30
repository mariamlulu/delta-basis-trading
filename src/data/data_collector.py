"""
Data collection orchestrator for the Delta Basis Trading System.

This module coordinates data collection from multiple exchanges,
handles parallel processing, error recovery, and data persistence.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import asyncio
import concurrent.futures
from tqdm import tqdm
import time

from data.binance_connector import BinanceConnector
from data.bybit_connector import BybitConnector
from config import Config


class DataCollector:
    """
    Orchestrates data collection from multiple exchanges.
    
    This class manages the collection of market data from multiple exchanges,
    handles parallel processing, error recovery, and data persistence to
    parquet files.
    """
    
    def __init__(self, config: Config, data_dir: str = "data"):
        """
        Initialize the data collector.
        
        Args:
            config: Configuration object with collection parameters
            data_dir: Base directory for data storage
        """
        self.config = config
        self.data_dir = Path(data_dir)
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        
        # Create directories if they don't exist
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize exchange connectors
        self.connectors = {}
        self._initialize_connectors()
        
    def _initialize_connectors(self) -> None:
        """Initialize exchange connectors based on configuration."""
        for exchange_name in self.config.get_exchanges():
            try:
                if exchange_name.lower() == 'binance':
                    connector = BinanceConnector()
                    if connector.connect():
                        self.connectors[exchange_name] = connector
                        self.logger.info(f"Successfully initialized {exchange_name} connector")
                    else:
                        self.logger.error(f"Failed to connect to {exchange_name}")
                        
                elif exchange_name.lower() == 'bybit':
                    connector = BybitConnector()
                    if connector.connect():
                        self.connectors[exchange_name] = connector
                        self.logger.info(f"Successfully initialized {exchange_name} connector")
                    else:
                        self.logger.error(f"Failed to connect to {exchange_name}")
                        
                else:
                    self.logger.warning(f"Unsupported exchange: {exchange_name}")
                    
            except Exception as e:
                self.logger.error(f"Error initializing {exchange_name} connector: {e}")
    
    def collect_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        Collect all required market data from configured exchanges.
        
        Returns:
            Dictionary containing all collected data organized by exchange and market type
        """
        self.logger.info("Starting comprehensive data collection")
        
        # Get date range from configuration
        start_date, end_date = self.config.get_date_range()
        assets = self.config.get_assets()
        
        all_data = {}
        
        # Collect data for each exchange
        for exchange_name, connector in self.connectors.items():
            self.logger.info(f"Collecting data from {exchange_name}")
            
            exchange_data = {
                'spot': {},
                'perp': {},
                'funding': {}
            }
            
            # Collect spot and perpetual data for each asset
            for asset in assets:
                try:
                    # Collect spot data
                    self.logger.info(f"Collecting spot data for {asset} from {exchange_name}")
                    spot_data = connector.fetch_ohlcv_batch(
                        asset, 
                        self.config.general.timeframe,
                        start_date, 
                        end_date, 
                        'spot'
                    )
                    
                    if not spot_data.empty:
                        exchange_data['spot'][asset] = spot_data
                        self._save_raw_data(spot_data, exchange_name, asset, 'spot')
                        self.logger.info(f"Collected {len(spot_data)} spot candles for {asset}")
                    else:
                        self.logger.warning(f"No spot data collected for {asset} from {exchange_name}")
                    
                    # Collect perpetual futures data
                    self.logger.info(f"Collecting perpetual data for {asset} from {exchange_name}")
                    perp_data = connector.fetch_ohlcv_batch(
                        asset,
                        self.config.general.timeframe,
                        start_date,
                        end_date,
                        'perp'
                    )
                    
                    if not perp_data.empty:
                        exchange_data['perp'][asset] = perp_data
                        self._save_raw_data(perp_data, exchange_name, asset, 'perp')
                        self.logger.info(f"Collected {len(perp_data)} perpetual candles for {asset}")
                    else:
                        self.logger.warning(f"No perpetual data collected for {asset} from {exchange_name}")
                    
                    # Collect funding rate data
                    self.logger.info(f"Collecting funding rates for {asset} from {exchange_name}")
                    funding_data = connector.fetch_funding_rates_batch(
                        asset,
                        start_date,
                        end_date
                    )
                    
                    if not funding_data.empty:
                        exchange_data['funding'][asset] = funding_data
                        self._save_raw_data(funding_data, exchange_name, asset, 'funding')
                        self.logger.info(f"Collected {len(funding_data)} funding rate records for {asset}")
                    else:
                        self.logger.warning(f"No funding rate data collected for {asset} from {exchange_name}")
                    
                    # Add delay between assets to respect rate limits
                    time.sleep(1)
                    
                except Exception as e:
                    self.logger.error(f"Error collecting data for {asset} from {exchange_name}: {e}")
                    continue
            
            all_data[exchange_name] = exchange_data
        
        self.logger.info("Data collection completed")
        return all_data
    
    def collect_data_parallel(self) -> Dict[str, pd.DataFrame]:
        """
        Collect data from multiple exchanges in parallel.
        
        Returns:
            Dictionary containing all collected data
        """
        self.logger.info("Starting parallel data collection")
        
        start_date, end_date = self.config.get_date_range()
        assets = self.config.get_assets()
        
        # Create collection tasks
        tasks = []
        for exchange_name, connector in self.connectors.items():
            for asset in assets:
                for market_type in ['spot', 'perp']:
                    tasks.append({
                        'exchange': exchange_name,
                        'connector': connector,
                        'asset': asset,
                        'market_type': market_type,
                        'start_date': start_date,
                        'end_date': end_date
                    })
                
                # Add funding rate collection task
                tasks.append({
                    'exchange': exchange_name,
                    'connector': connector,
                    'asset': asset,
                    'market_type': 'funding',
                    'start_date': start_date,
                    'end_date': end_date
                })
        
        # Execute tasks in parallel
        all_data = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_task = {
                executor.submit(self._collect_single_dataset, task): task 
                for task in tasks
            }
            
            # Process completed tasks
            for future in tqdm(concurrent.futures.as_completed(future_to_task), 
                             total=len(tasks), desc="Collecting data"):
                task = future_to_task[future]
                try:
                    result = future.result()
                    if result is not None and not result.empty:
                        # Organize results
                        exchange = task['exchange']
                        asset = task['asset']
                        market_type = task['market_type']
                        
                        if exchange not in all_data:
                            all_data[exchange] = {}
                        if market_type not in all_data[exchange]:
                            all_data[exchange][market_type] = {}
                        
                        all_data[exchange][market_type][asset] = result
                        
                except Exception as e:
                    self.logger.error(f"Task failed for {task}: {e}")
        
        self.logger.info("Parallel data collection completed")
        return all_data
    
    def _collect_single_dataset(self, task: Dict) -> Optional[pd.DataFrame]:
        """
        Collect a single dataset (helper for parallel collection).
        
        Args:
            task: Dictionary with collection parameters
            
        Returns:
            DataFrame with collected data or None if failed
        """
        try:
            connector = task['connector']
            asset = task['asset']
            market_type = task['market_type']
            start_date = task['start_date']
            end_date = task['end_date']
            exchange = task['exchange']
            
            if market_type == 'funding':
                data = connector.fetch_funding_rates_batch(asset, start_date, end_date)
            else:
                data = connector.fetch_ohlcv_batch(
                    asset, 
                    self.config.general.timeframe,
                    start_date, 
                    end_date, 
                    market_type
                )
            
            if not data.empty:
                self._save_raw_data(data, exchange, asset, market_type)
                self.logger.debug(f"Collected {len(data)} records for {asset} {market_type} from {exchange}")
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error in single dataset collection: {e}")
            return None
    
    def _save_raw_data(self, data: pd.DataFrame, exchange: str, asset: str, market_type: str) -> None:
        """
        Save raw data to parquet file.
        
        Args:
            data: DataFrame to save
            exchange: Exchange name
            asset: Asset symbol
            market_type: Type of market data ('spot', 'perp', 'funding')
        """
        try:
            # Create filename
            asset_clean = asset.replace('/', '_').replace(':', '_')
            filename = f"{exchange}_{asset_clean}_{market_type}.parquet"
            filepath = self.raw_data_dir / filename
            
            # Save to parquet
            data.to_parquet(filepath, index=False)
            self.logger.debug(f"Saved {len(data)} records to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving data to {filepath}: {e}")
    
    def load_raw_data(self, exchange: str, asset: str, market_type: str) -> Optional[pd.DataFrame]:
        """
        Load raw data from parquet file.
        
        Args:
            exchange: Exchange name
            asset: Asset symbol
            market_type: Type of market data
            
        Returns:
            DataFrame with loaded data or None if not found
        """
        try:
            asset_clean = asset.replace('/', '_').replace(':', '_')
            filename = f"{exchange}_{asset_clean}_{market_type}.parquet"
            filepath = self.raw_data_dir / filename
            
            if filepath.exists():
                data = pd.read_parquet(filepath)
                self.logger.debug(f"Loaded {len(data)} records from {filepath}")
                return data
            else:
                self.logger.warning(f"File not found: {filepath}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error loading data from {filepath}: {e}")
            return None
    
    def get_data_summary(self) -> Dict:
        """
        Get summary of collected data.
        
        Returns:
            Dictionary with data collection summary
        """
        summary = {
            'exchanges': list(self.connectors.keys()),
            'assets': self.config.get_assets(),
            'date_range': self.config.get_date_range(),
            'files': {}
        }
        
        # Scan raw data directory for files
        for file_path in self.raw_data_dir.glob("*.parquet"):
            try:
                data = pd.read_parquet(file_path)
                summary['files'][file_path.name] = {
                    'records': len(data),
                    'date_range': [
                        data['datetime'].min().isoformat() if 'datetime' in data.columns else 'N/A',
                        data['datetime'].max().isoformat() if 'datetime' in data.columns else 'N/A'
                    ],
                    'size_mb': file_path.stat().st_size / (1024 * 1024)
                }
            except Exception as e:
                summary['files'][file_path.name] = {'error': str(e)}
        
        return summary
    
    def validate_data_quality(self) -> Dict:
        """
        Validate the quality of collected data.
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'overall_status': 'pass',
            'issues': [],
            'file_checks': {}
        }
        
        assets = self.config.get_assets()
        exchanges = list(self.connectors.keys())
        
        for exchange in exchanges:
            for asset in assets:
                for market_type in ['spot', 'perp', 'funding']:
                    data = self.load_raw_data(exchange, asset, market_type)
                    
                    if data is None:
                        issue = f"Missing data: {exchange} {asset} {market_type}"
                        validation_results['issues'].append(issue)
                        validation_results['overall_status'] = 'fail'
                        continue
                    
                    # Check for data quality issues
                    file_key = f"{exchange}_{asset}_{market_type}"
                    file_checks = {
                        'record_count': len(data),
                        'has_nulls': data.isnull().any().any(),
                        'date_gaps': False,
                        'price_anomalies': False
                    }
                    
                    # Check for date gaps (for OHLCV data)
                    if market_type in ['spot', 'perp'] and 'datetime' in data.columns:
                        data_sorted = data.sort_values('datetime')
                        time_diffs = data_sorted['datetime'].diff()
                        expected_diff = pd.Timedelta(self.config.general.timeframe)
                        
                        # Allow for some tolerance in timing
                        tolerance = expected_diff * 0.1
                        large_gaps = time_diffs > (expected_diff + tolerance)
                        
                        if large_gaps.any():
                            file_checks['date_gaps'] = True
                            validation_results['issues'].append(
                                f"Date gaps found in {exchange} {asset} {market_type}"
                            )
                    
                    # Check for price anomalies (for OHLCV data)
                    if market_type in ['spot', 'perp']:
                        price_columns = ['open', 'high', 'low', 'close']
                        for col in price_columns:
                            if col in data.columns:
                                # Check for zero or negative prices
                                if (data[col] <= 0).any():
                                    file_checks['price_anomalies'] = True
                                    validation_results['issues'].append(
                                        f"Invalid prices in {exchange} {asset} {market_type} {col}"
                                    )
                                
                                # Check for extreme price movements (>50% in one candle)
                                price_changes = data[col].pct_change().abs()
                                if (price_changes > 0.5).any():
                                    file_checks['price_anomalies'] = True
                                    validation_results['issues'].append(
                                        f"Extreme price movements in {exchange} {asset} {market_type} {col}"
                                    )
                    
                    validation_results['file_checks'][file_key] = file_checks
        
        if validation_results['issues']:
            validation_results['overall_status'] = 'warning' if len(validation_results['issues']) < 5 else 'fail'
        
        return validation_results
    
    def cross_validate_exchanges(self) -> Dict:
        """
        Cross-validate data between exchanges for consistency.
        
        Returns:
            Dictionary with cross-validation results
        """
        if len(self.connectors) < 2:
            return {'status': 'skipped', 'reason': 'Need at least 2 exchanges for cross-validation'}
        
        validation_results = {
            'status': 'pass',
            'price_correlations': {},
            'volume_correlations': {},
            'issues': []
        }
        
        exchanges = list(self.connectors.keys())
        assets = self.config.get_assets()
        
        for asset in assets:
            for market_type in ['spot', 'perp']:
                # Load data from all exchanges
                exchange_data = {}
                for exchange in exchanges:
                    data = self.load_raw_data(exchange, asset, market_type)
                    if data is not None and not data.empty:
                        exchange_data[exchange] = data
                
                if len(exchange_data) < 2:
                    continue
                
                # Compare prices between exchanges
                exchange_names = list(exchange_data.keys())
                for i in range(len(exchange_names)):
                    for j in range(i + 1, len(exchange_names)):
                        ex1, ex2 = exchange_names[i], exchange_names[j]
                        
                        try:
                            # Align timestamps
                            data1 = exchange_data[ex1].set_index('datetime')['close']
                            data2 = exchange_data[ex2].set_index('datetime')['close']
                            
                            # Find common timestamps
                            common_times = data1.index.intersection(data2.index)
                            if len(common_times) < 100:  # Need sufficient data points
                                continue
                            
                            aligned_data1 = data1.loc[common_times]
                            aligned_data2 = data2.loc[common_times]
                            
                            # Calculate correlation
                            correlation = aligned_data1.corr(aligned_data2)
                            
                            key = f"{asset}_{market_type}_{ex1}_{ex2}"
                            validation_results['price_correlations'][key] = correlation
                            
                            # Flag low correlations
                            if correlation < 0.95:
                                validation_results['issues'].append(
                                    f"Low price correlation ({correlation:.3f}) between {ex1} and {ex2} for {asset} {market_type}"
                                )
                                validation_results['status'] = 'warning'
                            
                        except Exception as e:
                            self.logger.error(f"Error in cross-validation for {ex1} vs {ex2}: {e}")
        
        return validation_results