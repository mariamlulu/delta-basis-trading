"""
Basis spread calculation module.

This module provides functionality to calculate basis spreads between
spot and perpetual futures prices, handle timestamp alignment,
and perform data validation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging


class BasisCalculator:
    """
    Calculator for basis spreads between spot and perpetual futures prices.
    
    This class handles the calculation of basis spreads, timestamp alignment,
    and data quality validation for spot-perpetual arbitrage strategies.
    """
    
    def __init__(self, tolerance_minutes: int = 5):
        """
        Initialize the basis calculator.
        
        Args:
            tolerance_minutes: Maximum time difference allowed for timestamp matching
        """
        self.tolerance_minutes = tolerance_minutes
        self.logger = logging.getLogger(__name__)
        
    def calculate_basis_spread(self, spot_data: pd.DataFrame, perp_data: pd.DataFrame,
                             price_column: str = 'close') -> pd.DataFrame:
        """
        Calculate basis spread between spot and perpetual futures prices.
        
        Args:
            spot_data: DataFrame with spot market data
            perp_data: DataFrame with perpetual futures data
            price_column: Column name to use for price calculation
            
        Returns:
            DataFrame with aligned timestamps and basis spreads
        """
        try:
            # Validate input data
            self._validate_input_data(spot_data, 'spot')
            self._validate_input_data(perp_data, 'perpetual')
            
            # Ensure datetime columns exist
            spot_data = self._ensure_datetime_column(spot_data)
            perp_data = self._ensure_datetime_column(perp_data)
            
            # Align timestamps
            aligned_data = self._align_timestamps(spot_data, perp_data, price_column)
            
            if aligned_data.empty:
                self.logger.warning("No overlapping timestamps found between spot and perpetual data")
                return pd.DataFrame()
            
            # Calculate basis spread (perpetual - spot)
            aligned_data['basis_spread'] = aligned_data['perp_price'] - aligned_data['spot_price']
            
            # Calculate basis spread as percentage of spot price
            aligned_data['basis_spread_pct'] = (aligned_data['basis_spread'] / aligned_data['spot_price']) * 100
            
            # Calculate basis spread in basis points (bps)
            aligned_data['basis_spread_bps'] = aligned_data['basis_spread_pct'] * 100
            
            # Add metadata
            aligned_data['calculation_timestamp'] = datetime.now()
            
            self.logger.info(f"Calculated basis spreads for {len(aligned_data)} timestamps")
            
            return aligned_data
            
        except Exception as e:
            self.logger.error(f"Error calculating basis spread: {e}")
            return pd.DataFrame()
    
    def calculate_multiple_basis_spreads(self, market_data: Dict[str, Dict[str, pd.DataFrame]],
                                       assets: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Calculate basis spreads for multiple assets and exchanges.
        
        Args:
            market_data: Nested dictionary with exchange -> market_type -> asset -> DataFrame
            assets: List of assets to process
            
        Returns:
            Dictionary with asset -> DataFrame of basis spreads
        """
        basis_spreads = {}
        
        for asset in assets:
            self.logger.info(f"Calculating basis spreads for {asset}")
            
            asset_spreads = []
            
            # Process each exchange
            for exchange, exchange_data in market_data.items():
                try:
                    spot_data = exchange_data.get('spot', {}).get(asset)
                    perp_data = exchange_data.get('perp', {}).get(asset)
                    
                    if spot_data is None or perp_data is None:
                        self.logger.warning(f"Missing data for {asset} on {exchange}")
                        continue
                    
                    if spot_data.empty or perp_data.empty:
                        self.logger.warning(f"Empty data for {asset} on {exchange}")
                        continue
                    
                    # Calculate basis spread for this exchange
                    spread_data = self.calculate_basis_spread(spot_data, perp_data)
                    
                    if not spread_data.empty:
                        spread_data['exchange'] = exchange
                        spread_data['asset'] = asset
                        asset_spreads.append(spread_data)
                        
                except Exception as e:
                    self.logger.error(f"Error processing {asset} on {exchange}: {e}")
                    continue
            
            if asset_spreads:
                # Combine spreads from all exchanges
                combined_spreads = pd.concat(asset_spreads, ignore_index=True)
                combined_spreads = combined_spreads.sort_values('datetime')
                basis_spreads[asset] = combined_spreads
                
                self.logger.info(f"Combined {len(combined_spreads)} basis spread records for {asset}")
            else:
                self.logger.warning(f"No basis spreads calculated for {asset}")
        
        return basis_spreads
    
    def _align_timestamps(self, spot_data: pd.DataFrame, perp_data: pd.DataFrame,
                         price_column: str) -> pd.DataFrame:
        """
        Align timestamps between spot and perpetual data.
        
        Args:
            spot_data: Spot market DataFrame
            perp_data: Perpetual futures DataFrame
            price_column: Price column to use
            
        Returns:
            DataFrame with aligned timestamps and prices
        """
        try:
            # Set datetime as index for easier alignment
            spot_indexed = spot_data.set_index('datetime')[price_column].rename('spot_price')
            perp_indexed = perp_data.set_index('datetime')[price_column].rename('perp_price')
            
            # Find overlapping time range
            start_time = max(spot_indexed.index.min(), perp_indexed.index.min())
            end_time = min(spot_indexed.index.max(), perp_indexed.index.max())
            
            if start_time >= end_time:
                self.logger.warning("No overlapping time range between spot and perpetual data")
                return pd.DataFrame()
            
            # Filter to overlapping range
            spot_filtered = spot_indexed[(spot_indexed.index >= start_time) & 
                                       (spot_indexed.index <= end_time)]
            perp_filtered = perp_indexed[(perp_indexed.index >= start_time) & 
                                       (perp_indexed.index <= end_time)]
            
            # Perform alignment using nearest timestamp matching
            aligned_data = []
            tolerance = pd.Timedelta(minutes=self.tolerance_minutes)
            
            for timestamp in spot_filtered.index:
                # Find nearest perpetual timestamp
                time_diffs = abs(perp_filtered.index - timestamp)
                min_diff_idx = time_diffs.argmin()
                nearest_perp_timestamp = perp_filtered.index[min_diff_idx]
                min_diff = abs(nearest_perp_timestamp - timestamp)
                
                if min_diff <= tolerance:
                    aligned_data.append({
                        'datetime': timestamp,
                        'spot_price': spot_filtered.loc[timestamp],
                        'perp_price': perp_filtered.loc[nearest_perp_timestamp],
                        'time_diff_seconds': min_diff.total_seconds()
                    })
            
            if aligned_data:
                result_df = pd.DataFrame(aligned_data)
                self.logger.debug(f"Aligned {len(result_df)} timestamps with average time diff: "
                                f"{result_df['time_diff_seconds'].mean():.1f} seconds")
                return result_df
            else:
                return pd.DataFrame()
                
        except Exception as e:
            self.logger.error(f"Error in timestamp alignment: {e}")
            return pd.DataFrame()
    
    def _validate_input_data(self, data: pd.DataFrame, data_type: str) -> None:
        """
        Validate input data for basis calculation.
        
        Args:
            data: DataFrame to validate
            data_type: Type of data ('spot' or 'perpetual')
        """
        if data.empty:
            raise ValueError(f"{data_type} data is empty")
        
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns in {data_type} data: {missing_columns}")
        
        # Check for null values in price columns
        price_columns = ['open', 'high', 'low', 'close']
        for col in price_columns:
            if data[col].isnull().any():
                self.logger.warning(f"Null values found in {data_type} {col} column")
        
        # Check for non-positive prices
        for col in price_columns:
            if (data[col] <= 0).any():
                raise ValueError(f"Non-positive prices found in {data_type} {col} column")
        
        # Check for logical price relationships (high >= low, etc.)
        invalid_ohlc = (data['high'] < data['low']) | \
                      (data['high'] < data['open']) | \
                      (data['high'] < data['close']) | \
                      (data['low'] > data['open']) | \
                      (data['low'] > data['close'])
        
        if invalid_ohlc.any():
            self.logger.warning(f"Invalid OHLC relationships found in {data_type} data")
    
    def _ensure_datetime_column(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure DataFrame has a proper datetime column.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with datetime column
        """
        if 'datetime' not in data.columns:
            if 'timestamp' in data.columns:
                data = data.copy()
                data['datetime'] = pd.to_datetime(data['timestamp'], unit='ms')
            else:
                raise ValueError("No datetime or timestamp column found in data")
        
        # Ensure datetime column is properly typed
        if not pd.api.types.is_datetime64_any_dtype(data['datetime']):
            data = data.copy()
            data['datetime'] = pd.to_datetime(data['datetime'])
        
        return data
    
    def calculate_basis_statistics(self, basis_data: pd.DataFrame) -> Dict:
        """
        Calculate statistical properties of basis spreads.
        
        Args:
            basis_data: DataFrame with basis spread data
            
        Returns:
            Dictionary with statistical metrics
        """
        try:
            if basis_data.empty or 'basis_spread' not in basis_data.columns:
                return {}
            
            spreads = basis_data['basis_spread'].dropna()
            
            if spreads.empty:
                return {}
            
            stats = {
                'count': len(spreads),
                'mean': spreads.mean(),
                'std': spreads.std(),
                'min': spreads.min(),
                'max': spreads.max(),
                'median': spreads.median(),
                'q25': spreads.quantile(0.25),
                'q75': spreads.quantile(0.75),
                'skewness': spreads.skew(),
                'kurtosis': spreads.kurtosis()
            }
            
            # Calculate percentage-based statistics
            if 'basis_spread_pct' in basis_data.columns:
                spreads_pct = basis_data['basis_spread_pct'].dropna()
                if not spreads_pct.empty:
                    stats.update({
                        'mean_pct': spreads_pct.mean(),
                        'std_pct': spreads_pct.std(),
                        'min_pct': spreads_pct.min(),
                        'max_pct': spreads_pct.max()
                    })
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error calculating basis statistics: {e}")
            return {}
    
    def detect_basis_anomalies(self, basis_data: pd.DataFrame, 
                              threshold_std: float = 3.0) -> pd.DataFrame:
        """
        Detect anomalies in basis spread data.
        
        Args:
            basis_data: DataFrame with basis spread data
            threshold_std: Number of standard deviations for anomaly detection
            
        Returns:
            DataFrame with anomaly flags
        """
        try:
            if basis_data.empty or 'basis_spread' not in basis_data.columns:
                return basis_data
            
            result_data = basis_data.copy()
            spreads = result_data['basis_spread']
            
            # Calculate rolling statistics for anomaly detection
            rolling_mean = spreads.rolling(window=24, center=True).mean()  # 24-hour window
            rolling_std = spreads.rolling(window=24, center=True).std()
            
            # Detect anomalies using z-score method
            z_scores = abs((spreads - rolling_mean) / rolling_std)
            result_data['anomaly_flag'] = z_scores > threshold_std
            result_data['z_score'] = z_scores
            
            # Detect sudden jumps in basis spread
            spread_changes = spreads.diff().abs()
            change_threshold = spreads.std() * 2  # 2 standard deviations
            result_data['jump_flag'] = spread_changes > change_threshold
            
            # Combined anomaly flag
            result_data['any_anomaly'] = result_data['anomaly_flag'] | result_data['jump_flag']
            
            anomaly_count = result_data['any_anomaly'].sum()
            if anomaly_count > 0:
                self.logger.info(f"Detected {anomaly_count} anomalies in basis spread data")
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Error detecting basis anomalies: {e}")
            return basis_data
    
    def resample_basis_data(self, basis_data: pd.DataFrame, 
                           target_frequency: str = '1H') -> pd.DataFrame:
        """
        Resample basis spread data to a target frequency.
        
        Args:
            basis_data: DataFrame with basis spread data
            target_frequency: Target frequency for resampling (e.g., '1H', '4H', '1D')
            
        Returns:
            Resampled DataFrame
        """
        try:
            if basis_data.empty or 'datetime' not in basis_data.columns:
                return basis_data
            
            # Set datetime as index for resampling
            data_indexed = basis_data.set_index('datetime')
            
            # Define aggregation rules
            agg_rules = {
                'spot_price': 'last',
                'perp_price': 'last',
                'basis_spread': 'last',
                'basis_spread_pct': 'last',
                'basis_spread_bps': 'last'
            }
            
            # Add any additional numeric columns
            numeric_columns = data_indexed.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if col not in agg_rules:
                    agg_rules[col] = 'last'
            
            # Resample data
            resampled = data_indexed.resample(target_frequency).agg(agg_rules)
            
            # Reset index to get datetime back as column
            resampled = resampled.reset_index()
            
            # Forward fill any missing values
            resampled = resampled.fillna(method='ffill')
            
            self.logger.info(f"Resampled basis data from {len(basis_data)} to {len(resampled)} records")
            
            return resampled
            
        except Exception as e:
            self.logger.error(f"Error resampling basis data: {e}")
            return basis_data