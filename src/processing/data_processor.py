"""
Main data processing orchestrator for the Delta Basis Trading System.

This module coordinates all data processing steps from raw market data
to trading signals, including basis calculations, statistical indicators,
and data validation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
from tqdm import tqdm

from processing.basis_calculator import BasisCalculator
from processing.statistical_indicators import StatisticalIndicators
from processing.data_validator import DataValidator
from config import Config
from data.data_collector import DataCollector


class DataProcessor:
    """
    Main orchestrator for data processing pipeline.
    
    This class coordinates the transformation of raw market data into
    trading signals through basis calculations, statistical analysis,
    and comprehensive validation.
    """
    
    def __init__(self, config: Config, data_dir: str = "data"):
        """
        Initialize the data processor.
        
        Args:
            config: Configuration object
            data_dir: Base directory for data storage
        """
        self.config = config
        self.data_dir = Path(data_dir)
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        
        # Create processed data directory
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize processing components
        self.basis_calculator = BasisCalculator()
        self.statistical_indicators = StatisticalIndicators()
        self.data_validator = DataValidator()
        self.data_collector = DataCollector(config, str(self.data_dir))
        
    def process_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        Process all raw data through the complete pipeline.
        
        Returns:
            Dictionary with asset -> processed DataFrame
        """
        self.logger.info("Starting complete data processing pipeline")
        
        try:
            # Step 1: Load raw market data
            self.logger.info("Loading raw market data")
            raw_data = self._load_raw_market_data()
            
            if not raw_data:
                self.logger.error("No raw data available for processing")
                return {}
            
            # Step 2: Calculate basis spreads
            self.logger.info("Calculating basis spreads")
            basis_data = self._calculate_basis_spreads(raw_data)
            
            if not basis_data:
                self.logger.error("Failed to calculate basis spreads")
                return {}
            
            # Step 3: Calculate statistical indicators
            self.logger.info("Calculating statistical indicators")
            processed_data = self._calculate_statistical_indicators(basis_data)
            
            # Step 4: Validate processed data
            self.logger.info("Validating processed data")
            validation_results = self.data_validator.validate_processed_data(processed_data)
            
            # Log validation results
            if validation_results['status'] == 'pass':
                self.logger.info("Data validation passed")
            else:
                self.logger.warning(f"Data validation issues: {validation_results['status']}")
            
            # Step 5: Save processed data
            self.logger.info("Saving processed data")
            self._save_processed_data(processed_data)
            
            # Step 6: Generate processing summary
            summary = self._generate_processing_summary(processed_data, validation_results)
            self._save_processing_summary(summary)
            
            self.logger.info("Data processing pipeline completed successfully")
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Error in data processing pipeline: {e}")
            return {}
    
    def process_market_data(self, raw_data: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
        """
        Process raw market data for a single exchange/asset combination.
        
        Args:
            raw_data: Dictionary with exchange -> market_type -> asset -> DataFrame
            
        Returns:
            Processed DataFrame with basis spreads and indicators
        """
        try:
            # Calculate basis spreads
            assets = self.config.get_assets()
            basis_data = self.basis_calculator.calculate_multiple_basis_spreads(raw_data, assets)
            
            # Calculate statistical indicators for each asset
            processed_data = {}
            for asset, data in basis_data.items():
                if not data.empty:
                    # Add z-scores
                    data_with_z = self.statistical_indicators.calculate_z_scores(
                        data, 'basis_spread', self.config.strategy.lookback_hours
                    )
                    
                    # Add moving averages
                    data_with_ma = self.statistical_indicators.calculate_moving_averages(
                        data_with_z, 'basis_spread'
                    )
                    
                    # Add volatility indicators
                    data_with_vol = self.statistical_indicators.calculate_volatility_indicators(
                        data_with_ma, 'basis_spread'
                    )
                    
                    # Add mean reversion indicators
                    data_complete = self.statistical_indicators.calculate_mean_reversion_indicators(
                        data_with_vol, 'basis_spread', self.config.strategy.lookback_hours
                    )
                    
                    processed_data[asset] = data_complete
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Error processing market data: {e}")
            return {}
    
    def calculate_basis_spreads(self, spot_data: pd.DataFrame, perp_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate basis spreads between spot and perpetual data.
        
        Args:
            spot_data: Spot market DataFrame
            perp_data: Perpetual futures DataFrame
            
        Returns:
            DataFrame with basis spreads
        """
        return self.basis_calculator.calculate_basis_spread(spot_data, perp_data)
    
    def calculate_z_scores(self, data: pd.DataFrame, value_column: str = 'basis_spread',
                          lookback_hours: int = 336) -> pd.DataFrame:
        """
        Calculate z-scores for basis spreads.
        
        Args:
            data: DataFrame with basis spread data
            value_column: Column to calculate z-scores for
            lookback_hours: Rolling window size
            
        Returns:
            DataFrame with z-scores
        """
        return self.statistical_indicators.calculate_z_scores(data, value_column, lookback_hours)
    
    def _load_raw_market_data(self) -> Dict[str, Dict[str, Dict[str, pd.DataFrame]]]:
        """Load all raw market data from parquet files."""
        raw_data = {}
        
        exchanges = self.config.get_exchanges()
        assets = self.config.get_assets()
        
        for exchange in exchanges:
            exchange_data = {
                'spot': {},
                'perp': {},
                'funding': {}
            }
            
            for asset in assets:
                try:
                    # Load spot data
                    spot_data = self.data_collector.load_raw_data(exchange, asset, 'spot')
                    if spot_data is not None and not spot_data.empty:
                        exchange_data['spot'][asset] = spot_data
                        self.logger.debug(f"Loaded {len(spot_data)} spot records for {asset} from {exchange}")
                    
                    # Load perpetual data
                    perp_data = self.data_collector.load_raw_data(exchange, asset, 'perp')
                    if perp_data is not None and not perp_data.empty:
                        exchange_data['perp'][asset] = perp_data
                        self.logger.debug(f"Loaded {len(perp_data)} perp records for {asset} from {exchange}")
                    
                    # Load funding data
                    funding_data = self.data_collector.load_raw_data(exchange, asset, 'funding')
                    if funding_data is not None and not funding_data.empty:
                        exchange_data['funding'][asset] = funding_data
                        self.logger.debug(f"Loaded {len(funding_data)} funding records for {asset} from {exchange}")
                
                except Exception as e:
                    self.logger.error(f"Error loading raw data for {exchange} {asset}: {e}")
                    continue
            
            raw_data[exchange] = exchange_data
        
        return raw_data
    
    def _calculate_basis_spreads(self, raw_data: Dict) -> Dict[str, pd.DataFrame]:
        """Calculate basis spreads for all assets and exchanges."""
        all_basis_data = {}
        assets = self.config.get_assets()
        
        for asset in tqdm(assets, desc="Calculating basis spreads"):
            asset_basis_data = []
            
            for exchange, exchange_data in raw_data.items():
                try:
                    spot_data = exchange_data.get('spot', {}).get(asset)
                    perp_data = exchange_data.get('perp', {}).get(asset)
                    
                    if spot_data is None or perp_data is None:
                        self.logger.warning(f"Missing data for {asset} on {exchange}")
                        continue
                    
                    if spot_data.empty or perp_data.empty:
                        self.logger.warning(f"Empty data for {asset} on {exchange}")
                        continue
                    
                    # Calculate basis spread
                    basis_data = self.basis_calculator.calculate_basis_spread(spot_data, perp_data)
                    
                    if not basis_data.empty:
                        basis_data['exchange'] = exchange
                        basis_data['asset'] = asset
                        asset_basis_data.append(basis_data)
                        
                        self.logger.debug(f"Calculated {len(basis_data)} basis spreads for {asset} on {exchange}")
                
                except Exception as e:
                    self.logger.error(f"Error calculating basis for {asset} on {exchange}: {e}")
                    continue
            
            if asset_basis_data:
                # Combine data from all exchanges for this asset
                combined_data = pd.concat(asset_basis_data, ignore_index=True)
                combined_data = combined_data.sort_values('datetime')
                all_basis_data[asset] = combined_data
                
                self.logger.info(f"Combined {len(combined_data)} basis spread records for {asset}")
        
        return all_basis_data
    
    def _calculate_statistical_indicators(self, basis_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Calculate statistical indicators for all assets."""
        processed_data = {}
        
        for asset, data in tqdm(basis_data.items(), desc="Calculating indicators"):
            try:
                if data.empty:
                    self.logger.warning(f"Empty basis data for {asset}")
                    continue
                
                self.logger.info(f"Processing statistical indicators for {asset}")
                
                # Calculate z-scores
                data_with_z = self.statistical_indicators.calculate_z_scores(
                    data, 'basis_spread', self.config.strategy.lookback_hours
                )
                
                # Calculate moving averages
                data_with_ma = self.statistical_indicators.calculate_moving_averages(
                    data_with_z, 'basis_spread'
                )
                
                # Calculate volatility indicators
                data_with_vol = self.statistical_indicators.calculate_volatility_indicators(
                    data_with_ma, 'basis_spread'
                )
                
                # Calculate momentum indicators
                data_with_momentum = self.statistical_indicators.calculate_momentum_indicators(
                    data_with_vol, 'basis_spread'
                )
                
                # Calculate mean reversion indicators
                data_complete = self.statistical_indicators.calculate_mean_reversion_indicators(
                    data_with_momentum, 'basis_spread', self.config.strategy.lookback_hours
                )
                
                processed_data[asset] = data_complete
                
                # Log processing statistics
                valid_z_scores = data_complete['z_score'].dropna()
                if not valid_z_scores.empty:
                    self.logger.info(f"{asset}: {len(valid_z_scores)} valid z-scores, "
                                   f"range: [{valid_z_scores.min():.2f}, {valid_z_scores.max():.2f}]")
                
            except Exception as e:
                self.logger.error(f"Error processing indicators for {asset}: {e}")
                processed_data[asset] = data  # Return original data if processing fails
        
        return processed_data
    
    def _save_processed_data(self, processed_data: Dict[str, pd.DataFrame]) -> None:
        """Save processed data to parquet files."""
        try:
            for asset, data in processed_data.items():
                if not data.empty:
                    # Clean asset name for filename
                    asset_clean = asset.replace('/', '_').replace(':', '_')
                    filename = f"{asset_clean}_processed.parquet"
                    filepath = self.processed_data_dir / filename
                    
                    # Save to parquet
                    data.to_parquet(filepath, index=False)
                    self.logger.info(f"Saved {len(data)} processed records for {asset} to {filepath}")
            
            # Save combined dataset
            if processed_data:
                combined_data = []
                for asset, data in processed_data.items():
                    asset_data = data.copy()
                    asset_data['asset'] = asset
                    combined_data.append(asset_data)
                
                if combined_data:
                    all_data = pd.concat(combined_data, ignore_index=True)
                    combined_filepath = self.processed_data_dir / "all_processed_data.parquet"
                    all_data.to_parquet(combined_filepath, index=False)
                    self.logger.info(f"Saved combined dataset with {len(all_data)} records")
        
        except Exception as e:
            self.logger.error(f"Error saving processed data: {e}")
    
    def _generate_processing_summary(self, processed_data: Dict[str, pd.DataFrame],
                                   validation_results: Dict) -> Dict:
        """Generate summary of processing results."""
        summary = {
            'processing_timestamp': datetime.now().isoformat(),
            'config_parameters': self.config.get_strategy_params(),
            'assets_processed': list(processed_data.keys()),
            'total_records': sum(len(data) for data in processed_data.values()),
            'validation_status': validation_results['status'],
            'asset_statistics': {}
        }
        
        # Calculate statistics for each asset
        for asset, data in processed_data.items():
            if not data.empty and 'z_score' in data.columns:
                z_scores = data['z_score'].dropna()
                basis_spreads = data['basis_spread'].dropna()
                
                asset_stats = {
                    'record_count': len(data),
                    'valid_z_scores': len(z_scores),
                    'date_range': [
                        data['datetime'].min().isoformat() if 'datetime' in data.columns else None,
                        data['datetime'].max().isoformat() if 'datetime' in data.columns else None
                    ]
                }
                
                if not z_scores.empty:
                    asset_stats.update({
                        'z_score_mean': float(z_scores.mean()),
                        'z_score_std': float(z_scores.std()),
                        'z_score_min': float(z_scores.min()),
                        'z_score_max': float(z_scores.max()),
                        'extreme_z_count': int((abs(z_scores) > 2.0).sum())
                    })
                
                if not basis_spreads.empty:
                    asset_stats.update({
                        'basis_spread_mean': float(basis_spreads.mean()),
                        'basis_spread_std': float(basis_spreads.std()),
                        'basis_spread_min': float(basis_spreads.min()),
                        'basis_spread_max': float(basis_spreads.max())
                    })
                
                summary['asset_statistics'][asset] = asset_stats
        
        return summary
    
    def _save_processing_summary(self, summary: Dict) -> None:
        """Save processing summary to JSON file."""
        try:
            import json
            
            summary_filepath = self.processed_data_dir / "processing_summary.json"
            
            with open(summary_filepath, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            self.logger.info(f"Saved processing summary to {summary_filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving processing summary: {e}")
    
    def load_processed_data(self, asset: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Load processed data from parquet files.
        
        Args:
            asset: Specific asset to load, or None for all assets
            
        Returns:
            Dictionary with asset -> processed DataFrame
        """
        processed_data = {}
        
        try:
            if asset:
                # Load specific asset
                asset_clean = asset.replace('/', '_').replace(':', '_')
                filename = f"{asset_clean}_processed.parquet"
                filepath = self.processed_data_dir / filename
                
                if filepath.exists():
                    data = pd.read_parquet(filepath)
                    processed_data[asset] = data
                    self.logger.info(f"Loaded {len(data)} processed records for {asset}")
                else:
                    self.logger.warning(f"Processed data file not found: {filepath}")
            
            else:
                # Load all assets
                for parquet_file in self.processed_data_dir.glob("*_processed.parquet"):
                    try:
                        data = pd.read_parquet(parquet_file)
                        
                        # Extract asset name from filename
                        asset_name = parquet_file.stem.replace('_processed', '').replace('_', '/')
                        processed_data[asset_name] = data
                        
                        self.logger.debug(f"Loaded {len(data)} records for {asset_name}")
                        
                    except Exception as e:
                        self.logger.error(f"Error loading {parquet_file}: {e}")
        
        except Exception as e:
            self.logger.error(f"Error loading processed data: {e}")
        
        return processed_data
    
    def get_processing_summary(self) -> Optional[Dict]:
        """Load and return processing summary."""
        try:
            import json
            
            summary_filepath = self.processed_data_dir / "processing_summary.json"
            
            if summary_filepath.exists():
                with open(summary_filepath, 'r') as f:
                    summary = json.load(f)
                return summary
            else:
                self.logger.warning("Processing summary file not found")
                return None
                
        except Exception as e:
            self.logger.error(f"Error loading processing summary: {e}")
            return None