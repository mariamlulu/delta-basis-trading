"""
Pipeline validation system for end-to-end data quality assurance.

This module provides comprehensive validation for the complete
trading system pipeline from data collection to final results.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging
from pathlib import Path
import json

from processing.data_validator import DataValidator
from config import Config


class PipelineValidator:
    """
    Comprehensive pipeline validation system.
    
    This class validates data quality and integrity throughout
    the complete trading system pipeline.
    """
    
    def __init__(self, config: Config):
        """
        Initialize pipeline validator.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.data_validator = DataValidator()
        
        # Validation thresholds
        self.thresholds = {
            'min_data_points': 1000,
            'max_missing_pct': 5.0,
            'max_price_change_pct': 50.0,
            'min_correlation': 0.95,
            'max_z_score': 10.0,
            'min_signal_rate': 0.1,
            'max_signal_rate': 20.0
        }
    
    def validate_complete_pipeline(self, raw_data: Dict, processed_data: Dict,
                                 signals: Dict, backtest_results: Any) -> Dict:
        """
        Validate the complete pipeline from raw data to results.
        
        Args:
            raw_data: Raw market data
            processed_data: Processed data with indicators
            signals: Generated trading signals
            backtest_results: Backtesting results
            
        Returns:
            Comprehensive validation report
        """
        validation_report = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'pass',
            'pipeline_stages': {},
            'critical_issues': [],
            'warnings': [],
            'recommendations': []
        }
        
        try:
            self.logger.info("Starting comprehensive pipeline validation")
            
            # Stage 1: Raw Data Validation
            raw_validation = self._validate_raw_data(raw_data)
            validation_report['pipeline_stages']['raw_data'] = raw_validation
            
            # Stage 2: Processed Data Validation
            processed_validation = self._validate_processed_data(processed_data)
            validation_report['pipeline_stages']['processed_data'] = processed_validation
            
            # Stage 3: Signal Validation
            signal_validation = self._validate_signals(signals, processed_data)
            validation_report['pipeline_stages']['signals'] = signal_validation
            
            # Stage 4: Backtest Results Validation
            backtest_validation = self._validate_backtest_results(backtest_results)
            validation_report['pipeline_stages']['backtest_results'] = backtest_validation
            
            # Stage 5: Cross-Stage Consistency
            consistency_validation = self._validate_cross_stage_consistency(
                raw_data, processed_data, signals, backtest_results
            )
            validation_report['pipeline_stages']['consistency'] = consistency_validation
            
            # Aggregate results
            self._aggregate_validation_results(validation_report)
            
            self.logger.info(f"Pipeline validation completed: {validation_report['overall_status']}")
            return validation_report
            
        except Exception as e:
            self.logger.error(f"Pipeline validation failed: {e}")
            validation_report['overall_status'] = 'error'
            validation_report['critical_issues'].append(f"Validation error: {str(e)}")
            return validation_report
    
    def _validate_raw_data(self, raw_data: Dict) -> Dict:
        """Validate raw market data quality."""
        validation = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'metrics': {}
        }
        
        try:
            if not raw_data:
                validation['status'] = 'fail'
                validation['issues'].append("No raw data available")
                return validation
            
            total_records = 0
            exchange_counts = {}
            asset_counts = {}
            
            for exchange, exchange_data in raw_data.items():
                exchange_records = 0
                
                for market_type, market_data in exchange_data.items():
                    for asset, asset_data in market_data.items():
                        if asset_data is not None and not asset_data.empty:
                            records = len(asset_data)
                            total_records += records
                            exchange_records += records
                            
                            # Track counts
                            if exchange not in exchange_counts:
                                exchange_counts[exchange] = 0
                            exchange_counts[exchange] += records
                            
                            if asset not in asset_counts:
                                asset_counts[asset] = 0
                            asset_counts[asset] += records
                            
                            # Validate individual dataset
                            dataset_validation = self.data_validator.validate_ohlcv_data(
                                asset_data, f"{exchange}_{asset}_{market_type}"
                            )
                            
                            if dataset_validation['status'] == 'fail':
                                validation['issues'].extend(dataset_validation['issues'])
                            
                            if dataset_validation['warnings']:
                                validation['warnings'].extend(dataset_validation['warnings'])
                            
                            # Check minimum data requirements
                            if records < self.thresholds['min_data_points']:
                                validation['warnings'].append(
                                    f"Low data count for {exchange}_{asset}_{market_type}: {records}"
                                )
            
            validation['metrics'] = {
                'total_records': total_records,
                'exchange_counts': exchange_counts,
                'asset_counts': asset_counts,
                'exchanges': len(exchange_counts),
                'assets': len(asset_counts)
            }
            
            # Check overall data sufficiency
            if total_records < self.thresholds['min_data_points'] * len(self.config.get_assets()):
                validation['status'] = 'fail'
                validation['issues'].append(f"Insufficient total data: {total_records}")
            
            return validation
            
        except Exception as e:
            validation['status'] = 'error'
            validation['issues'].append(f"Raw data validation error: {str(e)}")
            return validation
    
    def _validate_processed_data(self, processed_data: Dict) -> Dict:
        """Validate processed data quality and indicators."""
        validation = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'metrics': {}
        }
        
        try:
            if not processed_data:
                validation['status'] = 'fail'
                validation['issues'].append("No processed data available")
                return validation
            
            asset_metrics = {}
            
            for asset, data in processed_data.items():
                if data.empty:
                    validation['issues'].append(f"Empty processed data for {asset}")
                    continue
                
                asset_validation = {
                    'records': len(data),
                    'columns': list(data.columns),
                    'issues': [],
                    'warnings': []
                }
                
                # Check required columns
                required_columns = ['datetime', 'basis_spread', 'z_score']
                missing_columns = [col for col in required_columns if col not in data.columns]
                
                if missing_columns:
                    asset_validation['issues'].append(f"Missing columns: {missing_columns}")
                    validation['status'] = 'fail'
                
                # Validate z-scores
                if 'z_score' in data.columns:
                    z_scores = data['z_score'].dropna()
                    if not z_scores.empty:
                        extreme_z = (abs(z_scores) > self.thresholds['max_z_score']).sum()
                        if extreme_z > 0:
                            asset_validation['warnings'].append(
                                f"Extreme z-scores found: {extreme_z}"
                            )
                        
                        # Check z-score distribution
                        z_mean = z_scores.mean()
                        z_std = z_scores.std()
                        
                        if abs(z_mean) > 0.1:
                            asset_validation['warnings'].append(
                                f"Z-score mean not near zero: {z_mean:.3f}"
                            )
                        
                        if abs(z_std - 1.0) > 0.2:
                            asset_validation['warnings'].append(
                                f"Z-score std not near 1.0: {z_std:.3f}"
                            )
                        
                        asset_validation['z_score_stats'] = {
                            'mean': z_mean,
                            'std': z_std,
                            'min': z_scores.min(),
                            'max': z_scores.max(),
                            'extreme_count': extreme_z
                        }
                
                # Validate basis spreads
                if 'basis_spread' in data.columns:
                    basis_spreads = data['basis_spread'].dropna()
                    if not basis_spreads.empty:
                        asset_validation['basis_stats'] = {
                            'mean': basis_spreads.mean(),
                            'std': basis_spreads.std(),
                            'min': basis_spreads.min(),
                            'max': basis_spreads.max()
                        }
                
                # Check data completeness
                null_counts = data.isnull().sum()
                total_nulls = null_counts.sum()
                null_pct = (total_nulls / (len(data) * len(data.columns))) * 100
                
                if null_pct > self.thresholds['max_missing_pct']:
                    asset_validation['warnings'].append(
                        f"High missing data percentage: {null_pct:.1f}%"
                    )
                
                asset_validation['null_percentage'] = null_pct
                asset_metrics[asset] = asset_validation
                
                # Aggregate issues and warnings
                validation['issues'].extend(asset_validation['issues'])
                validation['warnings'].extend(asset_validation['warnings'])
            
            validation['metrics']['asset_metrics'] = asset_metrics
            
            return validation
            
        except Exception as e:
            validation['status'] = 'error'
            validation['issues'].append(f"Processed data validation error: {str(e)}")
            return validation
    
    def _validate_signals(self, signals: Dict, processed_data: Dict) -> Dict:
        """Validate trading signals quality and consistency."""
        validation = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'metrics': {}
        }
        
        try:
            if not signals:
                validation['status'] = 'fail'
                validation['issues'].append("No signals generated")
                return validation
            
            total_signals = 0
            signal_metrics = {}
            
            for asset, asset_signals in signals.items():
                if not asset_signals:
                    validation['warnings'].append(f"No signals for {asset}")
                    continue
                
                signal_count = len(asset_signals)
                total_signals += signal_count
                
                # Calculate signal rates
                if asset in processed_data and not processed_data[asset].empty:
                    data_points = len(processed_data[asset])
                    signal_rate = (signal_count / data_points) * 100
                    
                    # Check signal rate bounds
                    if signal_rate < self.thresholds['min_signal_rate']:
                        validation['warnings'].append(
                            f"Low signal rate for {asset}: {signal_rate:.2f}%"
                        )
                    elif signal_rate > self.thresholds['max_signal_rate']:
                        validation['warnings'].append(
                            f"High signal rate for {asset}: {signal_rate:.2f}%"
                        )
                    
                    signal_metrics[asset] = {
                        'signal_count': signal_count,
                        'data_points': data_points,
                        'signal_rate_pct': signal_rate
                    }
                
                # Validate signal timing
                timestamps = [s.timestamp for s in asset_signals]
                if timestamps != sorted(timestamps):
                    validation['issues'].append(f"Signals not chronologically ordered for {asset}")
                    validation['status'] = 'fail'
                
                # Check signal types distribution
                signal_types = {}
                for signal in asset_signals:
                    signal_type = signal.signal_type.value
                    signal_types[signal_type] = signal_types.get(signal_type, 0) + 1
                
                signal_metrics[asset]['signal_types'] = signal_types
                
                # Validate entry/exit balance
                entry_signals = signal_types.get('entry_long', 0) + signal_types.get('entry_short', 0)
                exit_signals = (signal_types.get('exit', 0) + 
                              signal_types.get('stop_loss', 0) + 
                              signal_types.get('time_exit', 0))
                
                if abs(entry_signals - exit_signals) > 1:
                    validation['warnings'].append(
                        f"Unbalanced entry/exit signals for {asset}: {entry_signals} entries, {exit_signals} exits"
                    )
            
            validation['metrics'] = {
                'total_signals': total_signals,
                'asset_metrics': signal_metrics
            }
            
            if total_signals == 0:
                validation['status'] = 'fail'
                validation['issues'].append("No signals generated across all assets")
            
            return validation
            
        except Exception as e:
            validation['status'] = 'error'
            validation['issues'].append(f"Signal validation error: {str(e)}")
            return validation
    
    def _validate_backtest_results(self, backtest_results: Any) -> Dict:
        """Validate backtesting results quality and consistency."""
        validation = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'metrics': {}
        }
        
        try:
            if not backtest_results:
                validation['status'] = 'fail'
                validation['issues'].append("No backtest results available")
                return validation
            
            # Validate equity curve
            if backtest_results.equity_curve.empty:
                validation['status'] = 'fail'
                validation['issues'].append("Empty equity curve")
            else:
                equity_curve = backtest_results.equity_curve
                
                # Check for NAV consistency
                if 'nav' in equity_curve.columns:
                    nav_values = equity_curve['nav']
                    
                    # Check for negative NAV
                    if (nav_values < 0).any():
                        validation['issues'].append("Negative NAV values found")
                        validation['status'] = 'fail'
                    
                    # Check for extreme NAV changes
                    nav_changes = nav_values.pct_change().abs()
                    extreme_changes = (nav_changes > 0.5).sum()  # >50% change
                    
                    if extreme_changes > 0:
                        validation['warnings'].append(
                            f"Extreme NAV changes found: {extreme_changes}"
                        )
                    
                    validation['metrics']['nav_stats'] = {
                        'initial': nav_values.iloc[0],
                        'final': nav_values.iloc[-1],
                        'min': nav_values.min(),
                        'max': nav_values.max(),
                        'extreme_changes': extreme_changes
                    }
            
            # Validate trades
            if backtest_results.trades.empty:
                validation['warnings'].append("No trades executed")
            else:
                trades = backtest_results.trades
                
                # Check trade data consistency
                required_trade_columns = ['timestamp', 'asset', 'action']
                missing_trade_columns = [col for col in required_trade_columns 
                                       if col not in trades.columns]
                
                if missing_trade_columns:
                    validation['issues'].append(
                        f"Missing trade columns: {missing_trade_columns}"
                    )
                    validation['status'] = 'fail'
                
                validation['metrics']['trade_count'] = len(trades)
            
            # Validate positions
            if not backtest_results.positions.empty:
                positions = backtest_results.positions
                
                # Check position data
                if 'pnl' in positions.columns:
                    pnls = positions['pnl']
                    validation['metrics']['position_stats'] = {
                        'total_positions': len(positions),
                        'total_pnl': pnls.sum(),
                        'avg_pnl': pnls.mean(),
                        'winning_positions': (pnls > 0).sum(),
                        'losing_positions': (pnls < 0).sum()
                    }
            
            return validation
            
        except Exception as e:
            validation['status'] = 'error'
            validation['issues'].append(f"Backtest validation error: {str(e)}")
            return validation
    
    def _validate_cross_stage_consistency(self, raw_data: Dict, processed_data: Dict,
                                        signals: Dict, backtest_results: Any) -> Dict:
        """Validate consistency across pipeline stages."""
        validation = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'metrics': {}
        }
        
        try:
            # Check asset consistency
            raw_assets = set()
            if raw_data:
                for exchange_data in raw_data.values():
                    for market_data in exchange_data.values():
                        raw_assets.update(market_data.keys())
            
            processed_assets = set(processed_data.keys()) if processed_data else set()
            signal_assets = set(signals.keys()) if signals else set()
            
            # Asset consistency checks
            if processed_assets - raw_assets:
                validation['warnings'].append(
                    f"Processed assets not in raw data: {processed_assets - raw_assets}"
                )
            
            if signal_assets - processed_assets:
                validation['warnings'].append(
                    f"Signal assets not in processed data: {signal_assets - processed_assets}"
                )
            
            validation['metrics']['asset_consistency'] = {
                'raw_assets': list(raw_assets),
                'processed_assets': list(processed_assets),
                'signal_assets': list(signal_assets)
            }
            
            # Check data volume consistency
            if processed_data and signals:
                for asset in processed_assets & signal_assets:
                    processed_records = len(processed_data[asset])
                    signal_count = len(signals[asset])
                    
                    # Signals should be much less than data points
                    if signal_count > processed_records * 0.5:
                        validation['warnings'].append(
                            f"Unusually high signal density for {asset}: "
                            f"{signal_count} signals from {processed_records} data points"
                        )
            
            return validation
            
        except Exception as e:
            validation['status'] = 'error'
            validation['issues'].append(f"Consistency validation error: {str(e)}")
            return validation
    
    def _aggregate_validation_results(self, validation_report: Dict) -> None:
        """Aggregate validation results across all stages."""
        try:
            all_issues = []
            all_warnings = []
            
            # Collect issues and warnings from all stages
            for stage_name, stage_results in validation_report['pipeline_stages'].items():
                if stage_results.get('issues'):
                    all_issues.extend([f"{stage_name}: {issue}" for issue in stage_results['issues']])
                
                if stage_results.get('warnings'):
                    all_warnings.extend([f"{stage_name}: {warning}" for warning in stage_results['warnings']])
                
                # Check stage status
                if stage_results.get('status') in ['fail', 'error']:
                    validation_report['overall_status'] = 'fail'
            
            # Set overall status
            if validation_report['overall_status'] == 'pass' and all_warnings:
                validation_report['overall_status'] = 'warning'
            
            validation_report['critical_issues'] = all_issues
            validation_report['warnings'] = all_warnings
            
            # Generate recommendations
            recommendations = []
            
            if all_issues:
                recommendations.append("Address critical issues before proceeding with live trading")
            
            if all_warnings:
                recommendations.append("Review warnings and consider parameter adjustments")
            
            if not all_issues and not all_warnings:
                recommendations.append("Pipeline validation passed - system ready for operation")
            
            validation_report['recommendations'] = recommendations
            
        except Exception as e:
            self.logger.error(f"Error aggregating validation results: {e}")
            validation_report['overall_status'] = 'error'
    
    def save_validation_report(self, validation_report: Dict, filepath: str) -> None:
        """Save validation report to file."""
        try:
            with open(filepath, 'w') as f:
                json.dump(validation_report, f, indent=2, default=str)
            
            self.logger.info(f"Validation report saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving validation report: {e}")
    
    def generate_validation_summary(self, validation_report: Dict) -> str:
        """Generate human-readable validation summary."""
        try:
            lines = []
            lines.append("=" * 60)
            lines.append("PIPELINE VALIDATION SUMMARY")
            lines.append("=" * 60)
            
            lines.append(f"Overall Status: {validation_report['overall_status'].upper()}")
            lines.append(f"Validation Time: {validation_report['timestamp']}")
            lines.append("")
            
            # Stage results
            lines.append("Stage Results:")
            for stage_name, stage_results in validation_report['pipeline_stages'].items():
                status = stage_results.get('status', 'unknown')
                lines.append(f"  {stage_name}: {status.upper()}")
            lines.append("")
            
            # Issues
            if validation_report['critical_issues']:
                lines.append("Critical Issues:")
                for issue in validation_report['critical_issues']:
                    lines.append(f"  - {issue}")
                lines.append("")
            
            # Warnings
            if validation_report['warnings']:
                lines.append("Warnings:")
                for warning in validation_report['warnings'][:10]:  # Limit to 10
                    lines.append(f"  - {warning}")
                if len(validation_report['warnings']) > 10:
                    lines.append(f"  ... and {len(validation_report['warnings']) - 10} more warnings")
                lines.append("")
            
            # Recommendations
            if validation_report['recommendations']:
                lines.append("Recommendations:")
                for rec in validation_report['recommendations']:
                    lines.append(f"  - {rec}")
                lines.append("")
            
            lines.append("=" * 60)
            
            return "\n".join(lines)
            
        except Exception as e:
            return f"Error generating validation summary: {str(e)}"