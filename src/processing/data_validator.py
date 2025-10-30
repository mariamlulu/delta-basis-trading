"""
Data validation module for the Delta Basis Trading System.

This module provides comprehensive data validation functionality
to ensure data quality and integrity throughout the processing pipeline.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging


class DataValidator:
    """
    Comprehensive data validator for market data and processed results.
    
    This class provides validation methods to ensure data quality,
    detect anomalies, and verify data integrity throughout the
    processing pipeline.
    """
    
    def __init__(self):
        """Initialize the data validator."""
        self.logger = logging.getLogger(__name__)
    
    def validate_ohlcv_data(self, data: pd.DataFrame, symbol: str = "Unknown") -> Dict:
        """
        Validate OHLCV market data.
        
        Args:
            data: DataFrame with OHLCV data
            symbol: Symbol name for logging
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'symbol': symbol,
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'record_count': len(data) if not data.empty else 0,
            'checks': {}
        }
        
        try:
            if data.empty:
                validation_results['status'] = 'fail'
                validation_results['issues'].append("Data is empty")
                return validation_results
            
            # Check required columns
            required_columns = ['open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                validation_results['status'] = 'fail'
                validation_results['issues'].append(f"Missing columns: {missing_columns}")
                return validation_results
            
            # Check for null values
            null_counts = data[required_columns].isnull().sum()
            if null_counts.any():
                validation_results['warnings'].append(f"Null values found: {null_counts.to_dict()}")
            
            validation_results['checks']['null_values'] = null_counts.to_dict()
            
            # Check for non-positive prices
            price_columns = ['open', 'high', 'low', 'close']
            for col in price_columns:
                non_positive = (data[col] <= 0).sum()
                if non_positive > 0:
                    validation_results['status'] = 'fail'
                    validation_results['issues'].append(f"Non-positive {col} prices: {non_positive}")
                
                validation_results['checks'][f'{col}_non_positive'] = non_positive
            
            # Check OHLC relationships
            invalid_high = (data['high'] < data['low']).sum()
            invalid_open = ((data['high'] < data['open']) | (data['low'] > data['open'])).sum()
            invalid_close = ((data['high'] < data['close']) | (data['low'] > data['close'])).sum()
            
            validation_results['checks']['invalid_high_low'] = invalid_high
            validation_results['checks']['invalid_open'] = invalid_open
            validation_results['checks']['invalid_close'] = invalid_close
            
            if invalid_high > 0:
                validation_results['status'] = 'fail'
                validation_results['issues'].append(f"Invalid high < low: {invalid_high}")
            
            if invalid_open > 0:
                validation_results['warnings'].append(f"Invalid open prices: {invalid_open}")
            
            if invalid_close > 0:
                validation_results['warnings'].append(f"Invalid close prices: {invalid_close}")
            
            # Check for extreme price movements
            for col in price_columns:
                price_changes = data[col].pct_change().abs()
                extreme_changes = (price_changes > 0.5).sum()  # >50% change
                
                validation_results['checks'][f'{col}_extreme_changes'] = extreme_changes
                
                if extreme_changes > 0:
                    validation_results['warnings'].append(
                        f"Extreme {col} price changes (>50%): {extreme_changes}"
                    )
            
            # Check volume
            zero_volume = (data['volume'] == 0).sum()
            negative_volume = (data['volume'] < 0).sum()
            
            validation_results['checks']['zero_volume'] = zero_volume
            validation_results['checks']['negative_volume'] = negative_volume
            
            if negative_volume > 0:
                validation_results['status'] = 'fail'
                validation_results['issues'].append(f"Negative volume: {negative_volume}")
            
            if zero_volume > len(data) * 0.1:  # More than 10% zero volume
                validation_results['warnings'].append(f"High zero volume count: {zero_volume}")
            
            # Check timestamp continuity if datetime column exists
            if 'datetime' in data.columns:
                timestamp_issues = self._validate_timestamps(data)
                validation_results['checks']['timestamp_issues'] = timestamp_issues
                
                if timestamp_issues['gaps'] > 0:
                    validation_results['warnings'].append(
                        f"Timestamp gaps found: {timestamp_issues['gaps']}"
                    )
            
            return validation_results
            
        except Exception as e:
            validation_results['status'] = 'error'
            validation_results['issues'].append(f"Validation error: {str(e)}")
            return validation_results
    
    def validate_basis_data(self, data: pd.DataFrame, asset: str = "Unknown") -> Dict:
        """
        Validate basis spread data.
        
        Args:
            data: DataFrame with basis spread data
            asset: Asset name for logging
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'asset': asset,
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'record_count': len(data) if not data.empty else 0,
            'checks': {}
        }
        
        try:
            if data.empty:
                validation_results['status'] = 'fail'
                validation_results['issues'].append("Basis data is empty")
                return validation_results
            
            # Check required columns
            required_columns = ['spot_price', 'perp_price', 'basis_spread']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                validation_results['status'] = 'fail'
                validation_results['issues'].append(f"Missing columns: {missing_columns}")
                return validation_results
            
            # Validate price consistency
            calculated_spread = data['perp_price'] - data['spot_price']
            spread_diff = abs(calculated_spread - data['basis_spread'])
            inconsistent_spreads = (spread_diff > 0.01).sum()  # Allow small rounding errors
            
            validation_results['checks']['inconsistent_spreads'] = inconsistent_spreads
            
            if inconsistent_spreads > 0:
                validation_results['warnings'].append(
                    f"Inconsistent basis spread calculations: {inconsistent_spreads}"
                )
            
            # Check for extreme basis spreads
            if 'basis_spread_pct' in data.columns:
                extreme_spreads = (abs(data['basis_spread_pct']) > 10).sum()  # >10%
                validation_results['checks']['extreme_spreads_pct'] = extreme_spreads
                
                if extreme_spreads > 0:
                    validation_results['warnings'].append(
                        f"Extreme basis spreads (>10%): {extreme_spreads}"
                    )
            
            # Validate z-scores if present
            if 'z_score' in data.columns:
                z_score_issues = self._validate_z_scores(data)
                validation_results['checks']['z_score_issues'] = z_score_issues
                
                if z_score_issues['extreme_count'] > len(data) * 0.05:  # >5% extreme
                    validation_results['warnings'].append(
                        f"High number of extreme z-scores: {z_score_issues['extreme_count']}"
                    )
            
            return validation_results
            
        except Exception as e:
            validation_results['status'] = 'error'
            validation_results['issues'].append(f"Validation error: {str(e)}")
            return validation_results
    
    def validate_processed_data(self, data: Dict[str, pd.DataFrame]) -> Dict:
        """
        Validate complete processed dataset.
        
        Args:
            data: Dictionary with asset -> processed DataFrame
            
        Returns:
            Dictionary with comprehensive validation results
        """
        overall_results = {
            'status': 'pass',
            'total_assets': len(data),
            'asset_results': {},
            'summary': {
                'passed': 0,
                'warnings': 0,
                'failed': 0,
                'errors': 0
            }
        }
        
        for asset, asset_data in data.items():
            self.logger.info(f"Validating processed data for {asset}")
            
            # Validate basis data
            basis_results = self.validate_basis_data(asset_data, asset)
            
            # Additional processed data checks
            processed_checks = self._validate_processed_indicators(asset_data)
            basis_results['checks'].update(processed_checks)
            
            overall_results['asset_results'][asset] = basis_results
            
            # Update summary
            if basis_results['status'] == 'pass':
                if basis_results['warnings']:
                    overall_results['summary']['warnings'] += 1
                else:
                    overall_results['summary']['passed'] += 1
            elif basis_results['status'] == 'fail':
                overall_results['summary']['failed'] += 1
                overall_results['status'] = 'fail'
            else:  # error
                overall_results['summary']['errors'] += 1
                overall_results['status'] = 'error'
        
        return overall_results
    
    def _validate_timestamps(self, data: pd.DataFrame) -> Dict:
        """Validate timestamp continuity and consistency."""
        issues = {
            'gaps': 0,
            'duplicates': 0,
            'out_of_order': 0,
            'future_dates': 0
        }
        
        try:
            if 'datetime' not in data.columns:
                return issues
            
            timestamps = pd.to_datetime(data['datetime'])
            
            # Check for duplicates
            issues['duplicates'] = timestamps.duplicated().sum()
            
            # Check for out-of-order timestamps
            issues['out_of_order'] = (timestamps.diff() < pd.Timedelta(0)).sum()
            
            # Check for future dates
            now = datetime.now()
            issues['future_dates'] = (timestamps > now).sum()
            
            # Check for gaps (assuming hourly data)
            if len(timestamps) > 1:
                time_diffs = timestamps.diff().dropna()
                expected_diff = pd.Timedelta(hours=1)
                tolerance = pd.Timedelta(minutes=5)
                
                large_gaps = abs(time_diffs - expected_diff) > tolerance
                issues['gaps'] = large_gaps.sum()
            
        except Exception as e:
            self.logger.error(f"Error validating timestamps: {e}")
        
        return issues
    
    def _validate_z_scores(self, data: pd.DataFrame) -> Dict:
        """Validate z-score calculations."""
        issues = {
            'null_count': 0,
            'infinite_count': 0,
            'extreme_count': 0,
            'mean_close_to_zero': True,
            'std_close_to_one': True
        }
        
        try:
            if 'z_score' not in data.columns:
                return issues
            
            z_scores = data['z_score'].dropna()
            
            if z_scores.empty:
                issues['null_count'] = len(data)
                return issues
            
            # Check for null and infinite values
            issues['null_count'] = data['z_score'].isnull().sum()
            issues['infinite_count'] = np.isinf(z_scores).sum()
            
            # Check for extreme z-scores (>5 standard deviations)
            issues['extreme_count'] = (abs(z_scores) > 5).sum()
            
            # Check statistical properties
            z_mean = z_scores.mean()
            z_std = z_scores.std()
            
            issues['mean_close_to_zero'] = abs(z_mean) < 0.1
            issues['std_close_to_one'] = abs(z_std - 1) < 0.2
            
        except Exception as e:
            self.logger.error(f"Error validating z-scores: {e}")
        
        return issues
    
    def _validate_processed_indicators(self, data: pd.DataFrame) -> Dict:
        """Validate processed indicators and derived columns."""
        checks = {}
        
        try:
            # Check for required processed columns
            expected_columns = [
                'z_score', 'rolling_mean', 'rolling_std',
                'basis_spread', 'basis_spread_pct'
            ]
            
            for col in expected_columns:
                if col in data.columns:
                    null_count = data[col].isnull().sum()
                    infinite_count = np.isinf(data[col]).sum() if data[col].dtype in ['float64', 'float32'] else 0
                    
                    checks[f'{col}_null_count'] = null_count
                    checks[f'{col}_infinite_count'] = infinite_count
            
            # Validate statistical relationships
            if all(col in data.columns for col in ['basis_spread', 'rolling_mean', 'rolling_std', 'z_score']):
                # Check z-score calculation consistency
                calculated_z = (data['basis_spread'] - data['rolling_mean']) / data['rolling_std']
                z_diff = abs(calculated_z - data['z_score']).dropna()
                
                if not z_diff.empty:
                    inconsistent_z = (z_diff > 0.01).sum()
                    checks['inconsistent_z_scores'] = inconsistent_z
            
            # Check for data completeness
            total_records = len(data)
            if total_records > 0:
                for col in data.columns:
                    if data[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                        completeness = (1 - data[col].isnull().sum() / total_records) * 100
                        checks[f'{col}_completeness_pct'] = completeness
            
        except Exception as e:
            self.logger.error(f"Error validating processed indicators: {e}")
        
        return checks
    
    def generate_validation_report(self, validation_results: Dict) -> str:
        """
        Generate a human-readable validation report.
        
        Args:
            validation_results: Results from validation methods
            
        Returns:
            Formatted validation report string
        """
        try:
            report_lines = []
            report_lines.append("=" * 60)
            report_lines.append("DATA VALIDATION REPORT")
            report_lines.append("=" * 60)
            
            if 'total_assets' in validation_results:
                # Multi-asset validation report
                summary = validation_results['summary']
                report_lines.append(f"Total Assets: {validation_results['total_assets']}")
                report_lines.append(f"Passed: {summary['passed']}")
                report_lines.append(f"Warnings: {summary['warnings']}")
                report_lines.append(f"Failed: {summary['failed']}")
                report_lines.append(f"Errors: {summary['errors']}")
                report_lines.append("")
                
                for asset, results in validation_results['asset_results'].items():
                    report_lines.append(f"Asset: {asset}")
                    report_lines.append(f"  Status: {results['status']}")
                    report_lines.append(f"  Records: {results['record_count']}")
                    
                    if results['issues']:
                        report_lines.append("  Issues:")
                        for issue in results['issues']:
                            report_lines.append(f"    - {issue}")
                    
                    if results['warnings']:
                        report_lines.append("  Warnings:")
                        for warning in results['warnings']:
                            report_lines.append(f"    - {warning}")
                    
                    report_lines.append("")
            
            else:
                # Single dataset validation report
                report_lines.append(f"Status: {validation_results['status']}")
                report_lines.append(f"Records: {validation_results['record_count']}")
                
                if validation_results['issues']:
                    report_lines.append("\nIssues:")
                    for issue in validation_results['issues']:
                        report_lines.append(f"  - {issue}")
                
                if validation_results['warnings']:
                    report_lines.append("\nWarnings:")
                    for warning in validation_results['warnings']:
                        report_lines.append(f"  - {warning}")
                
                if validation_results['checks']:
                    report_lines.append("\nDetailed Checks:")
                    for check, value in validation_results['checks'].items():
                        report_lines.append(f"  {check}: {value}")
            
            report_lines.append("=" * 60)
            
            return "\n".join(report_lines)
            
        except Exception as e:
            return f"Error generating validation report: {str(e)}"