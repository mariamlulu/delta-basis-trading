"""
Results export system for trading strategy analysis.

This module exports backtesting results to various formats including
CSV files, JSON summaries, and structured data exports.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

from backtest.backtest_engine import BacktestResults
from reporting.performance_analyzer import PerformanceMetrics


class ResultsExporter:
    """
    Comprehensive results export system.
    
    This class exports backtesting results to various formats for
    analysis, reporting, and external consumption.
    """
    
    def __init__(self, output_dir: str = "data/results"):
        """
        Initialize results exporter.
        
        Args:
            output_dir: Directory to save exported files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
    
    def export_all_results(self, results: BacktestResults, metrics: PerformanceMetrics,
                          timestamp: Optional[str] = None) -> Dict[str, str]:
        """
        Export all results to various formats.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            timestamp: Optional timestamp string for file naming
            
        Returns:
            Dictionary with export type -> file path
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        exported_files = {}
        
        try:
            # Export trade-by-trade results
            trades_path = self.export_trades_csv(results, timestamp)
            if trades_path:
                exported_files['trades_csv'] = trades_path
            
            # Export position details
            positions_path = self.export_positions_csv(results, timestamp)
            if positions_path:
                exported_files['positions_csv'] = positions_path
            
            # Export equity curve
            equity_path = self.export_equity_curve_csv(results, timestamp)
            if equity_path:
                exported_files['equity_curve_csv'] = equity_path
            
            # Export performance summary JSON
            summary_path = self.export_summary_json(results, metrics, timestamp)
            if summary_path:
                exported_files['summary_json'] = summary_path
            
            # Export detailed metrics JSON
            metrics_path = self.export_detailed_metrics_json(results, metrics, timestamp)
            if metrics_path:
                exported_files['detailed_metrics_json'] = metrics_path
            
            # Export funding payments if available
            if not results.funding_payments.empty:
                funding_path = self.export_funding_payments_csv(results, timestamp)
                if funding_path:
                    exported_files['funding_payments_csv'] = funding_path
            
            # Export signals if available
            if not results.signals.empty:
                signals_path = self.export_signals_csv(results, timestamp)
                if signals_path:
                    exported_files['signals_csv'] = signals_path
            
            self.logger.info(f"Exported {len(exported_files)} result files")
            return exported_files
            
        except Exception as e:
            self.logger.error(f"Error exporting results: {e}")
            return exported_files
    
    def export_trades_csv(self, results: BacktestResults, timestamp: str) -> Optional[str]:
        """
        Export trade-by-trade results to CSV.
        
        Args:
            results: BacktestResults object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            if results.trades.empty:
                self.logger.warning("No trades data to export")
                return None
            
            trades_df = results.trades.copy()
            
            # Add calculated fields
            if 'timestamp' in trades_df.columns:
                trades_df['date'] = pd.to_datetime(trades_df['timestamp']).dt.date
                trades_df['time'] = pd.to_datetime(trades_df['timestamp']).dt.time
            
            # Add trade direction indicator
            if 'action' in trades_df.columns:
                trades_df['is_entry'] = trades_df['action'].str.contains('open', case=False, na=False)
                trades_df['is_exit'] = trades_df['action'].str.contains('close', case=False, na=False)
            
            # Calculate trade costs
            if 'fees_paid' in trades_df.columns and 'slippage_cost' in trades_df.columns:
                trades_df['total_cost'] = trades_df['fees_paid'] + trades_df['slippage_cost']
            
            # Sort by timestamp
            if 'timestamp' in trades_df.columns:
                trades_df = trades_df.sort_values('timestamp')
            
            # Export to CSV
            filename = f"trades_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            trades_df.to_csv(filepath, index=False)
            
            self.logger.info(f"Exported {len(trades_df)} trades to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting trades CSV: {e}")
            return None
    
    def export_positions_csv(self, results: BacktestResults, timestamp: str) -> Optional[str]:
        """
        Export position details to CSV.
        
        Args:
            results: BacktestResults object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            if results.positions.empty:
                self.logger.warning("No positions data to export")
                return None
            
            positions_df = results.positions.copy()
            
            # Add calculated fields
            if 'entry_time' in positions_df.columns and 'exit_time' in positions_df.columns:
                positions_df['entry_date'] = pd.to_datetime(positions_df['entry_time']).dt.date
                positions_df['exit_date'] = pd.to_datetime(positions_df['exit_time']).dt.date
                
                # Calculate holding period if not present
                if 'holding_period_hours' not in positions_df.columns:
                    entry_times = pd.to_datetime(positions_df['entry_time'])
                    exit_times = pd.to_datetime(positions_df['exit_time'])
                    positions_df['holding_period_hours'] = (exit_times - entry_times).dt.total_seconds() / 3600
                
                positions_df['holding_period_days'] = positions_df['holding_period_hours'] / 24
            
            # Add performance metrics per position
            if 'pnl' in positions_df.columns and 'position_size' in positions_df.columns:
                positions_df['return_pct'] = (positions_df['pnl'] / 
                                            (positions_df['position_size'] * positions_df['entry_spot_price'])) * 100
            
            # Add z-score change
            if 'entry_z_score' in positions_df.columns and 'exit_z_score' in positions_df.columns:
                positions_df['z_score_change'] = positions_df['exit_z_score'] - positions_df['entry_z_score']
            
            # Add basis spread change
            if 'entry_basis_spread' in positions_df.columns and 'exit_basis_spread' in positions_df.columns:
                positions_df['basis_spread_change'] = positions_df['exit_basis_spread'] - positions_df['entry_basis_spread']
            
            # Sort by entry time
            if 'entry_time' in positions_df.columns:
                positions_df = positions_df.sort_values('entry_time')
            
            # Export to CSV
            filename = f"positions_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            positions_df.to_csv(filepath, index=False)
            
            self.logger.info(f"Exported {len(positions_df)} positions to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting positions CSV: {e}")
            return None
    
    def export_equity_curve_csv(self, results: BacktestResults, timestamp: str) -> Optional[str]:
        """
        Export equity curve data to CSV.
        
        Args:
            results: BacktestResults object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            if results.equity_curve.empty:
                self.logger.warning("No equity curve data to export")
                return None
            
            equity_df = results.equity_curve.copy()
            
            # Add calculated fields
            if 'timestamp' in equity_df.columns:
                equity_df['date'] = pd.to_datetime(equity_df['timestamp']).dt.date
                equity_df['datetime'] = pd.to_datetime(equity_df['timestamp'])
            
            # Calculate additional metrics
            if 'nav' in equity_df.columns:
                initial_nav = equity_df['nav'].iloc[0]
                equity_df['total_return'] = (equity_df['nav'] / initial_nav) - 1
                equity_df['total_return_pct'] = equity_df['total_return'] * 100
                
                # Calculate drawdown if not present
                if 'drawdown' not in equity_df.columns:
                    peak = equity_df['nav'].expanding().max()
                    equity_df['drawdown'] = (equity_df['nav'] - peak) / peak
                    equity_df['drawdown_pct'] = equity_df['drawdown'] * 100
                
                # Calculate returns if not present
                if 'returns' not in equity_df.columns:
                    equity_df['returns'] = equity_df['nav'].pct_change()
                    equity_df['returns_pct'] = equity_df['returns'] * 100
            
            # Sort by timestamp
            if 'timestamp' in equity_df.columns:
                equity_df = equity_df.sort_values('timestamp')
            
            # Export to CSV
            filename = f"equity_curve_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            equity_df.to_csv(filepath, index=False)
            
            self.logger.info(f"Exported equity curve with {len(equity_df)} points to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting equity curve CSV: {e}")
            return None
    
    def export_summary_json(self, results: BacktestResults, metrics: PerformanceMetrics,
                          timestamp: str) -> Optional[str]:
        """
        Export key performance summary to JSON.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            # Create summary dictionary
            summary = {
                'export_timestamp': datetime.now().isoformat(),
                'backtest_metadata': results.backtest_metadata,
                'config_parameters': results.config_params,
                
                # Key performance metrics
                'performance_summary': {
                    'total_return': round(metrics.total_return, 4),
                    'annualized_return': round(metrics.annualized_return, 4),
                    'volatility': round(metrics.volatility, 4),
                    'sharpe_ratio': round(metrics.sharpe_ratio, 4),
                    'max_drawdown': round(metrics.max_drawdown, 4),
                    'win_rate': round(metrics.win_rate, 4),
                    'profit_factor': round(metrics.profit_factor, 4),
                    'total_trades': metrics.total_trades
                },
                
                # Risk metrics
                'risk_metrics': {
                    'volatility': round(metrics.volatility, 4),
                    'downside_volatility': round(metrics.downside_volatility, 4),
                    'max_drawdown': round(metrics.max_drawdown, 4),
                    'max_drawdown_duration': metrics.max_drawdown_duration,
                    'var_95': round(metrics.var_95, 4),
                    'cvar_95': round(metrics.cvar_95, 4)
                },
                
                # Trading metrics
                'trading_metrics': {
                    'total_trades': metrics.total_trades,
                    'win_rate': round(metrics.win_rate, 4),
                    'profit_factor': round(metrics.profit_factor, 4),
                    'avg_win': round(metrics.avg_win, 2),
                    'avg_loss': round(metrics.avg_loss, 2),
                    'avg_trade_duration_hours': round(metrics.avg_trade_duration, 2)
                },
                
                # Cost analysis
                'cost_analysis': {
                    'total_fees': round(metrics.total_fees, 2),
                    'total_slippage': round(metrics.total_slippage, 2),
                    'total_funding': round(metrics.total_funding, 2),
                    'cost_ratio': round(metrics.cost_ratio, 4)
                },
                
                # Data summary
                'data_summary': {
                    'equity_curve_points': len(results.equity_curve),
                    'total_trades_recorded': len(results.trades),
                    'total_positions': len(results.positions),
                    'funding_payments': len(results.funding_payments),
                    'signals_generated': len(results.signals)
                }
            }
            
            # Add asset-specific summary if available
            if not results.positions.empty and 'asset' in results.positions.columns:
                asset_summary = {}
                for asset in results.positions['asset'].unique():
                    asset_positions = results.positions[results.positions['asset'] == asset]
                    completed_positions = asset_positions[asset_positions['status'].isin(['closed', 'stopped'])]
                    
                    if not completed_positions.empty:
                        asset_pnl = completed_positions['pnl'].sum()
                        asset_trades = len(completed_positions)
                        asset_wins = (completed_positions['pnl'] > 0).sum()
                        asset_win_rate = asset_wins / asset_trades if asset_trades > 0 else 0
                        
                        asset_summary[asset] = {
                            'total_pnl': round(asset_pnl, 2),
                            'total_trades': asset_trades,
                            'win_rate': round(asset_win_rate, 4),
                            'avg_pnl_per_trade': round(asset_pnl / asset_trades, 2) if asset_trades > 0 else 0
                        }
                
                summary['asset_breakdown'] = asset_summary
            
            # Export to JSON
            filename = f"results_summary_{timestamp}.json"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            self.logger.info(f"Exported results summary to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting summary JSON: {e}")
            return None
    
    def export_detailed_metrics_json(self, results: BacktestResults, metrics: PerformanceMetrics,
                                   timestamp: str) -> Optional[str]:
        """
        Export detailed performance metrics to JSON.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            # Create detailed metrics dictionary
            detailed_metrics = {
                'export_timestamp': datetime.now().isoformat(),
                'backtest_metadata': results.backtest_metadata,
                
                # All performance metrics
                'performance_metrics': metrics.to_dict(),
                
                # Additional calculated metrics
                'additional_metrics': {},
                
                # Raw performance data from backtest
                'raw_performance_data': results.performance_metrics
            }
            
            # Calculate additional metrics if data available
            if not results.equity_curve.empty:
                equity_curve = results.equity_curve.copy()
                
                # Monthly statistics
                if len(equity_curve) > 30:
                    equity_curve['timestamp'] = pd.to_datetime(equity_curve['timestamp'])
                    equity_curve.set_index('timestamp', inplace=True)
                    
                    monthly_nav = equity_curve['nav'].resample('M').last()
                    monthly_returns = monthly_nav.pct_change().dropna()
                    
                    if len(monthly_returns) > 1:
                        detailed_metrics['additional_metrics']['monthly_statistics'] = {
                            'avg_monthly_return': round(monthly_returns.mean(), 4),
                            'monthly_volatility': round(monthly_returns.std(), 4),
                            'best_month': round(monthly_returns.max(), 4),
                            'worst_month': round(monthly_returns.min(), 4),
                            'positive_months': int((monthly_returns > 0).sum()),
                            'negative_months': int((monthly_returns < 0).sum()),
                            'total_months': len(monthly_returns)
                        }
            
            # Trade analysis
            if not results.positions.empty:
                positions_df = results.positions
                completed = positions_df[positions_df['status'].isin(['closed', 'stopped'])]
                
                if not completed.empty:
                    # P&L statistics
                    pnls = completed['pnl']
                    detailed_metrics['additional_metrics']['pnl_statistics'] = {
                        'mean_pnl': round(pnls.mean(), 2),
                        'median_pnl': round(pnls.median(), 2),
                        'std_pnl': round(pnls.std(), 2),
                        'min_pnl': round(pnls.min(), 2),
                        'max_pnl': round(pnls.max(), 2),
                        'skewness': round(pnls.skew(), 4),
                        'kurtosis': round(pnls.kurtosis(), 4)
                    }
                    
                    # Holding period statistics
                    if 'holding_period_hours' in completed.columns:
                        holding_periods = completed['holding_period_hours']
                    else:
                        entry_times = pd.to_datetime(completed['entry_time'])
                        exit_times = pd.to_datetime(completed['exit_time'])
                        holding_periods = (exit_times - entry_times).dt.total_seconds() / 3600
                    
                    detailed_metrics['additional_metrics']['holding_period_statistics'] = {
                        'mean_hours': round(holding_periods.mean(), 2),
                        'median_hours': round(holding_periods.median(), 2),
                        'std_hours': round(holding_periods.std(), 2),
                        'min_hours': round(holding_periods.min(), 2),
                        'max_hours': round(holding_periods.max(), 2)
                    }
            
            # Export to JSON
            filename = f"detailed_metrics_{timestamp}.json"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w') as f:
                json.dump(detailed_metrics, f, indent=2, default=str)
            
            self.logger.info(f"Exported detailed metrics to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting detailed metrics JSON: {e}")
            return None
    
    def export_funding_payments_csv(self, results: BacktestResults, timestamp: str) -> Optional[str]:
        """
        Export funding payments data to CSV.
        
        Args:
            results: BacktestResults object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            if results.funding_payments.empty:
                return None
            
            funding_df = results.funding_payments.copy()
            
            # Add calculated fields
            if 'timestamp' in funding_df.columns:
                funding_df['date'] = pd.to_datetime(funding_df['timestamp']).dt.date
                funding_df['time'] = pd.to_datetime(funding_df['timestamp']).dt.time
            
            # Add payment direction
            if 'payment_amount' in funding_df.columns:
                funding_df['payment_type'] = funding_df['payment_amount'].apply(
                    lambda x: 'received' if x > 0 else 'paid' if x < 0 else 'neutral'
                )
                funding_df['payment_amount_abs'] = funding_df['payment_amount'].abs()
            
            # Sort by timestamp
            if 'timestamp' in funding_df.columns:
                funding_df = funding_df.sort_values('timestamp')
            
            # Export to CSV
            filename = f"funding_payments_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            funding_df.to_csv(filepath, index=False)
            
            self.logger.info(f"Exported {len(funding_df)} funding payments to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting funding payments CSV: {e}")
            return None
    
    def export_signals_csv(self, results: BacktestResults, timestamp: str) -> Optional[str]:
        """
        Export trading signals data to CSV.
        
        Args:
            results: BacktestResults object
            timestamp: Timestamp string for filename
            
        Returns:
            Path to exported file or None if failed
        """
        try:
            if results.signals.empty:
                return None
            
            signals_df = results.signals.copy()
            
            # Add calculated fields
            if 'timestamp' in signals_df.columns:
                signals_df['date'] = pd.to_datetime(signals_df['timestamp']).dt.date
                signals_df['time'] = pd.to_datetime(signals_df['timestamp']).dt.time
            
            # Add signal categories
            if 'signal_type' in signals_df.columns:
                signals_df['is_entry'] = signals_df['signal_type'].str.contains('entry', case=False, na=False)
                signals_df['is_exit'] = signals_df['signal_type'].str.contains('exit', case=False, na=False)
                signals_df['is_stop'] = signals_df['signal_type'].str.contains('stop', case=False, na=False)
            
            # Add z-score categories
            if 'z_score' in signals_df.columns:
                signals_df['z_score_abs'] = signals_df['z_score'].abs()
                signals_df['z_score_category'] = pd.cut(
                    signals_df['z_score_abs'],
                    bins=[0, 1, 2, 3, 4, float('inf')],
                    labels=['low', 'medium', 'high', 'very_high', 'extreme']
                )
            
            # Sort by timestamp
            if 'timestamp' in signals_df.columns:
                signals_df = signals_df.sort_values('timestamp')
            
            # Export to CSV
            filename = f"signals_{timestamp}.csv"
            filepath = self.output_dir / filename
            
            signals_df.to_csv(filepath, index=False)
            
            self.logger.info(f"Exported {len(signals_df)} signals to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error exporting signals CSV: {e}")
            return None
    
    def create_export_manifest(self, exported_files: Dict[str, str], timestamp: str) -> str:
        """
        Create a manifest file listing all exported files.
        
        Args:
            exported_files: Dictionary of export type -> file path
            timestamp: Timestamp string for filename
            
        Returns:
            Path to manifest file
        """
        try:
            manifest = {
                'export_timestamp': datetime.now().isoformat(),
                'export_session': timestamp,
                'exported_files': exported_files,
                'file_count': len(exported_files),
                'export_summary': {
                    'csv_files': len([f for f in exported_files.keys() if 'csv' in f]),
                    'json_files': len([f for f in exported_files.keys() if 'json' in f])
                }
            }
            
            # Add file sizes
            for export_type, filepath in exported_files.items():
                try:
                    file_path = Path(filepath)
                    if file_path.exists():
                        size_bytes = file_path.stat().st_size
                        manifest['exported_files'][export_type] = {
                            'path': filepath,
                            'size_bytes': size_bytes,
                            'size_mb': round(size_bytes / (1024 * 1024), 2)
                        }
                except:
                    pass
            
            # Export manifest
            filename = f"export_manifest_{timestamp}.json"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w') as f:
                json.dump(manifest, f, indent=2, default=str)
            
            self.logger.info(f"Created export manifest: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error creating export manifest: {e}")
            return ""