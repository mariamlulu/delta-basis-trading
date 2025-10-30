"""
Main signal generation orchestrator.

This module integrates threshold-based signal generation with position management
to create a complete signal generation pipeline for the basis trading strategy.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
from tqdm import tqdm

from signals.threshold_strategy import ThresholdStrategy, Signal, SignalType
from signals.position_manager import PositionManager, Position, PositionDirection, PositionStatus
from config import Config


class SignalGenerator:
    """
    Main signal generation orchestrator.
    
    This class integrates threshold-based signal generation with position management
    to create trading signals while preventing overlapping positions and managing
    time-based exits.
    """
    
    def __init__(self, config: Config, data_dir: str = "data"):
        """
        Initialize the signal generator.
        
        Args:
            config: Configuration object
            data_dir: Base directory for data storage
        """
        self.config = config
        self.data_dir = Path(data_dir)
        self.processed_data_dir = self.data_dir / "processed"
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        strategy_params = config.get_strategy_params()
        self.threshold_strategy = ThresholdStrategy(
            z_entry=strategy_params['z_entry'],
            z_exit=strategy_params['z_exit'],
            z_stop=strategy_params['z_stop']
        )
        
        self.position_manager = PositionManager(
            max_hold_hours=strategy_params['max_hold_hours']
        )
        
    def generate_signals(self, processed_data: Dict[str, pd.DataFrame]) -> Dict[str, List[Signal]]:
        """
        Generate trading signals for all assets.
        
        Args:
            processed_data: Dictionary with asset -> processed DataFrame
            
        Returns:
            Dictionary with asset -> list of signals
        """
        self.logger.info("Starting signal generation for all assets")
        
        all_signals = {}
        
        for asset, data in processed_data.items():
            self.logger.info(f"Generating signals for {asset}")
            
            try:
                asset_signals = self.generate_asset_signals(asset, data)
                all_signals[asset] = asset_signals
                
                self.logger.info(f"Generated {len(asset_signals)} signals for {asset}")
                
            except Exception as e:
                self.logger.error(f"Error generating signals for {asset}: {e}")
                all_signals[asset] = []
        
        # Generate summary statistics
        total_signals = sum(len(signals) for signals in all_signals.values())
        self.logger.info(f"Generated {total_signals} total signals across {len(all_signals)} assets")
        
        return all_signals
    
    def generate_asset_signals(self, asset: str, data: pd.DataFrame) -> List[Signal]:
        """
        Generate signals for a single asset with position management.
        
        Args:
            asset: Asset symbol
            data: Processed DataFrame with z-scores and basis spreads
            
        Returns:
            List of Signal objects
        """
        if data.empty:
            self.logger.warning(f"No data available for {asset}")
            return []
        
        # Ensure data is sorted by timestamp
        if 'datetime' in data.columns:
            data = data.sort_values('datetime').reset_index(drop=True)
        
        signals = []
        current_position = None
        
        # Process each data point chronologically
        for idx, row in tqdm(data.iterrows(), total=len(data), 
                           desc=f"Processing {asset}", leave=False):
            
            try:
                timestamp = pd.to_datetime(row['datetime'])
                z_score = row.get('z_score')
                basis_spread = row.get('basis_spread')
                spot_price = row.get('spot_price', 0)
                perp_price = row.get('perp_price', 0)
                
                # Skip if essential data is missing
                if pd.isna(z_score) or pd.isna(basis_spread):
                    continue
                
                # Check for time-based exits first
                if current_position and current_position.is_expired:
                    exit_signal = Signal(
                        timestamp=timestamp,
                        asset=asset,
                        signal_type=SignalType.TIME_EXIT,
                        z_score=z_score,
                        basis_spread=basis_spread,
                        confidence=0.5,
                        metadata={'exit_reason': 'time_limit'}
                    )
                    signals.append(exit_signal)
                    
                    # Close position
                    self._close_position(current_position, timestamp, z_score, 
                                       basis_spread, spot_price, perp_price, "time_exit")
                    current_position = None
                
                # Generate signal based on current state
                position_dict = current_position.to_dict() if current_position else None
                
                signal = self.threshold_strategy._evaluate_signal(
                    timestamp, asset, z_score, basis_spread, position_dict
                )
                
                # Process signal
                if signal.signal_type != SignalType.NO_SIGNAL:
                    signals.append(signal)
                    
                    # Handle position changes based on signal
                    if signal.signal_type in [SignalType.ENTRY_LONG, SignalType.ENTRY_SHORT]:
                        if current_position is None:
                            current_position = self._open_position(
                                signal, spot_price, perp_price
                            )
                    
                    elif signal.signal_type in [SignalType.EXIT, SignalType.STOP_LOSS, SignalType.TIME_EXIT]:
                        if current_position:
                            exit_reason = {
                                SignalType.EXIT: "signal",
                                SignalType.STOP_LOSS: "stop_loss",
                                SignalType.TIME_EXIT: "time_exit"
                            }[signal.signal_type]
                            
                            self._close_position(current_position, timestamp, z_score,
                                               basis_spread, spot_price, perp_price, exit_reason)
                            current_position = None
            
            except Exception as e:
                self.logger.error(f"Error processing row {idx} for {asset}: {e}")
                continue
        
        # Close any remaining open position at the end of data
        if current_position:
            last_row = data.iloc[-1]
            timestamp = pd.to_datetime(last_row['datetime'])
            z_score = last_row.get('z_score', 0)
            basis_spread = last_row.get('basis_spread', 0)
            spot_price = last_row.get('spot_price', 0)
            perp_price = last_row.get('perp_price', 0)
            
            self._close_position(current_position, timestamp, z_score,
                               basis_spread, spot_price, perp_price, "end_of_data")
        
        return signals
    
    def _open_position(self, signal: Signal, spot_price: float, perp_price: float) -> Position:
        """Open a new position based on signal."""
        
        # Determine position direction
        if signal.signal_type == SignalType.ENTRY_LONG:
            direction = PositionDirection.LONG_BASIS
        else:  # ENTRY_SHORT
            direction = PositionDirection.SHORT_BASIS
        
        # Calculate position size (will be refined in backtesting)
        position_size = 1000.0  # Placeholder - will be calculated based on NAV
        
        position = Position(
            asset=signal.asset,
            direction=direction,
            entry_time=signal.timestamp,
            entry_z_score=signal.z_score,
            entry_basis_spread=signal.basis_spread,
            entry_spot_price=spot_price,
            entry_perp_price=perp_price,
            position_size=position_size,
            max_hold_hours=self.config.strategy.max_hold_hours,
            metadata={
                'entry_confidence': signal.confidence,
                'entry_signal_metadata': signal.metadata
            }
        )
        
        self.logger.debug(f"Opened {direction.value} position for {signal.asset} "
                         f"at z={signal.z_score:.2f}")
        
        return position
    
    def _close_position(self, position: Position, exit_time: datetime, z_score: float,
                       basis_spread: float, spot_price: float, perp_price: float,
                       exit_reason: str) -> None:
        """Close an existing position."""
        
        position.exit_time = exit_time
        position.exit_z_score = z_score
        position.exit_basis_spread = basis_spread
        position.exit_spot_price = spot_price
        position.exit_perp_price = perp_price
        position.exit_reason = exit_reason
        
        # Set status based on exit reason
        if exit_reason == "stop_loss":
            position.status = PositionStatus.STOPPED
        else:
            position.status = PositionStatus.CLOSED
        
        # Calculate basic P&L
        position.pnl = self._calculate_position_pnl(position)
        
        self.logger.debug(f"Closed {position.direction.value} position for {position.asset} "
                         f"after {position.holding_period_hours:.1f}h, reason={exit_reason}")
    
    def _calculate_position_pnl(self, position: Position) -> float:
        """Calculate basic P&L for a position."""
        try:
            entry_spread = position.entry_basis_spread
            exit_spread = position.exit_basis_spread
            spread_change = exit_spread - entry_spread
            
            # For long basis: profit when spread decreases (perp price falls relative to spot)
            # For short basis: profit when spread increases (perp price rises relative to spot)
            if position.direction == PositionDirection.LONG_BASIS:
                pnl = -spread_change * position.position_size
            else:  # SHORT_BASIS
                pnl = spread_change * position.position_size
            
            return pnl
            
        except Exception as e:
            self.logger.error(f"Error calculating P&L: {e}")
            return 0.0
    
    def save_signals(self, signals: Dict[str, List[Signal]], filename: str = "signals.parquet") -> None:
        """
        Save signals to parquet file.
        
        Args:
            signals: Dictionary with asset -> list of signals
            filename: Output filename
        """
        try:
            # Convert signals to DataFrame
            all_signal_data = []
            
            for asset, asset_signals in signals.items():
                for signal in asset_signals:
                    signal_data = {
                        'timestamp': signal.timestamp,
                        'asset': signal.asset,
                        'signal_type': signal.signal_type.value,
                        'z_score': signal.z_score,
                        'basis_spread': signal.basis_spread,
                        'confidence': signal.confidence,
                        'abs_z_score': abs(signal.z_score)
                    }
                    
                    # Add metadata as separate columns
                    if signal.metadata:
                        for key, value in signal.metadata.items():
                            signal_data[f'meta_{key}'] = value
                    
                    all_signal_data.append(signal_data)
            
            if all_signal_data:
                signals_df = pd.DataFrame(all_signal_data)
                signals_df = signals_df.sort_values(['timestamp', 'asset'])
                
                # Save to parquet
                filepath = self.processed_data_dir / filename
                signals_df.to_parquet(filepath, index=False)
                
                self.logger.info(f"Saved {len(signals_df)} signals to {filepath}")
            else:
                self.logger.warning("No signals to save")
                
        except Exception as e:
            self.logger.error(f"Error saving signals: {e}")
    
    def load_signals(self, filename: str = "signals.parquet") -> Dict[str, List[Signal]]:
        """
        Load signals from parquet file.
        
        Args:
            filename: Input filename
            
        Returns:
            Dictionary with asset -> list of signals
        """
        try:
            filepath = self.processed_data_dir / filename
            
            if not filepath.exists():
                self.logger.warning(f"Signals file not found: {filepath}")
                return {}
            
            signals_df = pd.read_parquet(filepath)
            
            # Convert DataFrame back to signals
            signals_by_asset = {}
            
            for _, row in signals_df.iterrows():
                asset = row['asset']
                
                # Extract metadata
                metadata = {}
                for col in row.index:
                    if col.startswith('meta_'):
                        key = col[5:]  # Remove 'meta_' prefix
                        metadata[key] = row[col]
                
                signal = Signal(
                    timestamp=pd.to_datetime(row['timestamp']),
                    asset=asset,
                    signal_type=SignalType(row['signal_type']),
                    z_score=row['z_score'],
                    basis_spread=row['basis_spread'],
                    confidence=row['confidence'],
                    metadata=metadata
                )
                
                if asset not in signals_by_asset:
                    signals_by_asset[asset] = []
                
                signals_by_asset[asset].append(signal)
            
            total_signals = sum(len(signals) for signals in signals_by_asset.values())
            self.logger.info(f"Loaded {total_signals} signals for {len(signals_by_asset)} assets")
            
            return signals_by_asset
            
        except Exception as e:
            self.logger.error(f"Error loading signals: {e}")
            return {}
    
    def get_signal_statistics(self, signals: Dict[str, List[Signal]]) -> Dict:
        """
        Calculate comprehensive signal statistics.
        
        Args:
            signals: Dictionary with asset -> list of signals
            
        Returns:
            Dictionary with signal statistics
        """
        stats = {
            'total_signals': 0,
            'signals_by_asset': {},
            'signals_by_type': {},
            'overall_statistics': {}
        }
        
        all_signals = []
        for asset, asset_signals in signals.items():
            all_signals.extend(asset_signals)
            
            # Asset-specific statistics
            asset_stats = self.threshold_strategy.calculate_signal_statistics(asset_signals)
            stats['signals_by_asset'][asset] = asset_stats
        
        stats['total_signals'] = len(all_signals)
        
        if all_signals:
            # Overall statistics
            stats['overall_statistics'] = self.threshold_strategy.calculate_signal_statistics(all_signals)
            
            # Count by signal type
            for signal in all_signals:
                signal_type = signal.signal_type.value
                if signal_type not in stats['signals_by_type']:
                    stats['signals_by_type'][signal_type] = 0
                stats['signals_by_type'][signal_type] += 1
        
        return stats
    
    def validate_signals(self, signals: Dict[str, List[Signal]]) -> Dict:
        """
        Validate signal generation results.
        
        Args:
            signals: Dictionary with asset -> list of signals
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'statistics': {}
        }
        
        try:
            for asset, asset_signals in signals.items():
                # Check for signal consistency
                entry_count = sum(1 for s in asset_signals 
                                if s.signal_type in [SignalType.ENTRY_LONG, SignalType.ENTRY_SHORT])
                exit_count = sum(1 for s in asset_signals 
                               if s.signal_type in [SignalType.EXIT, SignalType.STOP_LOSS, SignalType.TIME_EXIT])
                
                # Entry and exit counts should be balanced (within 1)
                if abs(entry_count - exit_count) > 1:
                    validation_results['warnings'].append(
                        f"{asset}: Unbalanced entry/exit signals ({entry_count} entries, {exit_count} exits)"
                    )
                
                # Check for signal timing
                timestamps = [s.timestamp for s in asset_signals]
                if timestamps != sorted(timestamps):
                    validation_results['issues'].append(f"{asset}: Signals not in chronological order")
                    validation_results['status'] = 'fail'
                
                # Check for extreme z-scores
                extreme_z_count = sum(1 for s in asset_signals if abs(s.z_score) > 10)
                if extreme_z_count > 0:
                    validation_results['warnings'].append(
                        f"{asset}: {extreme_z_count} signals with extreme z-scores (|z| > 10)"
                    )
                
                validation_results['statistics'][asset] = {
                    'total_signals': len(asset_signals),
                    'entry_signals': entry_count,
                    'exit_signals': exit_count,
                    'extreme_z_signals': extreme_z_count
                }
        
        except Exception as e:
            validation_results['status'] = 'error'
            validation_results['issues'].append(f"Validation error: {str(e)}")
        
        return validation_results
    
    def generate_signal_summary_report(self, signals: Dict[str, List[Signal]]) -> str:
        """
        Generate a human-readable signal summary report.
        
        Args:
            signals: Dictionary with asset -> list of signals
            
        Returns:
            Formatted report string
        """
        try:
            stats = self.get_signal_statistics(signals)
            validation = self.validate_signals(signals)
            
            report_lines = []
            report_lines.append("=" * 60)
            report_lines.append("SIGNAL GENERATION REPORT")
            report_lines.append("=" * 60)
            
            # Overall statistics
            report_lines.append(f"Total Signals Generated: {stats['total_signals']}")
            report_lines.append(f"Assets Processed: {len(signals)}")
            report_lines.append(f"Validation Status: {validation['status']}")
            report_lines.append("")
            
            # Signal type breakdown
            if stats['signals_by_type']:
                report_lines.append("Signals by Type:")
                for signal_type, count in stats['signals_by_type'].items():
                    percentage = (count / stats['total_signals']) * 100
                    report_lines.append(f"  {signal_type}: {count} ({percentage:.1f}%)")
                report_lines.append("")
            
            # Asset breakdown
            report_lines.append("Signals by Asset:")
            for asset in signals.keys():
                asset_stats = stats['signals_by_asset'].get(asset, {})
                total = asset_stats.get('total_signals', 0)
                report_lines.append(f"  {asset}: {total} signals")
            report_lines.append("")
            
            # Validation issues
            if validation['issues']:
                report_lines.append("Validation Issues:")
                for issue in validation['issues']:
                    report_lines.append(f"  - {issue}")
                report_lines.append("")
            
            if validation['warnings']:
                report_lines.append("Validation Warnings:")
                for warning in validation['warnings']:
                    report_lines.append(f"  - {warning}")
                report_lines.append("")
            
            report_lines.append("=" * 60)
            
            return "\n".join(report_lines)
            
        except Exception as e:
            return f"Error generating signal report: {str(e)}"