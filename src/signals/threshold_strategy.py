"""
Threshold-based signal generation strategy.

This module implements the core threshold logic for generating
entry, exit, and stop-loss signals based on z-score thresholds.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from enum import Enum


class SignalType(Enum):
    """Enumeration of signal types."""
    ENTRY_LONG = "entry_long"
    ENTRY_SHORT = "entry_short"
    EXIT = "exit"
    STOP_LOSS = "stop_loss"
    TIME_EXIT = "time_exit"
    NO_SIGNAL = "no_signal"


@dataclass
class Signal:
    """Signal data structure."""
    timestamp: datetime
    asset: str
    signal_type: SignalType
    z_score: float
    basis_spread: float
    confidence: float = 0.0
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ThresholdStrategy:
    """
    Threshold-based signal generation strategy.
    
    This class implements the core logic for generating trading signals
    based on z-score thresholds for mean-reversion trading.
    """
    
    def __init__(self, z_entry: float = 2.0, z_exit: float = 0.5, z_stop: float = 4.0):
        """
        Initialize the threshold strategy.
        
        Args:
            z_entry: Z-score threshold for entry signals (absolute value)
            z_exit: Z-score threshold for exit signals (absolute value)
            z_stop: Z-score threshold for stop-loss signals (absolute value)
        """
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.z_stop = z_stop
        
        self.logger = logging.getLogger(__name__)
        
        # Validate thresholds
        if not (0 < z_exit < z_entry < z_stop):
            raise ValueError("Thresholds must satisfy: 0 < z_exit < z_entry < z_stop")
    
    def generate_signals(self, data: pd.DataFrame, current_positions: Dict = None) -> List[Signal]:
        """
        Generate trading signals based on z-score thresholds.
        
        Args:
            data: DataFrame with processed market data including z-scores
            current_positions: Dictionary of current open positions by asset
            
        Returns:
            List of Signal objects
        """
        if current_positions is None:
            current_positions = {}
        
        signals = []
        
        try:
            # Validate input data
            if not self._validate_input_data(data):
                return signals
            
            # Process each row for signal generation
            for idx, row in data.iterrows():
                try:
                    asset = row.get('asset', 'Unknown')
                    timestamp = row.get('datetime')
                    z_score = row.get('z_score')
                    basis_spread = row.get('basis_spread')
                    
                    # Skip if essential data is missing
                    if pd.isna(z_score) or pd.isna(basis_spread) or timestamp is None:
                        continue
                    
                    # Convert timestamp to datetime if needed
                    if not isinstance(timestamp, datetime):
                        timestamp = pd.to_datetime(timestamp)
                    
                    # Check for signals
                    signal = self._evaluate_signal(
                        timestamp, asset, z_score, basis_spread, current_positions.get(asset)
                    )
                    
                    if signal.signal_type != SignalType.NO_SIGNAL:
                        signals.append(signal)
                        
                        # Log significant signals
                        if signal.signal_type in [SignalType.ENTRY_LONG, SignalType.ENTRY_SHORT]:
                            self.logger.info(f"Entry signal: {asset} {signal.signal_type.value} "
                                           f"z={z_score:.2f} at {timestamp}")
                        elif signal.signal_type == SignalType.STOP_LOSS:
                            self.logger.warning(f"Stop loss signal: {asset} z={z_score:.2f} at {timestamp}")
                
                except Exception as e:
                    self.logger.error(f"Error processing row {idx}: {e}")
                    continue
            
            self.logger.info(f"Generated {len(signals)} signals from {len(data)} data points")
            return signals
            
        except Exception as e:
            self.logger.error(f"Error generating signals: {e}")
            return signals
    
    def _evaluate_signal(self, timestamp: datetime, asset: str, z_score: float,
                        basis_spread: float, current_position: Optional[Dict] = None) -> Signal:
        """
        Evaluate a single data point for signal generation.
        
        Args:
            timestamp: Current timestamp
            asset: Asset symbol
            z_score: Current z-score
            basis_spread: Current basis spread
            current_position: Current position for this asset (if any)
            
        Returns:
            Signal object
        """
        abs_z = abs(z_score)
        
        # If no current position, check for entry signals
        if current_position is None:
            return self._check_entry_signals(timestamp, asset, z_score, basis_spread, abs_z)
        
        # If position exists, check for exit signals first
        exit_signal = self._check_exit_signals(
            timestamp, asset, z_score, basis_spread, abs_z, current_position
        )
        
        if exit_signal.signal_type != SignalType.NO_SIGNAL:
            return exit_signal
        
        # No exit signal needed
        return Signal(
            timestamp=timestamp,
            asset=asset,
            signal_type=SignalType.NO_SIGNAL,
            z_score=z_score,
            basis_spread=basis_spread
        )
    
    def _check_entry_signals(self, timestamp: datetime, asset: str, z_score: float,
                           basis_spread: float, abs_z: float) -> Signal:
        """Check for entry signals when no position exists."""
        
        # Entry signal when |z-score| > z_entry threshold
        if abs_z >= self.z_entry:
            # Determine direction based on z-score sign
            if z_score > 0:
                # Positive z-score: perpetual > spot, expect reversion down
                # Go long basis (long spot, short perp)
                signal_type = SignalType.ENTRY_LONG
            else:
                # Negative z-score: perpetual < spot, expect reversion up
                # Go short basis (short spot, long perp)
                signal_type = SignalType.ENTRY_SHORT
            
            # Calculate confidence based on how extreme the z-score is
            confidence = min(1.0, (abs_z - self.z_entry) / (self.z_stop - self.z_entry))
            
            return Signal(
                timestamp=timestamp,
                asset=asset,
                signal_type=signal_type,
                z_score=z_score,
                basis_spread=basis_spread,
                confidence=confidence,
                metadata={
                    'entry_threshold': self.z_entry,
                    'abs_z_score': abs_z
                }
            )
        
        # No entry signal
        return Signal(
            timestamp=timestamp,
            asset=asset,
            signal_type=SignalType.NO_SIGNAL,
            z_score=z_score,
            basis_spread=basis_spread
        )
    
    def _check_exit_signals(self, timestamp: datetime, asset: str, z_score: float,
                          basis_spread: float, abs_z: float, position: Dict) -> Signal:
        """Check for exit signals when position exists."""
        
        # Stop-loss signal: z-score moved further away (|z| > z_stop)
        if abs_z >= self.z_stop:
            return Signal(
                timestamp=timestamp,
                asset=asset,
                signal_type=SignalType.STOP_LOSS,
                z_score=z_score,
                basis_spread=basis_spread,
                confidence=1.0,
                metadata={
                    'stop_threshold': self.z_stop,
                    'abs_z_score': abs_z,
                    'position_direction': position.get('direction')
                }
            )
        
        # Exit signal: z-score reverted to near mean (|z| < z_exit)
        if abs_z <= self.z_exit:
            confidence = 1.0 - (abs_z / self.z_exit)  # Higher confidence closer to zero
            
            return Signal(
                timestamp=timestamp,
                asset=asset,
                signal_type=SignalType.EXIT,
                z_score=z_score,
                basis_spread=basis_spread,
                confidence=confidence,
                metadata={
                    'exit_threshold': self.z_exit,
                    'abs_z_score': abs_z,
                    'position_direction': position.get('direction')
                }
            )
        
        # Check for time-based exit
        if 'entry_time' in position:
            entry_time = position['entry_time']
            if isinstance(entry_time, str):
                entry_time = pd.to_datetime(entry_time)
            
            time_held = timestamp - entry_time
            max_hold_time = timedelta(hours=position.get('max_hold_hours', 336))
            
            if time_held >= max_hold_time:
                return Signal(
                    timestamp=timestamp,
                    asset=asset,
                    signal_type=SignalType.TIME_EXIT,
                    z_score=z_score,
                    basis_spread=basis_spread,
                    confidence=0.5,  # Neutral confidence for time exits
                    metadata={
                        'time_held_hours': time_held.total_seconds() / 3600,
                        'max_hold_hours': max_hold_time.total_seconds() / 3600,
                        'position_direction': position.get('direction')
                    }
                )
        
        # No exit signal
        return Signal(
            timestamp=timestamp,
            asset=asset,
            signal_type=SignalType.NO_SIGNAL,
            z_score=z_score,
            basis_spread=basis_spread
        )
    
    def _validate_input_data(self, data: pd.DataFrame) -> bool:
        """Validate input data for signal generation."""
        
        if data.empty:
            self.logger.warning("Input data is empty")
            return False
        
        required_columns = ['z_score', 'basis_spread', 'datetime']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for sufficient non-null z-scores
        valid_z_scores = data['z_score'].dropna()
        if len(valid_z_scores) < len(data) * 0.5:
            self.logger.warning("Less than 50% of z-scores are valid")
        
        return True
    
    def calculate_signal_statistics(self, signals: List[Signal]) -> Dict:
        """
        Calculate statistics for generated signals.
        
        Args:
            signals: List of Signal objects
            
        Returns:
            Dictionary with signal statistics
        """
        if not signals:
            return {}
        
        # Count signals by type
        signal_counts = {}
        z_scores_by_type = {}
        confidences_by_type = {}
        
        for signal in signals:
            signal_type = signal.signal_type.value
            
            if signal_type not in signal_counts:
                signal_counts[signal_type] = 0
                z_scores_by_type[signal_type] = []
                confidences_by_type[signal_type] = []
            
            signal_counts[signal_type] += 1
            z_scores_by_type[signal_type].append(abs(signal.z_score))
            confidences_by_type[signal_type].append(signal.confidence)
        
        # Calculate statistics
        stats = {
            'total_signals': len(signals),
            'signal_counts': signal_counts,
            'signal_percentages': {
                signal_type: (count / len(signals)) * 100
                for signal_type, count in signal_counts.items()
            }
        }
        
        # Add z-score and confidence statistics by signal type
        for signal_type in signal_counts.keys():
            z_scores = z_scores_by_type[signal_type]
            confidences = confidences_by_type[signal_type]
            
            if z_scores:
                stats[f'{signal_type}_z_score_mean'] = np.mean(z_scores)
                stats[f'{signal_type}_z_score_std'] = np.std(z_scores)
                stats[f'{signal_type}_confidence_mean'] = np.mean(confidences)
        
        return stats
    
    def filter_signals_by_confidence(self, signals: List[Signal], 
                                   min_confidence: float = 0.5) -> List[Signal]:
        """
        Filter signals by minimum confidence level.
        
        Args:
            signals: List of Signal objects
            min_confidence: Minimum confidence threshold
            
        Returns:
            Filtered list of signals
        """
        filtered_signals = [
            signal for signal in signals 
            if signal.confidence >= min_confidence
        ]
        
        self.logger.info(f"Filtered {len(signals)} signals to {len(filtered_signals)} "
                        f"with confidence >= {min_confidence}")
        
        return filtered_signals
    
    def get_signal_summary(self, signals: List[Signal]) -> pd.DataFrame:
        """
        Convert signals to a summary DataFrame.
        
        Args:
            signals: List of Signal objects
            
        Returns:
            DataFrame with signal summary
        """
        if not signals:
            return pd.DataFrame()
        
        signal_data = []
        for signal in signals:
            signal_data.append({
                'timestamp': signal.timestamp,
                'asset': signal.asset,
                'signal_type': signal.signal_type.value,
                'z_score': signal.z_score,
                'basis_spread': signal.basis_spread,
                'confidence': signal.confidence,
                'abs_z_score': abs(signal.z_score)
            })
        
        df = pd.DataFrame(signal_data)
        df = df.sort_values(['timestamp', 'asset'])
        
        return df