"""
Position management system for delta-neutral basis trading.

This module manages open positions, prevents overlapping trades,
and handles time-based exits for the trading strategy.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass, asdict
from enum import Enum
import json


class PositionDirection(Enum):
    """Position direction enumeration."""
    LONG_BASIS = "long_basis"    # Long spot, short perp (expect basis to decrease)
    SHORT_BASIS = "short_basis"  # Short spot, long perp (expect basis to increase)


class PositionStatus(Enum):
    """Position status enumeration."""
    OPEN = "open"
    CLOSED = "closed"
    STOPPED = "stopped"


@dataclass
class Position:
    """Position data structure."""
    asset: str
    direction: PositionDirection
    entry_time: datetime
    entry_z_score: float
    entry_basis_spread: float
    entry_spot_price: float
    entry_perp_price: float
    position_size: float
    max_hold_hours: int = 336
    
    # Optional fields set during position lifecycle
    exit_time: Optional[datetime] = None
    exit_z_score: Optional[float] = None
    exit_basis_spread: Optional[float] = None
    exit_spot_price: Optional[float] = None
    exit_perp_price: Optional[float] = None
    status: PositionStatus = PositionStatus.OPEN
    exit_reason: Optional[str] = None
    
    # Performance tracking
    pnl: float = 0.0
    fees_paid: float = 0.0
    funding_payments: float = 0.0
    
    # Metadata
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    @property
    def holding_period_hours(self) -> float:
        """Calculate holding period in hours."""
        if self.exit_time:
            return (self.exit_time - self.entry_time).total_seconds() / 3600
        else:
            return (datetime.now() - self.entry_time).total_seconds() / 3600
    
    @property
    def is_expired(self) -> bool:
        """Check if position has exceeded maximum holding period."""
        return self.holding_period_hours >= self.max_hold_hours
    
    def to_dict(self) -> Dict:
        """Convert position to dictionary."""
        result = asdict(self)
        
        # Convert enums to strings
        result['direction'] = self.direction.value
        result['status'] = self.status.value
        
        # Convert datetime objects to ISO strings
        result['entry_time'] = self.entry_time.isoformat()
        if self.exit_time:
            result['exit_time'] = self.exit_time.isoformat()
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Position':
        """Create position from dictionary."""
        # Convert string enums back to enum objects
        data['direction'] = PositionDirection(data['direction'])
        data['status'] = PositionStatus(data['status'])
        
        # Convert ISO strings back to datetime objects
        data['entry_time'] = pd.to_datetime(data['entry_time']).to_pydatetime()
        if data.get('exit_time'):
            data['exit_time'] = pd.to_datetime(data['exit_time']).to_pydatetime()
        
        return cls(**data)


class PositionManager:
    """
    Position management system for basis trading strategy.
    
    This class manages open positions, prevents overlapping trades,
    handles time-based exits, and tracks position performance.
    """
    
    def __init__(self, max_hold_hours: int = 336):
        """
        Initialize the position manager.
        
        Args:
            max_hold_hours: Maximum holding period for positions (default: 14 days)
        """
        self.max_hold_hours = max_hold_hours
        self.positions: Dict[str, Position] = {}  # asset -> Position
        self.closed_positions: List[Position] = []
        
        self.logger = logging.getLogger(__name__)
    
    def can_open_position(self, asset: str) -> bool:
        """
        Check if a new position can be opened for an asset.
        
        Args:
            asset: Asset symbol
            
        Returns:
            True if position can be opened, False otherwise
        """
        # Check if there's already an open position for this asset
        if asset in self.positions:
            current_position = self.positions[asset]
            if current_position.status == PositionStatus.OPEN:
                self.logger.debug(f"Cannot open position for {asset}: existing open position")
                return False
        
        return True
    
    def open_position(self, asset: str, direction: PositionDirection, entry_time: datetime,
                     z_score: float, basis_spread: float, spot_price: float, 
                     perp_price: float, position_size: float, metadata: Dict = None) -> Position:
        """
        Open a new position.
        
        Args:
            asset: Asset symbol
            direction: Position direction (long_basis or short_basis)
            entry_time: Entry timestamp
            z_score: Entry z-score
            basis_spread: Entry basis spread
            spot_price: Entry spot price
            perp_price: Entry perpetual price
            position_size: Position size in base currency
            metadata: Additional metadata
            
        Returns:
            Created Position object
        """
        if not self.can_open_position(asset):
            raise ValueError(f"Cannot open position for {asset}: existing open position")
        
        position = Position(
            asset=asset,
            direction=direction,
            entry_time=entry_time,
            entry_z_score=z_score,
            entry_basis_spread=basis_spread,
            entry_spot_price=spot_price,
            entry_perp_price=perp_price,
            position_size=position_size,
            max_hold_hours=self.max_hold_hours,
            metadata=metadata or {}
        )
        
        self.positions[asset] = position
        
        self.logger.info(f"Opened {direction.value} position for {asset}: "
                        f"size={position_size:.2f}, z={z_score:.2f}")
        
        return position
    
    def close_position(self, asset: str, exit_time: datetime, z_score: float,
                      basis_spread: float, spot_price: float, perp_price: float,
                      exit_reason: str = "signal") -> Optional[Position]:
        """
        Close an existing position.
        
        Args:
            asset: Asset symbol
            exit_time: Exit timestamp
            z_score: Exit z-score
            basis_spread: Exit basis spread
            spot_price: Exit spot price
            perp_price: Exit perpetual price
            exit_reason: Reason for exit ("signal", "stop_loss", "time_exit")
            
        Returns:
            Closed Position object or None if no position exists
        """
        if asset not in self.positions:
            self.logger.warning(f"No open position found for {asset}")
            return None
        
        position = self.positions[asset]
        
        # Update position with exit information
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
        
        # Calculate basic P&L (will be refined in backtesting module)
        position.pnl = self._calculate_basic_pnl(position)
        
        # Move to closed positions and remove from active
        self.closed_positions.append(position)
        del self.positions[asset]
        
        self.logger.info(f"Closed {position.direction.value} position for {asset}: "
                        f"reason={exit_reason}, holding_period={position.holding_period_hours:.1f}h, "
                        f"pnl={position.pnl:.2f}")
        
        return position
    
    def get_open_position(self, asset: str) -> Optional[Position]:
        """
        Get open position for an asset.
        
        Args:
            asset: Asset symbol
            
        Returns:
            Position object or None if no open position
        """
        return self.positions.get(asset)
    
    def get_all_open_positions(self) -> Dict[str, Position]:
        """
        Get all open positions.
        
        Returns:
            Dictionary of asset -> Position
        """
        return self.positions.copy()
    
    def check_time_exits(self, current_time: datetime) -> List[str]:
        """
        Check for positions that need time-based exits.
        
        Args:
            current_time: Current timestamp
            
        Returns:
            List of asset symbols that need time exits
        """
        time_exits = []
        
        for asset, position in self.positions.items():
            time_held = current_time - position.entry_time
            if time_held.total_seconds() / 3600 >= position.max_hold_hours:
                time_exits.append(asset)
                self.logger.info(f"Time exit needed for {asset}: "
                               f"held for {time_held.total_seconds() / 3600:.1f} hours")
        
        return time_exits
    
    def get_position_summary(self) -> Dict:
        """
        Get summary of position management statistics.
        
        Returns:
            Dictionary with position statistics
        """
        open_positions = len(self.positions)
        closed_positions = len(self.closed_positions)
        total_positions = open_positions + closed_positions
        
        summary = {
            'open_positions': open_positions,
            'closed_positions': closed_positions,
            'total_positions': total_positions,
            'assets_with_positions': list(self.positions.keys())
        }
        
        if self.closed_positions:
            # Calculate statistics for closed positions
            holding_periods = [pos.holding_period_hours for pos in self.closed_positions]
            pnls = [pos.pnl for pos in self.closed_positions]
            
            summary.update({
                'avg_holding_period_hours': np.mean(holding_periods),
                'max_holding_period_hours': np.max(holding_periods),
                'min_holding_period_hours': np.min(holding_periods),
                'total_pnl': np.sum(pnls),
                'avg_pnl': np.mean(pnls),
                'winning_positions': sum(1 for pnl in pnls if pnl > 0),
                'losing_positions': sum(1 for pnl in pnls if pnl < 0)
            })
            
            # Exit reason statistics
            exit_reasons = [pos.exit_reason for pos in self.closed_positions if pos.exit_reason]
            if exit_reasons:
                from collections import Counter
                exit_counts = Counter(exit_reasons)
                summary['exit_reasons'] = dict(exit_counts)
        
        return summary
    
    def get_positions_dataframe(self, include_closed: bool = True) -> pd.DataFrame:
        """
        Get positions as a pandas DataFrame.
        
        Args:
            include_closed: Whether to include closed positions
            
        Returns:
            DataFrame with position data
        """
        all_positions = list(self.positions.values())
        
        if include_closed:
            all_positions.extend(self.closed_positions)
        
        if not all_positions:
            return pd.DataFrame()
        
        # Convert positions to list of dictionaries
        position_data = [pos.to_dict() for pos in all_positions]
        
        df = pd.DataFrame(position_data)
        
        # Convert datetime strings back to datetime objects for easier analysis
        df['entry_time'] = pd.to_datetime(df['entry_time'])
        if 'exit_time' in df.columns:
            df['exit_time'] = pd.to_datetime(df['exit_time'])
        
        return df
    
    def _calculate_basic_pnl(self, position: Position) -> float:
        """
        Calculate basic P&L for a position (simplified calculation).
        
        This is a basic calculation that will be refined in the backtesting module
        with proper fee calculations, funding payments, etc.
        
        Args:
            position: Position object
            
        Returns:
            Basic P&L estimate
        """
        if not position.exit_time:
            return 0.0
        
        try:
            entry_spread = position.entry_basis_spread
            exit_spread = position.exit_basis_spread
            spread_change = exit_spread - entry_spread
            
            # For long basis positions, profit when spread decreases
            # For short basis positions, profit when spread increases
            if position.direction == PositionDirection.LONG_BASIS:
                pnl = -spread_change * position.position_size
            else:  # SHORT_BASIS
                pnl = spread_change * position.position_size
            
            return pnl
            
        except Exception as e:
            self.logger.error(f"Error calculating P&L for {position.asset}: {e}")
            return 0.0
    
    def save_positions(self, filepath: str) -> None:
        """
        Save positions to JSON file.
        
        Args:
            filepath: Path to save file
        """
        try:
            data = {
                'open_positions': {asset: pos.to_dict() for asset, pos in self.positions.items()},
                'closed_positions': [pos.to_dict() for pos in self.closed_positions],
                'max_hold_hours': self.max_hold_hours,
                'save_timestamp': datetime.now().isoformat()
            }
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            self.logger.info(f"Saved positions to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving positions: {e}")
    
    def load_positions(self, filepath: str) -> None:
        """
        Load positions from JSON file.
        
        Args:
            filepath: Path to load file
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Load open positions
            self.positions = {}
            for asset, pos_data in data.get('open_positions', {}).items():
                self.positions[asset] = Position.from_dict(pos_data)
            
            # Load closed positions
            self.closed_positions = []
            for pos_data in data.get('closed_positions', []):
                self.closed_positions.append(Position.from_dict(pos_data))
            
            # Load configuration
            self.max_hold_hours = data.get('max_hold_hours', 336)
            
            self.logger.info(f"Loaded {len(self.positions)} open and "
                           f"{len(self.closed_positions)} closed positions from {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error loading positions: {e}")
    
    def reset(self) -> None:
        """Reset position manager (clear all positions)."""
        self.positions.clear()
        self.closed_positions.clear()
        self.logger.info("Position manager reset - all positions cleared")
    
    def validate_positions(self) -> Dict:
        """
        Validate position data integrity.
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'status': 'pass',
            'issues': [],
            'warnings': []
        }
        
        # Check open positions
        for asset, position in self.positions.items():
            if position.status != PositionStatus.OPEN:
                validation_results['issues'].append(
                    f"Open position {asset} has status {position.status.value}"
                )
                validation_results['status'] = 'fail'
            
            if position.exit_time is not None:
                validation_results['warnings'].append(
                    f"Open position {asset} has exit_time set"
                )
            
            if position.is_expired:
                validation_results['warnings'].append(
                    f"Open position {asset} has exceeded max holding period"
                )
        
        # Check closed positions
        for i, position in enumerate(self.closed_positions):
            if position.status == PositionStatus.OPEN:
                validation_results['issues'].append(
                    f"Closed position {i} ({position.asset}) has status OPEN"
                )
                validation_results['status'] = 'fail'
            
            if position.exit_time is None:
                validation_results['issues'].append(
                    f"Closed position {i} ({position.asset}) has no exit_time"
                )
                validation_results['status'] = 'fail'
        
        return validation_results