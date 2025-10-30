"""
Portfolio management system for backtesting.

This module manages portfolio state, NAV tracking, position sizing,
and performance metrics during backtesting simulation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass, asdict
from enum import Enum
import json

from signals.position_manager import Position, PositionDirection, PositionStatus


@dataclass
class Trade:
    """Trade execution record."""
    trade_id: str
    timestamp: datetime
    asset: str
    action: str  # 'open_long', 'open_short', 'close'
    spot_price: float
    perp_price: float
    spot_quantity: float
    perp_quantity: float
    spot_notional: float
    perp_notional: float
    fees_paid: float
    slippage_cost: float
    z_score: float
    basis_spread: float
    
    # Position reference
    position_id: Optional[str] = None
    
    # Metadata
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict:
        """Convert trade to dictionary."""
        result = asdict(self)
        result['timestamp'] = self.timestamp.isoformat()
        return result


@dataclass
class PortfolioSnapshot:
    """Portfolio state snapshot."""
    timestamp: datetime
    nav: float
    cash: float
    spot_positions_value: float
    perp_positions_value: float
    unrealized_pnl: float
    realized_pnl: float
    total_fees: float
    total_funding: float
    open_positions_count: int
    
    def to_dict(self) -> Dict:
        """Convert snapshot to dictionary."""
        result = asdict(self)
        result['timestamp'] = self.timestamp.isoformat()
        return result


class Portfolio:
    """
    Portfolio management system for backtesting.
    
    This class manages portfolio state including NAV, cash, positions,
    and performance tracking during backtesting simulation.
    """
    
    def __init__(self, initial_capital: float = 100000.0, notional_fraction: float = 0.5):
        """
        Initialize portfolio.
        
        Args:
            initial_capital: Starting capital in USD
            notional_fraction: Fraction of NAV to use per trade
        """
        self.initial_capital = initial_capital
        self.notional_fraction = notional_fraction
        
        # Portfolio state
        self.cash = initial_capital
        self.nav = initial_capital
        
        # Position tracking
        self.spot_positions: Dict[str, float] = {}  # asset -> quantity
        self.perp_positions: Dict[str, float] = {}  # asset -> quantity
        self.open_positions: Dict[str, Position] = {}  # position_id -> Position
        self.closed_positions: List[Position] = []  # List of closed positions
        
        # Performance tracking
        self.realized_pnl = 0.0
        self.total_fees = 0.0
        self.total_funding = 0.0
        self.trades: List[Trade] = []
        self.snapshots: List[PortfolioSnapshot] = []
        
        # Counters
        self.trade_counter = 0
        self.position_counter = 0
        
        self.logger = logging.getLogger(__name__)
        
        # Take initial snapshot
        self._take_snapshot(datetime.now())
    
    def calculate_position_size(self, asset_price: float) -> float:
        """
        Calculate position size based on current NAV and notional fraction.
        
        Args:
            asset_price: Current asset price
            
        Returns:
            Position size in base currency units
        """
        notional_value = self.nav * self.notional_fraction
        position_size = notional_value / asset_price
        
        return position_size
    
    def can_open_position(self, notional_value: float) -> bool:
        """
        Check if portfolio has sufficient capital to open a position.
        
        Args:
            notional_value: Required notional value for the position
            
        Returns:
            True if position can be opened
        """
        # Require at least 10% cash buffer
        required_cash = notional_value * 1.1
        return self.cash >= required_cash
    
    def open_delta_neutral_position(self, position: Position, spot_price: float, 
                                  perp_price: float, leverage: float = 3.0) -> Tuple[Trade, Trade]:
        """
        Open a delta-neutral position (spot + perpetual futures).
        
        Args:
            position: Position object with entry details
            spot_price: Current spot price
            perp_price: Current perpetual price
            leverage: Leverage for perpetual futures
            
        Returns:
            Tuple of (spot_trade, perp_trade)
        """
        try:
            # Calculate position sizes
            notional_value = self.nav * self.notional_fraction
            spot_quantity = notional_value / spot_price
            
            # For delta-neutral: perp quantity should offset spot exposure
            # Apply leverage to perpetual position
            perp_notional = notional_value * leverage
            perp_quantity = perp_notional / perp_price
            
            # Adjust quantities based on position direction
            if position.direction == PositionDirection.LONG_BASIS:
                # Long basis: long spot, short perp
                spot_side = 1.0  # Buy spot
                perp_side = -1.0  # Sell perp
            else:  # SHORT_BASIS
                # Short basis: short spot, long perp
                spot_side = -1.0  # Sell spot
                perp_side = 1.0  # Buy perp
            
            spot_quantity *= spot_side
            perp_quantity *= perp_side
            
            # Check if we have sufficient capital
            if not self.can_open_position(notional_value):
                raise ValueError("Insufficient capital to open position")
            
            # Create trades
            position_id = f"pos_{self.position_counter}"
            self.position_counter += 1
            
            spot_trade = Trade(
                trade_id=f"trade_{self.trade_counter}",
                timestamp=position.entry_time,
                asset=position.asset,
                action=f"open_{position.direction.value}_spot",
                spot_price=spot_price,
                perp_price=perp_price,
                spot_quantity=spot_quantity,
                perp_quantity=0.0,
                spot_notional=abs(spot_quantity * spot_price),
                perp_notional=0.0,
                fees_paid=0.0,  # Will be calculated by execution simulator
                slippage_cost=0.0,  # Will be calculated by execution simulator
                z_score=position.entry_z_score,
                basis_spread=position.entry_basis_spread,
                position_id=position_id
            )
            self.trade_counter += 1
            
            perp_trade = Trade(
                trade_id=f"trade_{self.trade_counter}",
                timestamp=position.entry_time,
                asset=position.asset,
                action=f"open_{position.direction.value}_perp",
                spot_price=spot_price,
                perp_price=perp_price,
                spot_quantity=0.0,
                perp_quantity=perp_quantity,
                spot_notional=0.0,
                perp_notional=abs(perp_quantity * perp_price),
                fees_paid=0.0,  # Will be calculated by execution simulator
                slippage_cost=0.0,  # Will be calculated by execution simulator
                z_score=position.entry_z_score,
                basis_spread=position.entry_basis_spread,
                position_id=position_id
            )
            self.trade_counter += 1
            
            # Update portfolio positions
            if position.asset not in self.spot_positions:
                self.spot_positions[position.asset] = 0.0
            if position.asset not in self.perp_positions:
                self.perp_positions[position.asset] = 0.0
            
            self.spot_positions[position.asset] += spot_quantity
            self.perp_positions[position.asset] += perp_quantity
            
            # Store position
            position.metadata['position_id'] = position_id
            position.metadata['spot_quantity'] = spot_quantity
            position.metadata['perp_quantity'] = perp_quantity
            self.open_positions[position_id] = position
            
            # Update cash (reserve for margin requirements)
            margin_requirement = notional_value * 0.1  # 10% margin
            self.cash -= margin_requirement
            
            self.logger.info(f"Opened delta-neutral position {position_id} for {position.asset}: "
                           f"spot_qty={spot_quantity:.4f}, perp_qty={perp_quantity:.4f}")
            
            return spot_trade, perp_trade
            
        except Exception as e:
            self.logger.error(f"Error opening position: {e}")
            raise
    
    def close_delta_neutral_position(self, position: Position, spot_price: float, 
                                   perp_price: float) -> Tuple[Trade, Trade]:
        """
        Close a delta-neutral position.
        
        Args:
            position: Position object with exit details
            spot_price: Current spot price
            perp_price: Current perpetual price
            
        Returns:
            Tuple of (spot_trade, perp_trade)
        """
        try:
            position_id = position.metadata.get('position_id')
            if not position_id or position_id not in self.open_positions:
                raise ValueError(f"Position not found: {position_id}")
            
            # Get original quantities
            spot_quantity = position.metadata.get('spot_quantity', 0.0)
            perp_quantity = position.metadata.get('perp_quantity', 0.0)
            
            # Create closing trades (opposite of opening trades)
            spot_trade = Trade(
                trade_id=f"trade_{self.trade_counter}",
                timestamp=position.exit_time,
                asset=position.asset,
                action=f"close_{position.direction.value}_spot",
                spot_price=spot_price,
                perp_price=perp_price,
                spot_quantity=-spot_quantity,  # Opposite of opening
                perp_quantity=0.0,
                spot_notional=abs(spot_quantity * spot_price),
                perp_notional=0.0,
                fees_paid=0.0,  # Will be calculated by execution simulator
                slippage_cost=0.0,  # Will be calculated by execution simulator
                z_score=position.exit_z_score,
                basis_spread=position.exit_basis_spread,
                position_id=position_id
            )
            self.trade_counter += 1
            
            perp_trade = Trade(
                trade_id=f"trade_{self.trade_counter}",
                timestamp=position.exit_time,
                asset=position.asset,
                action=f"close_{position.direction.value}_perp",
                spot_price=spot_price,
                perp_price=perp_price,
                spot_quantity=0.0,
                perp_quantity=-perp_quantity,  # Opposite of opening
                spot_notional=0.0,
                perp_notional=abs(perp_quantity * perp_price),
                fees_paid=0.0,  # Will be calculated by execution simulator
                slippage_cost=0.0,  # Will be calculated by execution simulator
                z_score=position.exit_z_score,
                basis_spread=position.exit_basis_spread,
                position_id=position_id
            )
            self.trade_counter += 1
            
            # Update portfolio positions
            self.spot_positions[position.asset] -= spot_quantity
            self.perp_positions[position.asset] -= perp_quantity
            
            # Calculate realized P&L
            entry_spot_price = position.entry_spot_price
            entry_perp_price = position.entry_perp_price
            
            spot_pnl = spot_quantity * (spot_price - entry_spot_price)
            perp_pnl = perp_quantity * (perp_price - entry_perp_price)
            total_pnl = spot_pnl + perp_pnl
            
            # Update position P&L
            position.pnl = total_pnl
            self.realized_pnl += total_pnl
            
            # Release margin and add P&L to cash
            margin_requirement = self.nav * self.notional_fraction * 0.1
            self.cash += margin_requirement + total_pnl
            
            # Remove from open positions and add to closed positions
            del self.open_positions[position_id]
            self.closed_positions.append(position)
            
            self.logger.info(f"Closed position {position_id} for {position.asset}: "
                           f"pnl={total_pnl:.2f}, spot_pnl={spot_pnl:.2f}, perp_pnl={perp_pnl:.2f}")
            
            return spot_trade, perp_trade
            
        except Exception as e:
            self.logger.error(f"Error closing position: {e}")
            raise
    
    def add_trade(self, trade: Trade) -> None:
        """Add a trade to the portfolio."""
        self.trades.append(trade)
        
        # Update fees
        self.total_fees += trade.fees_paid
        
        # Update cash for fees and slippage
        self.cash -= (trade.fees_paid + trade.slippage_cost)
    
    def add_funding_payment(self, asset: str, amount: float, timestamp: datetime) -> None:
        """
        Add funding payment for perpetual positions.
        
        Args:
            asset: Asset symbol
            amount: Funding payment amount (positive = received, negative = paid)
            timestamp: Payment timestamp
        """
        self.total_funding += amount
        self.cash += amount
        
        self.logger.debug(f"Funding payment for {asset}: {amount:.4f} at {timestamp}")
    
    def update_nav(self, current_prices: Dict[str, Dict[str, float]], timestamp: datetime) -> None:
        """
        Update NAV based on current market prices.
        
        Args:
            current_prices: Dict with asset -> {'spot': price, 'perp': price}
            timestamp: Current timestamp
        """
        try:
            # Start with cash
            total_value = self.cash
            
            # Add value of spot positions
            spot_value = 0.0
            for asset, quantity in self.spot_positions.items():
                if asset in current_prices and quantity != 0:
                    spot_price = current_prices[asset]['spot']
                    spot_value += quantity * spot_price
            
            # Add value of perpetual positions
            perp_value = 0.0
            for asset, quantity in self.perp_positions.items():
                if asset in current_prices and quantity != 0:
                    perp_price = current_prices[asset]['perp']
                    perp_value += quantity * perp_price
            
            # Calculate unrealized P&L
            unrealized_pnl = 0.0
            for position_id, position in self.open_positions.items():
                if position.asset in current_prices:
                    current_spot = current_prices[position.asset]['spot']
                    current_perp = current_prices[position.asset]['perp']
                    
                    spot_qty = position.metadata.get('spot_quantity', 0.0)
                    perp_qty = position.metadata.get('perp_quantity', 0.0)
                    
                    spot_unrealized = spot_qty * (current_spot - position.entry_spot_price)
                    perp_unrealized = perp_qty * (current_perp - position.entry_perp_price)
                    
                    unrealized_pnl += spot_unrealized + perp_unrealized
            
            # Update NAV
            self.nav = total_value + unrealized_pnl
            
            # Take snapshot
            snapshot = PortfolioSnapshot(
                timestamp=timestamp,
                nav=self.nav,
                cash=self.cash,
                spot_positions_value=spot_value,
                perp_positions_value=perp_value,
                unrealized_pnl=unrealized_pnl,
                realized_pnl=self.realized_pnl,
                total_fees=self.total_fees,
                total_funding=self.total_funding,
                open_positions_count=len(self.open_positions)
            )
            
            self.snapshots.append(snapshot)
            
        except Exception as e:
            self.logger.error(f"Error updating NAV: {e}")
    
    def _take_snapshot(self, timestamp: datetime) -> None:
        """Take a portfolio snapshot."""
        snapshot = PortfolioSnapshot(
            timestamp=timestamp,
            nav=self.nav,
            cash=self.cash,
            spot_positions_value=0.0,
            perp_positions_value=0.0,
            unrealized_pnl=0.0,
            realized_pnl=self.realized_pnl,
            total_fees=self.total_fees,
            total_funding=self.total_funding,
            open_positions_count=len(self.open_positions)
        )
        
        self.snapshots.append(snapshot)
    
    def get_performance_metrics(self) -> Dict:
        """Calculate portfolio performance metrics."""
        if len(self.snapshots) < 2:
            return {}
        
        # Convert snapshots to DataFrame for easier analysis
        snapshot_data = [snap.to_dict() for snap in self.snapshots]
        df = pd.DataFrame(snapshot_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
        df = df.sort_values('timestamp')
        
        # Calculate returns
        df['returns'] = df['nav'].pct_change()
        df['cumulative_returns'] = (df['nav'] / self.initial_capital) - 1
        
        # Basic metrics
        total_return = (self.nav / self.initial_capital) - 1
        
        # Calculate drawdown
        df['peak'] = df['nav'].expanding().max()
        df['drawdown'] = (df['nav'] - df['peak']) / df['peak']
        max_drawdown = df['drawdown'].min()
        
        # Time-based metrics
        start_date = df['timestamp'].iloc[0]
        end_date = df['timestamp'].iloc[-1]
        total_days = (end_date - start_date).days
        
        # Annualized return
        if total_days > 0:
            annualized_return = ((1 + total_return) ** (365 / total_days)) - 1
        else:
            annualized_return = 0.0
        
        # Volatility (annualized)
        returns_clean = df['returns'].dropna()
        if len(returns_clean) > 1:
            volatility = returns_clean.std() * np.sqrt(365 * 24)  # Assuming hourly data
            sharpe_ratio = annualized_return / volatility if volatility > 0 else 0.0
        else:
            volatility = 0.0
            sharpe_ratio = 0.0
        
        # Trade statistics
        if self.trades:
            trade_pnls = []
            for trade in self.trades:
                if 'close' in trade.action:
                    # Find corresponding position
                    for pos in self.open_positions.values():
                        if pos.metadata.get('position_id') == trade.position_id:
                            trade_pnls.append(pos.pnl)
                            break
            
            if trade_pnls:
                win_rate = sum(1 for pnl in trade_pnls if pnl > 0) / len(trade_pnls)
                avg_win = np.mean([pnl for pnl in trade_pnls if pnl > 0]) if any(pnl > 0 for pnl in trade_pnls) else 0
                avg_loss = np.mean([pnl for pnl in trade_pnls if pnl < 0]) if any(pnl < 0 for pnl in trade_pnls) else 0
                profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
            else:
                win_rate = 0.0
                avg_win = 0.0
                avg_loss = 0.0
                profit_factor = 0.0
        else:
            win_rate = 0.0
            avg_win = 0.0
            avg_loss = 0.0
            profit_factor = 0.0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.trades),
            'total_fees': self.total_fees,
            'total_funding': self.total_funding,
            'final_nav': self.nav,
            'initial_capital': self.initial_capital
        }
    
    def get_equity_curve(self) -> pd.DataFrame:
        """Get equity curve as DataFrame."""
        if not self.snapshots:
            return pd.DataFrame()
        
        snapshot_data = [snap.to_dict() for snap in self.snapshots]
        df = pd.DataFrame(snapshot_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
        df = df.sort_values('timestamp')
        
        # Calculate additional metrics
        df['returns'] = df['nav'].pct_change()
        df['cumulative_returns'] = (df['nav'] / self.initial_capital) - 1
        df['peak'] = df['nav'].expanding().max()
        df['drawdown'] = (df['nav'] - df['peak']) / df['peak']
        
        return df
    
    def get_trades_dataframe(self) -> pd.DataFrame:
        """Get trades as DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        
        trade_data = [trade.to_dict() for trade in self.trades]
        df = pd.DataFrame(trade_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        return df
    
    def reset(self) -> None:
        """Reset portfolio to initial state."""
        self.cash = self.initial_capital
        self.nav = self.initial_capital
        self.spot_positions.clear()
        self.perp_positions.clear()
        self.open_positions.clear()
        self.realized_pnl = 0.0
        self.total_fees = 0.0
        self.total_funding = 0.0
        self.trades.clear()
        self.snapshots.clear()
        self.trade_counter = 0
        self.position_counter = 0
        
        # Take initial snapshot
        self._take_snapshot(datetime.now())
        
        self.logger.info("Portfolio reset to initial state")