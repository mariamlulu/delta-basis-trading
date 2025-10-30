"""
Trade execution simulator with realistic cost modeling.

This module simulates realistic trade execution including fees,
slippage, and market impact for backtesting purposes.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
from dataclasses import dataclass
from enum import Enum

from backtest.portfolio import Trade, Portfolio
from signals.position_manager import Position


class OrderType(Enum):
    """Order type enumeration."""
    MARKET = "market"
    LIMIT = "limit"


class MarketSide(Enum):
    """Market side enumeration."""
    SPOT = "spot"
    PERPETUAL = "perpetual"


@dataclass
class ExecutionResult:
    """Trade execution result."""
    executed_price: float
    executed_quantity: float
    fees_paid: float
    slippage_cost: float
    execution_timestamp: datetime
    order_type: OrderType
    market_side: MarketSide
    
    # Execution details
    base_price: float
    slippage_bps: float
    fee_rate: float
    
    def total_cost(self) -> float:
        """Calculate total execution cost."""
        return self.fees_paid + self.slippage_cost


class ExecutionSimulator:
    """
    Trade execution simulator with realistic cost modeling.
    
    This class simulates realistic trade execution including maker/taker fees,
    slippage, market impact, and execution timing for backtesting.
    """
    
    def __init__(self, maker_fee: float = 0.0002, taker_fee: float = 0.0005,
                 slippage_pct: float = 0.0005, leverage: float = 3.0):
        """
        Initialize execution simulator.
        
        Args:
            maker_fee: Maker fee rate (default: 0.02%)
            taker_fee: Taker fee rate (default: 0.05%)
            slippage_pct: Slippage percentage per side (default: 0.05%)
            leverage: Leverage for perpetual futures (default: 3x)
        """
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.slippage_pct = slippage_pct
        self.leverage = leverage
        
        self.logger = logging.getLogger(__name__)
        
        # Execution statistics
        self.total_executions = 0
        self.total_fees_paid = 0.0
        self.total_slippage_cost = 0.0
    
    def execute_trade(self, trade: Trade, market_data: pd.Series, 
                     order_type: OrderType = OrderType.MARKET) -> Tuple[ExecutionResult, ExecutionResult]:
        """
        Execute a delta-neutral trade (spot + perpetual).
        
        Args:
            trade: Trade object with execution details
            market_data: Market data row with OHLCV prices
            order_type: Order type (market or limit)
            
        Returns:
            Tuple of (spot_execution_result, perp_execution_result)
        """
        try:
            # Execute spot component
            spot_result = None
            if trade.spot_quantity != 0:
                spot_result = self._execute_single_leg(
                    asset=trade.asset,
                    quantity=trade.spot_quantity,
                    base_price=trade.spot_price,
                    market_data=market_data,
                    market_side=MarketSide.SPOT,
                    order_type=order_type,
                    timestamp=trade.timestamp
                )
            
            # Execute perpetual component
            perp_result = None
            if trade.perp_quantity != 0:
                perp_result = self._execute_single_leg(
                    asset=trade.asset,
                    quantity=trade.perp_quantity,
                    base_price=trade.perp_price,
                    market_data=market_data,
                    market_side=MarketSide.PERPETUAL,
                    order_type=order_type,
                    timestamp=trade.timestamp
                )
            
            # Update trade with execution results
            if spot_result:
                trade.fees_paid += spot_result.fees_paid
                trade.slippage_cost += spot_result.slippage_cost
            
            if perp_result:
                trade.fees_paid += perp_result.fees_paid
                trade.slippage_cost += perp_result.slippage_cost
            
            # Update statistics
            self.total_executions += 1
            self.total_fees_paid += trade.fees_paid
            self.total_slippage_cost += trade.slippage_cost
            
            self.logger.debug(f"Executed trade {trade.trade_id}: "
                            f"fees={trade.fees_paid:.4f}, slippage={trade.slippage_cost:.4f}")
            
            return spot_result, perp_result
            
        except Exception as e:
            self.logger.error(f"Error executing trade {trade.trade_id}: {e}")
            raise
    
    def _execute_single_leg(self, asset: str, quantity: float, base_price: float,
                           market_data: pd.Series, market_side: MarketSide,
                           order_type: OrderType, timestamp: datetime) -> ExecutionResult:
        """
        Execute a single leg of a trade.
        
        Args:
            asset: Asset symbol
            quantity: Quantity to trade (positive = buy, negative = sell)
            base_price: Base price for execution
            market_data: Market data row
            market_side: Spot or perpetual market
            order_type: Market or limit order
            timestamp: Execution timestamp
            
        Returns:
            ExecutionResult object
        """
        try:
            # Determine if buying or selling
            is_buy = quantity > 0
            abs_quantity = abs(quantity)
            
            # Get execution price with slippage
            execution_price = self._calculate_execution_price(
                base_price, is_buy, market_data, market_side, order_type
            )
            
            # Calculate slippage cost
            slippage_bps = abs(execution_price - base_price) / base_price * 10000
            slippage_cost = abs_quantity * abs(execution_price - base_price)
            
            # Calculate fees
            notional_value = abs_quantity * execution_price
            fee_rate = self._get_fee_rate(order_type, market_side)
            fees_paid = notional_value * fee_rate
            
            # Apply leverage adjustment for perpetuals
            if market_side == MarketSide.PERPETUAL:
                # Perpetual fees are on notional, but margin requirement is reduced
                margin_used = notional_value / self.leverage
            else:
                margin_used = notional_value
            
            result = ExecutionResult(
                executed_price=execution_price,
                executed_quantity=quantity,
                fees_paid=fees_paid,
                slippage_cost=slippage_cost,
                execution_timestamp=timestamp,
                order_type=order_type,
                market_side=market_side,
                base_price=base_price,
                slippage_bps=slippage_bps,
                fee_rate=fee_rate
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error executing single leg: {e}")
            raise
    
    def _calculate_execution_price(self, base_price: float, is_buy: bool,
                                 market_data: pd.Series, market_side: MarketSide,
                                 order_type: OrderType) -> float:
        """
        Calculate realistic execution price including slippage.
        
        Args:
            base_price: Base price (close price)
            is_buy: True if buying, False if selling
            market_data: Market data with OHLC prices
            market_side: Spot or perpetual market
            order_type: Market or limit order
            
        Returns:
            Execution price
        """
        try:
            # Get OHLC prices
            open_price = market_data.get('open', base_price)
            high_price = market_data.get('high', base_price)
            low_price = market_data.get('low', base_price)
            close_price = market_data.get('close', base_price)
            
            if order_type == OrderType.MARKET:
                # Market orders: execute at next bar open with slippage
                execution_price = open_price
                
                # Add slippage based on direction
                if is_buy:
                    # Buying: price moves against us (higher)
                    slippage_adjustment = execution_price * self.slippage_pct
                    execution_price += slippage_adjustment
                    
                    # Ensure we don't exceed the high of the bar
                    execution_price = min(execution_price, high_price)
                else:
                    # Selling: price moves against us (lower)
                    slippage_adjustment = execution_price * self.slippage_pct
                    execution_price -= slippage_adjustment
                    
                    # Ensure we don't go below the low of the bar
                    execution_price = max(execution_price, low_price)
            
            else:  # LIMIT order
                # Limit orders: better execution but may not fill
                # For simplicity, assume limit orders execute at mid-price
                execution_price = (high_price + low_price) / 2
                
                # Add minimal slippage for limit orders
                if is_buy:
                    execution_price += execution_price * (self.slippage_pct * 0.5)
                else:
                    execution_price -= execution_price * (self.slippage_pct * 0.5)
            
            # Add market-specific adjustments
            if market_side == MarketSide.PERPETUAL:
                # Perpetual markets may have slightly different pricing
                # Add small basis adjustment
                basis_adjustment = execution_price * 0.0001  # 1 bps
                if is_buy:
                    execution_price += basis_adjustment
                else:
                    execution_price -= basis_adjustment
            
            return execution_price
            
        except Exception as e:
            self.logger.error(f"Error calculating execution price: {e}")
            return base_price
    
    def _get_fee_rate(self, order_type: OrderType, market_side: MarketSide) -> float:
        """
        Get fee rate based on order type and market.
        
        Args:
            order_type: Market or limit order
            market_side: Spot or perpetual market
            
        Returns:
            Fee rate as decimal
        """
        if order_type == OrderType.MARKET:
            # Market orders are takers
            base_fee = self.taker_fee
        else:
            # Limit orders are makers (assuming they provide liquidity)
            base_fee = self.maker_fee
        
        # Perpetual markets may have different fee structures
        if market_side == MarketSide.PERPETUAL:
            # Some exchanges have lower perp fees
            base_fee *= 0.9  # 10% discount for perps
        
        return base_fee
    
    def simulate_market_impact(self, quantity: float, asset: str, 
                             market_data: pd.Series) -> float:
        """
        Simulate market impact based on trade size.
        
        Args:
            quantity: Trade quantity
            asset: Asset symbol
            market_data: Market data row
            
        Returns:
            Market impact as price adjustment factor
        """
        try:
            # Get volume for impact calculation
            volume = market_data.get('volume', 1000000)  # Default volume
            
            # Calculate trade size relative to volume
            notional_volume = volume * market_data.get('close', 100)
            trade_notional = abs(quantity) * market_data.get('close', 100)
            
            volume_ratio = trade_notional / notional_volume if notional_volume > 0 else 0
            
            # Market impact model: square root of volume ratio
            # Impact increases with trade size but with diminishing returns
            impact_factor = np.sqrt(volume_ratio) * 0.001  # Max 0.1% for 100% of volume
            
            # Cap maximum impact
            impact_factor = min(impact_factor, 0.005)  # Max 0.5% impact
            
            return impact_factor
            
        except Exception as e:
            self.logger.error(f"Error calculating market impact: {e}")
            return 0.0
    
    def get_execution_statistics(self) -> Dict:
        """
        Get execution statistics.
        
        Returns:
            Dictionary with execution statistics
        """
        avg_fees = self.total_fees_paid / self.total_executions if self.total_executions > 0 else 0
        avg_slippage = self.total_slippage_cost / self.total_executions if self.total_executions > 0 else 0
        
        return {
            'total_executions': self.total_executions,
            'total_fees_paid': self.total_fees_paid,
            'total_slippage_cost': self.total_slippage_cost,
            'average_fees_per_trade': avg_fees,
            'average_slippage_per_trade': avg_slippage,
            'total_execution_cost': self.total_fees_paid + self.total_slippage_cost,
            'maker_fee_rate': self.maker_fee,
            'taker_fee_rate': self.taker_fee,
            'slippage_rate': self.slippage_pct
        }
    
    def estimate_execution_cost(self, notional_value: float, 
                              order_type: OrderType = OrderType.MARKET,
                              market_side: MarketSide = MarketSide.SPOT) -> Dict:
        """
        Estimate execution cost for a given trade size.
        
        Args:
            notional_value: Notional value of the trade
            order_type: Order type
            market_side: Market side
            
        Returns:
            Dictionary with cost estimates
        """
        fee_rate = self._get_fee_rate(order_type, market_side)
        fees = notional_value * fee_rate
        
        # Estimate slippage cost
        slippage_cost = notional_value * self.slippage_pct
        
        total_cost = fees + slippage_cost
        cost_bps = (total_cost / notional_value) * 10000
        
        return {
            'notional_value': notional_value,
            'estimated_fees': fees,
            'estimated_slippage': slippage_cost,
            'total_estimated_cost': total_cost,
            'cost_basis_points': cost_bps,
            'fee_rate': fee_rate,
            'slippage_rate': self.slippage_pct
        }
    
    def reset_statistics(self) -> None:
        """Reset execution statistics."""
        self.total_executions = 0
        self.total_fees_paid = 0.0
        self.total_slippage_cost = 0.0
        
        self.logger.info("Execution statistics reset")
    
    def validate_execution_parameters(self) -> Dict:
        """
        Validate execution parameters.
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'status': 'pass',
            'issues': [],
            'warnings': []
        }
        
        # Check fee rates
        if self.maker_fee < 0 or self.maker_fee > 0.01:  # 0-1%
            validation_results['issues'].append(f"Invalid maker fee: {self.maker_fee}")
            validation_results['status'] = 'fail'
        
        if self.taker_fee < 0 or self.taker_fee > 0.01:  # 0-1%
            validation_results['issues'].append(f"Invalid taker fee: {self.taker_fee}")
            validation_results['status'] = 'fail'
        
        if self.taker_fee < self.maker_fee:
            validation_results['warnings'].append("Taker fee is less than maker fee")
        
        # Check slippage
        if self.slippage_pct < 0 or self.slippage_pct > 0.01:  # 0-1%
            validation_results['issues'].append(f"Invalid slippage: {self.slippage_pct}")
            validation_results['status'] = 'fail'
        
        # Check leverage
        if self.leverage < 1 or self.leverage > 100:
            validation_results['issues'].append(f"Invalid leverage: {self.leverage}")
            validation_results['status'] = 'fail'
        
        return validation_results