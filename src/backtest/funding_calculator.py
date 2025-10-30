"""
Funding payment calculator for perpetual futures.

This module calculates funding payments for perpetual futures positions
based on funding rates and position sizes during backtesting.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass

from backtest.portfolio import Portfolio
from signals.position_manager import Position


@dataclass
class FundingPayment:
    """Funding payment record."""
    timestamp: datetime
    asset: str
    position_id: str
    funding_rate: float
    position_size: float
    notional_value: float
    payment_amount: float  # Positive = received, negative = paid
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'asset': self.asset,
            'position_id': self.position_id,
            'funding_rate': self.funding_rate,
            'position_size': self.position_size,
            'notional_value': self.notional_value,
            'payment_amount': self.payment_amount
        }


class FundingCalculator:
    """
    Funding payment calculator for perpetual futures.
    
    This class calculates funding payments for open perpetual futures positions
    based on historical funding rates and position details.
    """
    
    def __init__(self, funding_interval_hours: int = 8):
        """
        Initialize funding calculator.
        
        Args:
            funding_interval_hours: Hours between funding payments (default: 8)
        """
        self.funding_interval_hours = funding_interval_hours
        self.funding_payments: List[FundingPayment] = []
        
        self.logger = logging.getLogger(__name__)
        
        # Statistics
        self.total_funding_received = 0.0
        self.total_funding_paid = 0.0
    
    def calculate_funding_payments(self, portfolio: Portfolio, 
                                 funding_data: Dict[str, pd.DataFrame],
                                 start_time: datetime, end_time: datetime) -> List[FundingPayment]:
        """
        Calculate funding payments for all open positions in a time period.
        
        Args:
            portfolio: Portfolio with open positions
            funding_data: Dictionary with asset -> funding rate DataFrame
            start_time: Start of calculation period
            end_time: End of calculation period
            
        Returns:
            List of FundingPayment objects
        """
        payments = []
        
        try:
            # Get funding timestamps in the period
            funding_times = self._get_funding_timestamps(start_time, end_time)
            
            for funding_time in funding_times:
                # Calculate payments for each open position at this time
                for position_id, position in portfolio.open_positions.items():
                    # Check if position was open at funding time
                    if (position.entry_time <= funding_time and 
                        (position.exit_time is None or position.exit_time > funding_time)):
                        
                        payment = self._calculate_single_funding_payment(
                            position, funding_time, funding_data
                        )
                        
                        if payment:
                            payments.append(payment)
                            
                            # Apply payment to portfolio
                            portfolio.add_funding_payment(
                                payment.asset, payment.payment_amount, payment.timestamp
                            )
            
            # Update statistics
            for payment in payments:
                if payment.payment_amount > 0:
                    self.total_funding_received += payment.payment_amount
                else:
                    self.total_funding_paid += abs(payment.payment_amount)
            
            self.funding_payments.extend(payments)
            
            self.logger.info(f"Calculated {len(payments)} funding payments from "
                           f"{start_time} to {end_time}")
            
            return payments
            
        except Exception as e:
            self.logger.error(f"Error calculating funding payments: {e}")
            return []
    
    def _calculate_single_funding_payment(self, position: Position, 
                                        funding_time: datetime,
                                        funding_data: Dict[str, pd.DataFrame]) -> Optional[FundingPayment]:
        """
        Calculate funding payment for a single position at a specific time.
        
        Args:
            position: Position object
            funding_time: Funding payment timestamp
            funding_data: Funding rate data
            
        Returns:
            FundingPayment object or None if no data available
        """
        try:
            asset = position.asset
            
            # Get funding rate data for this asset
            if asset not in funding_data:
                self.logger.warning(f"No funding data available for {asset}")
                return None
            
            funding_df = funding_data[asset]
            
            # Find funding rate at this time
            funding_rate = self._get_funding_rate_at_time(funding_df, funding_time)
            
            if funding_rate is None:
                self.logger.debug(f"No funding rate found for {asset} at {funding_time}")
                return None
            
            # Get position details
            position_id = position.metadata.get('position_id', 'unknown')
            perp_quantity = position.metadata.get('perp_quantity', 0.0)
            
            if perp_quantity == 0:
                return None  # No perpetual position
            
            # Calculate notional value at funding time
            # Use entry price as approximation (could be improved with mark price)
            notional_value = abs(perp_quantity) * position.entry_perp_price
            
            # Calculate funding payment
            # Funding payment = position_size * funding_rate * notional_value
            # Positive funding rate: longs pay shorts
            # Negative funding rate: shorts pay longs
            
            if perp_quantity > 0:  # Long perpetual position
                # Long pays when funding rate is positive
                payment_amount = -perp_quantity * funding_rate * position.entry_perp_price
            else:  # Short perpetual position
                # Short receives when funding rate is positive
                payment_amount = -perp_quantity * funding_rate * position.entry_perp_price
            
            funding_payment = FundingPayment(
                timestamp=funding_time,
                asset=asset,
                position_id=position_id,
                funding_rate=funding_rate,
                position_size=perp_quantity,
                notional_value=notional_value,
                payment_amount=payment_amount
            )
            
            self.logger.debug(f"Funding payment for {asset} position {position_id}: "
                            f"rate={funding_rate:.6f}, amount={payment_amount:.4f}")
            
            return funding_payment
            
        except Exception as e:
            self.logger.error(f"Error calculating single funding payment: {e}")
            return None
    
    def _get_funding_timestamps(self, start_time: datetime, end_time: datetime) -> List[datetime]:
        """
        Generate funding payment timestamps for a period.
        
        Args:
            start_time: Start of period
            end_time: End of period
            
        Returns:
            List of funding timestamps
        """
        funding_times = []
        
        # Find first funding time after start_time
        # Funding typically occurs at 00:00, 08:00, 16:00 UTC
        current_time = start_time.replace(minute=0, second=0, microsecond=0)
        
        # Align to funding schedule
        hours_since_midnight = current_time.hour
        next_funding_hour = ((hours_since_midnight // self.funding_interval_hours) + 1) * self.funding_interval_hours
        
        if next_funding_hour >= 24:
            current_time = current_time.replace(hour=0) + timedelta(days=1)
        else:
            current_time = current_time.replace(hour=next_funding_hour)
        
        # Generate funding times
        while current_time <= end_time:
            funding_times.append(current_time)
            current_time += timedelta(hours=self.funding_interval_hours)
        
        return funding_times
    
    def _get_funding_rate_at_time(self, funding_df: pd.DataFrame, 
                                 target_time: datetime) -> Optional[float]:
        """
        Get funding rate at a specific time.
        
        Args:
            funding_df: DataFrame with funding rate data
            target_time: Target timestamp
            
        Returns:
            Funding rate or None if not found
        """
        try:
            if funding_df.empty:
                return None
            
            # Ensure datetime column exists
            if 'datetime' not in funding_df.columns:
                if 'funding_time' in funding_df.columns:
                    funding_df['datetime'] = pd.to_datetime(funding_df['funding_time'])
                elif 'timestamp' in funding_df.columns:
                    funding_df['datetime'] = pd.to_datetime(funding_df['timestamp'], unit='ms')
                else:
                    self.logger.error("No datetime column found in funding data")
                    return None
            
            # Sort by datetime
            funding_df = funding_df.sort_values('datetime')
            
            # Find closest funding rate (within reasonable time window)
            time_diffs = abs(funding_df['datetime'] - target_time)
            min_diff_idx = time_diffs.idxmin()
            min_diff = time_diffs.min()
            
            # Only use funding rate if within 4 hours of target time
            if min_diff <= timedelta(hours=4):
                funding_rate = funding_df.loc[min_diff_idx, 'funding_rate']
                
                # Validate funding rate (should be small number, typically < 1%)
                if abs(funding_rate) > 0.01:  # 1%
                    self.logger.warning(f"Unusually high funding rate: {funding_rate}")
                
                return funding_rate
            else:
                return None
                
        except Exception as e:
            self.logger.error(f"Error getting funding rate: {e}")
            return None
    
    def get_funding_statistics(self) -> Dict:
        """
        Get funding payment statistics.
        
        Returns:
            Dictionary with funding statistics
        """
        if not self.funding_payments:
            return {}
        
        # Convert to DataFrame for analysis
        payment_data = [payment.to_dict() for payment in self.funding_payments]
        df = pd.DataFrame(payment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Calculate statistics
        total_payments = len(self.funding_payments)
        total_received = sum(p.payment_amount for p in self.funding_payments if p.payment_amount > 0)
        total_paid = sum(abs(p.payment_amount) for p in self.funding_payments if p.payment_amount < 0)
        net_funding = total_received - total_paid
        
        # Asset breakdown
        asset_stats = {}
        for asset in df['asset'].unique():
            asset_df = df[df['asset'] == asset]
            asset_received = asset_df[asset_df['payment_amount'] > 0]['payment_amount'].sum()
            asset_paid = abs(asset_df[asset_df['payment_amount'] < 0]['payment_amount'].sum())
            
            asset_stats[asset] = {
                'payments_count': len(asset_df),
                'total_received': asset_received,
                'total_paid': asset_paid,
                'net_funding': asset_received - asset_paid,
                'avg_funding_rate': asset_df['funding_rate'].mean(),
                'avg_payment': asset_df['payment_amount'].mean()
            }
        
        # Time-based statistics
        df['date'] = df['timestamp'].dt.date
        daily_funding = df.groupby('date')['payment_amount'].sum()
        
        return {
            'total_payments': total_payments,
            'total_received': total_received,
            'total_paid': total_paid,
            'net_funding': net_funding,
            'avg_payment': df['payment_amount'].mean(),
            'avg_funding_rate': df['funding_rate'].mean(),
            'funding_interval_hours': self.funding_interval_hours,
            'asset_breakdown': asset_stats,
            'daily_avg_funding': daily_funding.mean() if not daily_funding.empty else 0,
            'funding_volatility': daily_funding.std() if not daily_funding.empty else 0
        }
    
    def get_funding_dataframe(self) -> pd.DataFrame:
        """
        Get funding payments as DataFrame.
        
        Returns:
            DataFrame with funding payment data
        """
        if not self.funding_payments:
            return pd.DataFrame()
        
        payment_data = [payment.to_dict() for payment in self.funding_payments]
        df = pd.DataFrame(payment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        return df
    
    def estimate_funding_impact(self, position_size: float, asset_price: float,
                              avg_funding_rate: float, holding_days: float) -> Dict:
        """
        Estimate funding impact for a position.
        
        Args:
            position_size: Position size in base currency
            asset_price: Asset price
            avg_funding_rate: Average funding rate
            holding_days: Expected holding period in days
            
        Returns:
            Dictionary with funding estimates
        """
        try:
            # Calculate number of funding payments
            payments_per_day = 24 / self.funding_interval_hours
            total_payments = holding_days * payments_per_day
            
            # Calculate notional value
            notional_value = abs(position_size) * asset_price
            
            # Estimate total funding
            funding_per_payment = notional_value * avg_funding_rate
            total_funding = funding_per_payment * total_payments
            
            # Funding as percentage of notional
            funding_pct = (total_funding / notional_value) * 100
            
            return {
                'position_size': position_size,
                'notional_value': notional_value,
                'avg_funding_rate': avg_funding_rate,
                'holding_days': holding_days,
                'payments_per_day': payments_per_day,
                'total_payments': total_payments,
                'funding_per_payment': funding_per_payment,
                'total_estimated_funding': total_funding,
                'funding_percentage': funding_pct,
                'daily_funding_cost': total_funding / holding_days if holding_days > 0 else 0
            }
            
        except Exception as e:
            self.logger.error(f"Error estimating funding impact: {e}")
            return {}
    
    def validate_funding_data(self, funding_data: Dict[str, pd.DataFrame]) -> Dict:
        """
        Validate funding rate data quality.
        
        Args:
            funding_data: Dictionary with asset -> funding DataFrame
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'status': 'pass',
            'issues': [],
            'warnings': [],
            'asset_results': {}
        }
        
        for asset, df in funding_data.items():
            asset_results = {
                'record_count': len(df),
                'date_range': None,
                'issues': [],
                'warnings': []
            }
            
            if df.empty:
                asset_results['issues'].append("No funding data")
                validation_results['status'] = 'fail'
            else:
                # Check required columns
                required_cols = ['funding_rate']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    asset_results['issues'].append(f"Missing columns: {missing_cols}")
                    validation_results['status'] = 'fail'
                else:
                    # Check funding rate ranges
                    funding_rates = df['funding_rate'].dropna()
                    
                    if not funding_rates.empty:
                        min_rate = funding_rates.min()
                        max_rate = funding_rates.max()
                        
                        # Funding rates should typically be between -1% and 1%
                        if min_rate < -0.01 or max_rate > 0.01:
                            asset_results['warnings'].append(
                                f"Extreme funding rates: {min_rate:.4f} to {max_rate:.4f}"
                            )
                        
                        # Check for null values
                        null_count = df['funding_rate'].isnull().sum()
                        if null_count > 0:
                            asset_results['warnings'].append(f"Null funding rates: {null_count}")
                    
                    # Check date range
                    if 'datetime' in df.columns or 'funding_time' in df.columns:
                        date_col = 'datetime' if 'datetime' in df.columns else 'funding_time'
                        dates = pd.to_datetime(df[date_col])
                        asset_results['date_range'] = [
                            dates.min().isoformat(),
                            dates.max().isoformat()
                        ]
            
            validation_results['asset_results'][asset] = asset_results
            
            # Aggregate issues
            validation_results['issues'].extend([f"{asset}: {issue}" for issue in asset_results['issues']])
            validation_results['warnings'].extend([f"{asset}: {warning}" for warning in asset_results['warnings']])
        
        return validation_results
    
    def reset(self) -> None:
        """Reset funding calculator state."""
        self.funding_payments.clear()
        self.total_funding_received = 0.0
        self.total_funding_paid = 0.0
        
        self.logger.info("Funding calculator reset")