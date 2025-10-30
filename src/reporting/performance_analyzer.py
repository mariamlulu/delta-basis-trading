"""
Performance metrics calculator for trading strategy analysis.

This module provides comprehensive performance analysis including
risk-adjusted returns, drawdown analysis, and trading statistics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from scipy import stats
from dataclasses import dataclass

from backtest.backtest_engine import BacktestResults


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics container."""
    
    # Return metrics
    total_return: float
    annualized_return: float
    excess_return: float
    
    # Risk metrics
    volatility: float
    downside_volatility: float
    max_drawdown: float
    max_drawdown_duration: int
    var_95: float
    cvar_95: float
    
    # Risk-adjusted metrics
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    omega_ratio: float
    
    # Trading metrics
    total_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    avg_trade_duration: float
    
    # Consistency metrics
    monthly_win_rate: float
    best_month: float
    worst_month: float
    consistency_score: float
    
    # Cost metrics
    total_fees: float
    total_slippage: float
    total_funding: float
    cost_ratio: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'total_return': self.total_return,
            'annualized_return': self.annualized_return,
            'excess_return': self.excess_return,
            'volatility': self.volatility,
            'downside_volatility': self.downside_volatility,
            'max_drawdown': self.max_drawdown,
            'max_drawdown_duration': self.max_drawdown_duration,
            'var_95': self.var_95,
            'cvar_95': self.cvar_95,
            'sharpe_ratio': self.sharpe_ratio,
            'sortino_ratio': self.sortino_ratio,
            'calmar_ratio': self.calmar_ratio,
            'omega_ratio': self.omega_ratio,
            'total_trades': self.total_trades,
            'win_rate': self.win_rate,
            'profit_factor': self.profit_factor,
            'avg_win': self.avg_win,
            'avg_loss': self.avg_loss,
            'avg_trade_duration': self.avg_trade_duration,
            'monthly_win_rate': self.monthly_win_rate,
            'best_month': self.best_month,
            'worst_month': self.worst_month,
            'consistency_score': self.consistency_score,
            'total_fees': self.total_fees,
            'total_slippage': self.total_slippage,
            'total_funding': self.total_funding,
            'cost_ratio': self.cost_ratio
        }


class PerformanceAnalyzer:
    """
    Comprehensive performance metrics calculator.
    
    This class calculates detailed performance metrics including
    risk-adjusted returns, drawdown analysis, and trading statistics.
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        """
        Initialize performance analyzer.
        
        Args:
            risk_free_rate: Annual risk-free rate for Sharpe ratio calculation
        """
        self.risk_free_rate = risk_free_rate
        self.logger = logging.getLogger(__name__)
    
    def calculate_metrics(self, results: BacktestResults) -> PerformanceMetrics:
        """
        Calculate comprehensive performance metrics.
        
        Args:
            results: BacktestResults object
            
        Returns:
            PerformanceMetrics object
        """
        try:
            self.logger.info("Calculating comprehensive performance metrics")
            
            # Extract data
            equity_curve = results.equity_curve
            trades_df = results.trades
            positions_df = results.positions
            
            if equity_curve.empty:
                self.logger.warning("Empty equity curve, returning zero metrics")
                return self._get_zero_metrics()
            
            # Calculate return metrics
            return_metrics = self._calculate_return_metrics(equity_curve)
            
            # Calculate risk metrics
            risk_metrics = self._calculate_risk_metrics(equity_curve)
            
            # Calculate risk-adjusted metrics
            risk_adjusted_metrics = self._calculate_risk_adjusted_metrics(
                equity_curve, return_metrics, risk_metrics
            )
            
            # Calculate trading metrics
            trading_metrics = self._calculate_trading_metrics(trades_df, positions_df)
            
            # Calculate consistency metrics
            consistency_metrics = self._calculate_consistency_metrics(equity_curve)
            
            # Calculate cost metrics
            cost_metrics = self._calculate_cost_metrics(results)
            
            # Combine all metrics
            metrics = PerformanceMetrics(
                **return_metrics,
                **risk_metrics,
                **risk_adjusted_metrics,
                **trading_metrics,
                **consistency_metrics,
                **cost_metrics
            )
            
            self.logger.info("Performance metrics calculation completed")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculating performance metrics: {e}")
            return self._get_zero_metrics()
    
    def _calculate_return_metrics(self, equity_curve: pd.DataFrame) -> Dict:
        """Calculate return-based metrics."""
        try:
            if 'nav' not in equity_curve.columns or len(equity_curve) < 2:
                return {'total_return': 0.0, 'annualized_return': 0.0, 'excess_return': 0.0}
            
            # Calculate returns
            initial_nav = equity_curve['nav'].iloc[0]
            final_nav = equity_curve['nav'].iloc[-1]
            total_return = (final_nav / initial_nav) - 1
            
            # Calculate time period
            start_date = pd.to_datetime(equity_curve['timestamp'].iloc[0], format='mixed')
            end_date = pd.to_datetime(equity_curve['timestamp'].iloc[-1], format='mixed')
            total_days = (end_date - start_date).days
            
            # Annualized return
            if total_days > 0:
                years = total_days / 365.25
                annualized_return = ((1 + total_return) ** (1 / years)) - 1
            else:
                annualized_return = 0.0
            
            # Excess return over risk-free rate
            excess_return = annualized_return - self.risk_free_rate
            
            return {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'excess_return': excess_return
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating return metrics: {e}")
            return {'total_return': 0.0, 'annualized_return': 0.0, 'excess_return': 0.0}
    
    def _calculate_risk_metrics(self, equity_curve: pd.DataFrame) -> Dict:
        """Calculate risk-based metrics."""
        try:
            if 'returns' not in equity_curve.columns:
                equity_curve['returns'] = equity_curve['nav'].pct_change()
            
            returns = equity_curve['returns'].dropna()
            
            if len(returns) < 2:
                return {
                    'volatility': 0.0, 'downside_volatility': 0.0,
                    'max_drawdown': 0.0, 'max_drawdown_duration': 0,
                    'var_95': 0.0, 'cvar_95': 0.0
                }
            
            # Volatility (annualized)
            volatility = returns.std() * np.sqrt(252 * 24)  # Assuming hourly data
            
            # Downside volatility (semi-deviation)
            negative_returns = returns[returns < 0]
            if len(negative_returns) > 0:
                downside_volatility = negative_returns.std() * np.sqrt(252 * 24)
            else:
                downside_volatility = 0.0
            
            # Drawdown analysis
            drawdown_metrics = self._calculate_drawdown_metrics(equity_curve)
            
            # Value at Risk (95% confidence)
            var_95 = np.percentile(returns, 5)
            
            # Conditional Value at Risk (Expected Shortfall)
            cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else 0.0
            
            return {
                'volatility': volatility,
                'downside_volatility': downside_volatility,
                'max_drawdown': drawdown_metrics['max_drawdown'],
                'max_drawdown_duration': drawdown_metrics['max_drawdown_duration'],
                'var_95': var_95,
                'cvar_95': cvar_95
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating risk metrics: {e}")
            return {
                'volatility': 0.0, 'downside_volatility': 0.0,
                'max_drawdown': 0.0, 'max_drawdown_duration': 0,
                'var_95': 0.0, 'cvar_95': 0.0
            }
    
    def _calculate_drawdown_metrics(self, equity_curve: pd.DataFrame) -> Dict:
        """Calculate detailed drawdown metrics."""
        try:
            nav_series = equity_curve['nav']
            
            # Calculate running maximum (peak)
            peak = nav_series.expanding().max()
            
            # Calculate drawdown
            drawdown = (nav_series - peak) / peak
            
            # Maximum drawdown
            max_drawdown = drawdown.min()
            
            # Drawdown duration analysis
            in_drawdown = drawdown < 0
            drawdown_periods = []
            
            if in_drawdown.any():
                # Find drawdown periods
                drawdown_starts = in_drawdown & ~in_drawdown.shift(1, fill_value=False)
                drawdown_ends = ~in_drawdown & in_drawdown.shift(1, fill_value=False)
                
                start_indices = drawdown_starts[drawdown_starts].index
                end_indices = drawdown_ends[drawdown_ends].index
                
                # Handle case where drawdown continues to end
                if len(start_indices) > len(end_indices):
                    end_indices = end_indices.append(pd.Index([len(equity_curve) - 1]))
                
                for start_idx, end_idx in zip(start_indices, end_indices):
                    duration = end_idx - start_idx
                    drawdown_periods.append(duration)
            
            max_drawdown_duration = max(drawdown_periods) if drawdown_periods else 0
            
            return {
                'max_drawdown': abs(max_drawdown),
                'max_drawdown_duration': max_drawdown_duration,
                'drawdown_series': drawdown
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating drawdown metrics: {e}")
            return {'max_drawdown': 0.0, 'max_drawdown_duration': 0, 'drawdown_series': pd.Series()}
    
    def _calculate_risk_adjusted_metrics(self, equity_curve: pd.DataFrame,
                                       return_metrics: Dict, risk_metrics: Dict) -> Dict:
        """Calculate risk-adjusted performance metrics."""
        try:
            if 'returns' not in equity_curve.columns:
                equity_curve['returns'] = equity_curve['nav'].pct_change()
            
            returns = equity_curve['returns'].dropna()
            
            if len(returns) < 2 or risk_metrics['volatility'] == 0:
                return {
                    'sharpe_ratio': 0.0, 'sortino_ratio': 0.0,
                    'calmar_ratio': 0.0, 'omega_ratio': 0.0
                }
            
            # Sharpe Ratio
            excess_return_daily = (return_metrics['annualized_return'] - self.risk_free_rate) / (252 * 24)
            sharpe_ratio = excess_return_daily / (risk_metrics['volatility'] / np.sqrt(252 * 24))
            
            # Sortino Ratio
            if risk_metrics['downside_volatility'] > 0:
                sortino_ratio = excess_return_daily / (risk_metrics['downside_volatility'] / np.sqrt(252 * 24))
            else:
                sortino_ratio = float('inf') if excess_return_daily > 0 else 0.0
            
            # Calmar Ratio
            if risk_metrics['max_drawdown'] > 0:
                calmar_ratio = return_metrics['annualized_return'] / risk_metrics['max_drawdown']
            else:
                calmar_ratio = float('inf') if return_metrics['annualized_return'] > 0 else 0.0
            
            # Omega Ratio (ratio of gains to losses)
            gains = returns[returns > 0].sum()
            losses = abs(returns[returns < 0].sum())
            omega_ratio = gains / losses if losses > 0 else float('inf') if gains > 0 else 0.0
            
            return {
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,
                'calmar_ratio': calmar_ratio,
                'omega_ratio': omega_ratio
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating risk-adjusted metrics: {e}")
            return {
                'sharpe_ratio': 0.0, 'sortino_ratio': 0.0,
                'calmar_ratio': 0.0, 'omega_ratio': 0.0
            }
    
    def _calculate_trading_metrics(self, trades_df: pd.DataFrame, positions_df: pd.DataFrame) -> Dict:
        """Calculate trading-specific metrics."""
        try:
            if positions_df.empty:
                return {
                    'total_trades': 0, 'win_rate': 0.0, 'profit_factor': 0.0,
                    'avg_win': 0.0, 'avg_loss': 0.0, 'avg_trade_duration': 0.0
                }
            
            # Filter completed positions
            completed_positions = positions_df[positions_df['status'].isin(['closed', 'stopped'])]
            
            if completed_positions.empty:
                return {
                    'total_trades': 0, 'win_rate': 0.0, 'profit_factor': 0.0,
                    'avg_win': 0.0, 'avg_loss': 0.0, 'avg_trade_duration': 0.0
                }
            
            total_trades = len(completed_positions)
            
            # P&L analysis
            pnls = completed_positions['pnl']
            winning_trades = pnls[pnls > 0]
            losing_trades = pnls[pnls < 0]
            
            win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0.0
            
            avg_win = winning_trades.mean() if len(winning_trades) > 0 else 0.0
            avg_loss = losing_trades.mean() if len(losing_trades) > 0 else 0.0
            
            # Profit factor
            total_wins = winning_trades.sum() if len(winning_trades) > 0 else 0.0
            total_losses = abs(losing_trades.sum()) if len(losing_trades) > 0 else 0.0
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf') if total_wins > 0 else 0.0
            
            # Average trade duration
            if 'holding_period_hours' in completed_positions.columns:
                avg_trade_duration = completed_positions['holding_period_hours'].mean()
            else:
                # Calculate from entry/exit times
                completed_positions['entry_time'] = pd.to_datetime(completed_positions['entry_time'], format='mixed')
                completed_positions['exit_time'] = pd.to_datetime(completed_positions['exit_time'], format='mixed')
                durations = (completed_positions['exit_time'] - completed_positions['entry_time']).dt.total_seconds() / 3600
                avg_trade_duration = durations.mean()
            
            return {
                'total_trades': total_trades,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'avg_trade_duration': avg_trade_duration
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating trading metrics: {e}")
            return {
                'total_trades': 0, 'win_rate': 0.0, 'profit_factor': 0.0,
                'avg_win': 0.0, 'avg_loss': 0.0, 'avg_trade_duration': 0.0
            }
    
    def _calculate_consistency_metrics(self, equity_curve: pd.DataFrame) -> Dict:
        """Calculate consistency and stability metrics."""
        try:
            if len(equity_curve) < 30:  # Need at least 30 data points
                return {
                    'monthly_win_rate': 0.0, 'best_month': 0.0,
                    'worst_month': 0.0, 'consistency_score': 0.0
                }
            
            # Resample to monthly returns
            equity_curve['timestamp'] = pd.to_datetime(equity_curve['timestamp'], format='mixed')
            equity_curve.set_index('timestamp', inplace=True)
            
            monthly_nav = equity_curve['nav'].resample('M').last()
            monthly_returns = monthly_nav.pct_change().dropna()
            
            if len(monthly_returns) < 2:
                return {
                    'monthly_win_rate': 0.0, 'best_month': 0.0,
                    'worst_month': 0.0, 'consistency_score': 0.0
                }
            
            # Monthly win rate
            positive_months = (monthly_returns > 0).sum()
            monthly_win_rate = positive_months / len(monthly_returns)
            
            # Best and worst months
            best_month = monthly_returns.max()
            worst_month = monthly_returns.min()
            
            # Consistency score (negative of coefficient of variation)
            if monthly_returns.mean() != 0:
                consistency_score = 1 - abs(monthly_returns.std() / monthly_returns.mean())
            else:
                consistency_score = 0.0
            
            return {
                'monthly_win_rate': monthly_win_rate,
                'best_month': best_month,
                'worst_month': worst_month,
                'consistency_score': max(0.0, consistency_score)  # Ensure non-negative
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating consistency metrics: {e}")
            return {
                'monthly_win_rate': 0.0, 'best_month': 0.0,
                'worst_month': 0.0, 'consistency_score': 0.0
            }
    
    def _calculate_cost_metrics(self, results: BacktestResults) -> Dict:
        """Calculate cost-related metrics."""
        try:
            performance_metrics = results.performance_metrics
            
            total_fees = performance_metrics.get('total_fees_paid', 0.0)
            total_slippage = performance_metrics.get('total_slippage_cost', 0.0)
            total_funding = performance_metrics.get('net_funding', 0.0)
            
            # Calculate cost ratio (total costs / initial capital)
            initial_capital = performance_metrics.get('initial_capital', 100000.0)
            total_costs = total_fees + total_slippage + abs(total_funding)
            cost_ratio = total_costs / initial_capital if initial_capital > 0 else 0.0
            
            return {
                'total_fees': total_fees,
                'total_slippage': total_slippage,
                'total_funding': total_funding,
                'cost_ratio': cost_ratio
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating cost metrics: {e}")
            return {
                'total_fees': 0.0, 'total_slippage': 0.0,
                'total_funding': 0.0, 'cost_ratio': 0.0
            }
    
    def _get_zero_metrics(self) -> PerformanceMetrics:
        """Return zero metrics for error cases."""
        return PerformanceMetrics(
            total_return=0.0, annualized_return=0.0, excess_return=0.0,
            volatility=0.0, downside_volatility=0.0, max_drawdown=0.0,
            max_drawdown_duration=0, var_95=0.0, cvar_95=0.0,
            sharpe_ratio=0.0, sortino_ratio=0.0, calmar_ratio=0.0, omega_ratio=0.0,
            total_trades=0, win_rate=0.0, profit_factor=0.0,
            avg_win=0.0, avg_loss=0.0, avg_trade_duration=0.0,
            monthly_win_rate=0.0, best_month=0.0, worst_month=0.0, consistency_score=0.0,
            total_fees=0.0, total_slippage=0.0, total_funding=0.0, cost_ratio=0.0
        )
    
    def calculate_sharpe_ratio(self, returns: pd.Series) -> float:
        """
        Calculate Sharpe ratio for a returns series.
        
        Args:
            returns: Series of returns
            
        Returns:
            Sharpe ratio
        """
        if len(returns) < 2 or returns.std() == 0:
            return 0.0
        
        excess_returns = returns - (self.risk_free_rate / (252 * 24))  # Daily risk-free rate
        return excess_returns.mean() / returns.std() * np.sqrt(252 * 24)
    
    def calculate_max_drawdown(self, equity_curve: pd.Series) -> float:
        """
        Calculate maximum drawdown for an equity curve.
        
        Args:
            equity_curve: Series of portfolio values
            
        Returns:
            Maximum drawdown as positive percentage
        """
        if len(equity_curve) < 2:
            return 0.0
        
        peak = equity_curve.expanding().max()
        drawdown = (equity_curve - peak) / peak
        return abs(drawdown.min())
    
    def generate_performance_summary(self, metrics: PerformanceMetrics) -> str:
        """
        Generate human-readable performance summary.
        
        Args:
            metrics: PerformanceMetrics object
            
        Returns:
            Formatted performance summary string
        """
        try:
            summary_lines = []
            summary_lines.append("=" * 60)
            summary_lines.append("PERFORMANCE ANALYSIS SUMMARY")
            summary_lines.append("=" * 60)
            
            # Return metrics
            summary_lines.append("RETURN METRICS:")
            summary_lines.append(f"  Total Return: {metrics.total_return:.2%}")
            summary_lines.append(f"  Annualized Return: {metrics.annualized_return:.2%}")
            summary_lines.append(f"  Excess Return: {metrics.excess_return:.2%}")
            summary_lines.append("")
            
            # Risk metrics
            summary_lines.append("RISK METRICS:")
            summary_lines.append(f"  Volatility: {metrics.volatility:.2%}")
            summary_lines.append(f"  Max Drawdown: {metrics.max_drawdown:.2%}")
            summary_lines.append(f"  VaR (95%): {metrics.var_95:.2%}")
            summary_lines.append("")
            
            # Risk-adjusted metrics
            summary_lines.append("RISK-ADJUSTED METRICS:")
            summary_lines.append(f"  Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
            summary_lines.append(f"  Sortino Ratio: {metrics.sortino_ratio:.2f}")
            summary_lines.append(f"  Calmar Ratio: {metrics.calmar_ratio:.2f}")
            summary_lines.append("")
            
            # Trading metrics
            summary_lines.append("TRADING METRICS:")
            summary_lines.append(f"  Total Trades: {metrics.total_trades}")
            summary_lines.append(f"  Win Rate: {metrics.win_rate:.2%}")
            summary_lines.append(f"  Profit Factor: {metrics.profit_factor:.2f}")
            summary_lines.append(f"  Avg Trade Duration: {metrics.avg_trade_duration:.1f} hours")
            summary_lines.append("")
            
            # Cost metrics
            summary_lines.append("COST ANALYSIS:")
            summary_lines.append(f"  Total Fees: ${metrics.total_fees:.2f}")
            summary_lines.append(f"  Total Slippage: ${metrics.total_slippage:.2f}")
            summary_lines.append(f"  Net Funding: ${metrics.total_funding:.2f}")
            summary_lines.append(f"  Cost Ratio: {metrics.cost_ratio:.2%}")
            summary_lines.append("")
            
            summary_lines.append("=" * 60)
            
            return "\n".join(summary_lines)
            
        except Exception as e:
            return f"Error generating performance summary: {str(e)}"