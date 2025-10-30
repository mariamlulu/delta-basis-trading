"""
Visualization system for trading strategy analysis.

This module creates comprehensive charts and plots for strategy
performance analysis, including equity curves, drawdown analysis,
and trade distribution visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

from backtest.backtest_engine import BacktestResults
from reporting.performance_analyzer import PerformanceMetrics


class Visualizer:
    """
    Comprehensive visualization system for trading strategy analysis.
    
    This class creates various charts and plots to visualize strategy
    performance, risk metrics, and trading patterns.
    """
    
    def __init__(self, output_dir: str = "figs", style: str = "seaborn-v0_8"):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save figures
            style: Matplotlib style to use
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Set style
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
            self.logger.warning(f"Style '{style}' not available, using default")
        
        # Set default figure parameters
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
    
    def create_equity_curve(self, results: BacktestResults, 
                          save_path: Optional[str] = None) -> str:
        """
        Create equity curve visualization.
        
        Args:
            results: BacktestResults object
            save_path: Optional custom save path
            
        Returns:
            Path to saved figure
        """
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), 
                                         gridspec_kw={'height_ratios': [3, 1]})
            
            equity_curve = results.equity_curve
            
            if equity_curve.empty:
                self.logger.warning("Empty equity curve data")
                return ""
            
            # Prepare data
            equity_curve['timestamp'] = pd.to_datetime(equity_curve['timestamp'])
            equity_curve = equity_curve.sort_values('timestamp')
            
            # Calculate drawdown if not present
            if 'drawdown' not in equity_curve.columns:
                peak = equity_curve['nav'].expanding().max()
                equity_curve['drawdown'] = (equity_curve['nav'] - peak) / peak
            
            # Plot equity curve
            ax1.plot(equity_curve['timestamp'], equity_curve['nav'], 
                    linewidth=2, color='#2E86AB', label='Portfolio NAV')
            
            # Add benchmark line (initial capital)
            initial_nav = equity_curve['nav'].iloc[0]
            ax1.axhline(y=initial_nav, color='gray', linestyle='--', 
                       alpha=0.7, label='Initial Capital')
            
            # Highlight drawdown periods
            drawdown_mask = equity_curve['drawdown'] < -0.05  # 5% drawdown threshold
            if drawdown_mask.any():
                for i, (idx, row) in enumerate(equity_curve[drawdown_mask].iterrows()):
                    if i == 0 or not drawdown_mask.iloc[idx-1]:  # Start of drawdown period
                        ax1.axvspan(row['timestamp'], 
                                  equity_curve['timestamp'].iloc[-1], 
                                  alpha=0.1, color='red')
            
            ax1.set_title('Portfolio Equity Curve', fontsize=16, fontweight='bold')
            ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Format x-axis
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            
            # Plot drawdown
            ax2.fill_between(equity_curve['timestamp'], 
                           equity_curve['drawdown'] * 100, 0,
                           color='red', alpha=0.3, label='Drawdown')
            ax2.plot(equity_curve['timestamp'], 
                    equity_curve['drawdown'] * 100,
                    color='red', linewidth=1)
            
            ax2.set_title('Drawdown Analysis', fontsize=14)
            ax2.set_xlabel('Date', fontsize=12)
            ax2.set_ylabel('Drawdown (%)', fontsize=12)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Format x-axis
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            
            plt.tight_layout()
            
            # Save figure
            if save_path is None:
                save_path = self.output_dir / "equity_curve.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Equity curve saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error creating equity curve: {e}")
            plt.close()
            return ""
    
    def create_drawdown_analysis(self, results: BacktestResults,
                               save_path: Optional[str] = None) -> str:
        """
        Create detailed drawdown analysis visualization.
        
        Args:
            results: BacktestResults object
            save_path: Optional custom save path
            
        Returns:
            Path to saved figure
        """
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            
            equity_curve = results.equity_curve
            
            if equity_curve.empty:
                return ""
            
            # Prepare data
            equity_curve['timestamp'] = pd.to_datetime(equity_curve['timestamp'])
            equity_curve = equity_curve.sort_values('timestamp')
            
            # Calculate drawdown metrics
            peak = equity_curve['nav'].expanding().max()
            drawdown = (equity_curve['nav'] - peak) / peak
            equity_curve['drawdown'] = drawdown
            
            # 1. Drawdown over time
            ax1.fill_between(equity_curve['timestamp'], drawdown * 100, 0,
                           color='red', alpha=0.3)
            ax1.plot(equity_curve['timestamp'], drawdown * 100, 
                    color='red', linewidth=1)
            ax1.set_title('Drawdown Over Time', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Drawdown (%)')
            ax1.grid(True, alpha=0.3)
            
            # 2. Drawdown distribution
            drawdown_pct = drawdown * 100
            ax2.hist(drawdown_pct[drawdown_pct < 0], bins=30, 
                    color='red', alpha=0.7, edgecolor='black')
            ax2.set_title('Drawdown Distribution', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Drawdown (%)')
            ax2.set_ylabel('Frequency')
            ax2.grid(True, alpha=0.3)
            
            # 3. Underwater curve (time in drawdown)
            underwater = (drawdown < -0.01).astype(int)  # 1% threshold
            ax3.fill_between(equity_curve['timestamp'], underwater, 0,
                           color='blue', alpha=0.3, label='Underwater Periods')
            ax3.set_title('Underwater Periods (>1% Drawdown)', fontsize=14, fontweight='bold')
            ax3.set_ylabel('In Drawdown')
            ax3.set_ylim(-0.1, 1.1)
            ax3.grid(True, alpha=0.3)
            
            # 4. Recovery analysis
            if len(equity_curve) > 100:  # Need sufficient data
                # Calculate time to recovery for each drawdown
                recovery_times = []
                in_drawdown = False
                drawdown_start = None
                
                for i, dd in enumerate(drawdown):
                    if dd < -0.01 and not in_drawdown:  # Start of drawdown
                        in_drawdown = True
                        drawdown_start = i
                    elif dd >= -0.001 and in_drawdown:  # Recovery (within 0.1%)
                        in_drawdown = False
                        if drawdown_start is not None:
                            recovery_time = i - drawdown_start
                            recovery_times.append(recovery_time)
                
                if recovery_times:
                    ax4.hist(recovery_times, bins=min(20, len(recovery_times)), 
                            color='green', alpha=0.7, edgecolor='black')
                    ax4.set_title('Recovery Time Distribution', fontsize=14, fontweight='bold')
                    ax4.set_xlabel('Recovery Time (periods)')
                    ax4.set_ylabel('Frequency')
                    ax4.grid(True, alpha=0.3)
                else:
                    ax4.text(0.5, 0.5, 'No Recovery Data Available', 
                            ha='center', va='center', transform=ax4.transAxes)
                    ax4.set_title('Recovery Time Distribution', fontsize=14, fontweight='bold')
            else:
                ax4.text(0.5, 0.5, 'Insufficient Data', 
                        ha='center', va='center', transform=ax4.transAxes)
                ax4.set_title('Recovery Time Distribution', fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            # Save figure
            if save_path is None:
                save_path = self.output_dir / "drawdown_analysis.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Drawdown analysis saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error creating drawdown analysis: {e}")
            plt.close()
            return ""
    
    def create_basis_evolution(self, processed_data: Dict[str, pd.DataFrame],
                             save_path: Optional[str] = None) -> str:
        """
        Create basis spread evolution visualization.
        
        Args:
            processed_data: Dictionary with asset -> processed DataFrame
            save_path: Optional custom save path
            
        Returns:
            Path to saved figure
        """
        try:
            n_assets = len(processed_data)
            if n_assets == 0:
                return ""
            
            fig, axes = plt.subplots(n_assets, 1, figsize=(14, 4 * n_assets))
            if n_assets == 1:
                axes = [axes]
            
            for i, (asset, data) in enumerate(processed_data.items()):
                if data.empty:
                    continue
                
                ax = axes[i]
                
                # Prepare data
                data['datetime'] = pd.to_datetime(data['datetime'])
                data = data.sort_values('datetime')
                
                # Plot basis spread
                if 'basis_spread' in data.columns:
                    ax.plot(data['datetime'], data['basis_spread'], 
                           linewidth=1, color='blue', alpha=0.7, label='Basis Spread')
                
                # Plot z-score (secondary axis)
                if 'z_score' in data.columns:
                    ax2 = ax.twinx()
                    ax2.plot(data['datetime'], data['z_score'], 
                            linewidth=1, color='red', alpha=0.7, label='Z-Score')
                    
                    # Add threshold lines
                    ax2.axhline(y=2.0, color='red', linestyle='--', alpha=0.5, label='Entry Threshold')
                    ax2.axhline(y=-2.0, color='red', linestyle='--', alpha=0.5)
                    ax2.axhline(y=0.5, color='green', linestyle='--', alpha=0.5, label='Exit Threshold')
                    ax2.axhline(y=-0.5, color='green', linestyle='--', alpha=0.5)
                    ax2.axhline(y=4.0, color='orange', linestyle='--', alpha=0.5, label='Stop Threshold')
                    ax2.axhline(y=-4.0, color='orange', linestyle='--', alpha=0.5)
                    
                    ax2.set_ylabel('Z-Score', color='red')
                    ax2.tick_params(axis='y', labelcolor='red')
                    ax2.legend(loc='upper right')
                
                ax.set_title(f'{asset} Basis Spread Evolution', fontsize=14, fontweight='bold')
                ax.set_ylabel('Basis Spread', color='blue')
                ax.tick_params(axis='y', labelcolor='blue')
                ax.grid(True, alpha=0.3)
                ax.legend(loc='upper left')
                
                # Format x-axis
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            
            plt.tight_layout()
            
            # Save figure
            if save_path is None:
                save_path = self.output_dir / "basis_evolution.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Basis evolution saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error creating basis evolution: {e}")
            plt.close()
            return ""
    
    def create_trade_distribution(self, results: BacktestResults,
                                save_path: Optional[str] = None) -> str:
        """
        Create trade distribution and statistics visualization.
        
        Args:
            results: BacktestResults object
            save_path: Optional custom save path
            
        Returns:
            Path to saved figure
        """
        try:
            positions_df = results.positions
            
            if positions_df.empty:
                self.logger.warning("No position data available")
                return ""
            
            # Filter completed positions
            completed = positions_df[positions_df['status'].isin(['closed', 'stopped'])]
            
            if completed.empty:
                return ""
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. P&L Distribution
            pnls = completed['pnl']
            ax1.hist(pnls, bins=30, color='skyblue', alpha=0.7, edgecolor='black')
            ax1.axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Break-even')
            ax1.axvline(x=pnls.mean(), color='green', linestyle='-', 
                       alpha=0.7, label=f'Mean: ${pnls.mean():.2f}')
            ax1.set_title('Trade P&L Distribution', fontsize=14, fontweight='bold')
            ax1.set_xlabel('P&L ($)')
            ax1.set_ylabel('Frequency')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Holding Period Distribution
            if 'holding_period_hours' in completed.columns:
                holding_periods = completed['holding_period_hours']
            else:
                completed['entry_time'] = pd.to_datetime(completed['entry_time'])
                completed['exit_time'] = pd.to_datetime(completed['exit_time'])
                holding_periods = (completed['exit_time'] - completed['entry_time']).dt.total_seconds() / 3600
            
            ax2.hist(holding_periods, bins=30, color='lightcoral', alpha=0.7, edgecolor='black')
            ax2.axvline(x=holding_periods.mean(), color='blue', linestyle='-', 
                       alpha=0.7, label=f'Mean: {holding_periods.mean():.1f}h')
            ax2.set_title('Holding Period Distribution', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Holding Period (hours)')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. Win/Loss by Asset
            if 'asset' in completed.columns:
                asset_stats = []
                for asset in completed['asset'].unique():
                    asset_trades = completed[completed['asset'] == asset]
                    wins = (asset_trades['pnl'] > 0).sum()
                    losses = (asset_trades['pnl'] <= 0).sum()
                    win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0
                    
                    asset_stats.append({
                        'asset': asset,
                        'wins': wins,
                        'losses': losses,
                        'win_rate': win_rate
                    })
                
                if asset_stats:
                    asset_df = pd.DataFrame(asset_stats)
                    x_pos = np.arange(len(asset_df))
                    
                    ax3.bar(x_pos - 0.2, asset_df['wins'], 0.4, 
                           label='Wins', color='green', alpha=0.7)
                    ax3.bar(x_pos + 0.2, asset_df['losses'], 0.4, 
                           label='Losses', color='red', alpha=0.7)
                    
                    ax3.set_title('Win/Loss by Asset', fontsize=14, fontweight='bold')
                    ax3.set_xlabel('Asset')
                    ax3.set_ylabel('Number of Trades')
                    ax3.set_xticks(x_pos)
                    ax3.set_xticklabels(asset_df['asset'])
                    ax3.legend()
                    ax3.grid(True, alpha=0.3)
                else:
                    ax3.text(0.5, 0.5, 'No Asset Data', ha='center', va='center', 
                            transform=ax3.transAxes)
            else:
                ax3.text(0.5, 0.5, 'No Asset Data', ha='center', va='center', 
                        transform=ax3.transAxes)
            
            # 4. Cumulative P&L
            completed_sorted = completed.sort_values('entry_time')
            cumulative_pnl = completed_sorted['pnl'].cumsum()
            
            ax4.plot(range(len(cumulative_pnl)), cumulative_pnl, 
                    linewidth=2, color='purple')
            ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.7)
            ax4.set_title('Cumulative P&L by Trade', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Trade Number')
            ax4.set_ylabel('Cumulative P&L ($)')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save figure
            if save_path is None:
                save_path = self.output_dir / "trade_distribution.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Trade distribution saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error creating trade distribution: {e}")
            plt.close()
            return ""
    
    def create_performance_dashboard(self, results: BacktestResults, 
                                   metrics: PerformanceMetrics,
                                   save_path: Optional[str] = None) -> str:
        """
        Create comprehensive performance dashboard.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            save_path: Optional custom save path
            
        Returns:
            Path to saved figure
        """
        try:
            fig = plt.figure(figsize=(20, 16))
            
            # Create grid layout
            gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
            
            # 1. Equity curve (top row, spans 2 columns)
            ax1 = fig.add_subplot(gs[0, :2])
            equity_curve = results.equity_curve
            if not equity_curve.empty:
                equity_curve['timestamp'] = pd.to_datetime(equity_curve['timestamp'])
                ax1.plot(equity_curve['timestamp'], equity_curve['nav'], 
                        linewidth=2, color='#2E86AB')
                ax1.set_title('Portfolio Equity Curve', fontsize=14, fontweight='bold')
                ax1.set_ylabel('NAV ($)')
                ax1.grid(True, alpha=0.3)
            
            # 2. Drawdown (top row, spans 2 columns)
            ax2 = fig.add_subplot(gs[0, 2:])
            if not equity_curve.empty and 'drawdown' in equity_curve.columns:
                ax2.fill_between(equity_curve['timestamp'], 
                               equity_curve['drawdown'] * 100, 0,
                               color='red', alpha=0.3)
                ax2.set_title('Drawdown', fontsize=14, fontweight='bold')
                ax2.set_ylabel('Drawdown (%)')
                ax2.grid(True, alpha=0.3)
            
            # 3. Key metrics table (second row, left)
            ax3 = fig.add_subplot(gs[1, :2])
            ax3.axis('off')
            
            metrics_text = f"""
            KEY PERFORMANCE METRICS
            
            Total Return: {metrics.total_return:.2%}
            Annualized Return: {metrics.annualized_return:.2%}
            Volatility: {metrics.volatility:.2%}
            Sharpe Ratio: {metrics.sharpe_ratio:.2f}
            Max Drawdown: {metrics.max_drawdown:.2%}
            
            Total Trades: {metrics.total_trades}
            Win Rate: {metrics.win_rate:.2%}
            Profit Factor: {metrics.profit_factor:.2f}
            """
            
            ax3.text(0.1, 0.9, metrics_text, transform=ax3.transAxes, 
                    fontsize=12, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
            
            # 4. Monthly returns heatmap (second row, right)
            ax4 = fig.add_subplot(gs[1, 2:])
            if not equity_curve.empty and len(equity_curve) > 30:
                try:
                    # Calculate monthly returns
                    equity_curve.set_index('timestamp', inplace=True)
                    monthly_nav = equity_curve['nav'].resample('M').last()
                    monthly_returns = monthly_nav.pct_change().dropna()
                    
                    if len(monthly_returns) > 1:
                        # Create heatmap data
                        monthly_returns.index = pd.to_datetime(monthly_returns.index)
                        monthly_returns_df = monthly_returns.to_frame('returns')
                        monthly_returns_df['year'] = monthly_returns_df.index.year
                        monthly_returns_df['month'] = monthly_returns_df.index.month
                        
                        pivot_table = monthly_returns_df.pivot_table(
                            values='returns', index='year', columns='month', fill_value=0
                        )
                        
                        sns.heatmap(pivot_table * 100, annot=True, fmt='.1f', 
                                  cmap='RdYlGn', center=0, ax=ax4, cbar_kws={'label': 'Return (%)'})
                        ax4.set_title('Monthly Returns Heatmap', fontsize=14, fontweight='bold')
                    else:
                        ax4.text(0.5, 0.5, 'Insufficient Data for Heatmap', 
                                ha='center', va='center', transform=ax4.transAxes)
                except:
                    ax4.text(0.5, 0.5, 'Error Creating Heatmap', 
                            ha='center', va='center', transform=ax4.transAxes)
            else:
                ax4.text(0.5, 0.5, 'Insufficient Data', 
                        ha='center', va='center', transform=ax4.transAxes)
            
            # 5. Trade P&L distribution (third row, left)
            ax5 = fig.add_subplot(gs[2, :2])
            positions_df = results.positions
            if not positions_df.empty:
                completed = positions_df[positions_df['status'].isin(['closed', 'stopped'])]
                if not completed.empty:
                    pnls = completed['pnl']
                    ax5.hist(pnls, bins=20, color='skyblue', alpha=0.7, edgecolor='black')
                    ax5.axvline(x=0, color='red', linestyle='--', alpha=0.7)
                    ax5.set_title('Trade P&L Distribution', fontsize=14, fontweight='bold')
                    ax5.set_xlabel('P&L ($)')
                    ax5.set_ylabel('Frequency')
                    ax5.grid(True, alpha=0.3)
            
            # 6. Rolling Sharpe ratio (third row, right)
            ax6 = fig.add_subplot(gs[2, 2:])
            if not equity_curve.empty and 'returns' in equity_curve.columns:
                returns = equity_curve['returns'].dropna()
                if len(returns) > 50:  # Need sufficient data
                    rolling_sharpe = returns.rolling(window=30).apply(
                        lambda x: (x.mean() / x.std()) * np.sqrt(252 * 24) if x.std() > 0 else 0
                    )
                    ax6.plot(equity_curve.index[-len(rolling_sharpe):], rolling_sharpe, 
                            linewidth=1, color='green')
                    ax6.axhline(y=0, color='gray', linestyle='--', alpha=0.7)
                    ax6.set_title('Rolling Sharpe Ratio (30-period)', fontsize=14, fontweight='bold')
                    ax6.set_ylabel('Sharpe Ratio')
                    ax6.grid(True, alpha=0.3)
            
            # 7. Cost breakdown (bottom row, left)
            ax7 = fig.add_subplot(gs[3, :2])
            costs = [metrics.total_fees, metrics.total_slippage, abs(metrics.total_funding)]
            cost_labels = ['Fees', 'Slippage', 'Funding']
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
            
            if sum(costs) > 0:
                ax7.pie(costs, labels=cost_labels, colors=colors, autopct='%1.1f%%', startangle=90)
                ax7.set_title('Cost Breakdown', fontsize=14, fontweight='bold')
            else:
                ax7.text(0.5, 0.5, 'No Cost Data', ha='center', va='center', transform=ax7.transAxes)
            
            # 8. Risk metrics radar chart (bottom row, right)
            ax8 = fig.add_subplot(gs[3, 2:], projection='polar')
            
            # Normalize metrics for radar chart
            risk_metrics = [
                min(metrics.sharpe_ratio / 2, 1),  # Normalize Sharpe
                min(metrics.win_rate, 1),
                1 - min(metrics.max_drawdown, 1),  # Invert drawdown
                min(metrics.profit_factor / 3, 1),  # Normalize profit factor
                min(metrics.consistency_score, 1)
            ]
            
            risk_labels = ['Sharpe', 'Win Rate', 'Drawdown\n(inverted)', 'Profit Factor', 'Consistency']
            
            angles = np.linspace(0, 2 * np.pi, len(risk_metrics), endpoint=False)
            risk_metrics += risk_metrics[:1]  # Complete the circle
            angles = np.concatenate((angles, [angles[0]]))
            
            ax8.plot(angles, risk_metrics, 'o-', linewidth=2, color='blue')
            ax8.fill(angles, risk_metrics, alpha=0.25, color='blue')
            ax8.set_xticks(angles[:-1])
            ax8.set_xticklabels(risk_labels)
            ax8.set_ylim(0, 1)
            ax8.set_title('Risk Metrics Radar', fontsize=14, fontweight='bold', pad=20)
            
            plt.suptitle('Trading Strategy Performance Dashboard', 
                        fontsize=20, fontweight='bold', y=0.98)
            
            # Save figure
            if save_path is None:
                save_path = self.output_dir / "performance_dashboard.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Performance dashboard saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error creating performance dashboard: {e}")
            plt.close()
            return ""
    
    def create_all_visualizations(self, results: BacktestResults, 
                                metrics: PerformanceMetrics,
                                processed_data: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, str]:
        """
        Create all standard visualizations.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            processed_data: Optional processed data for basis evolution
            
        Returns:
            Dictionary with visualization names and file paths
        """
        visualizations = {}
        
        try:
            # Create equity curve
            equity_path = self.create_equity_curve(results)
            if equity_path:
                visualizations['equity_curve'] = equity_path
            
            # Create drawdown analysis
            drawdown_path = self.create_drawdown_analysis(results)
            if drawdown_path:
                visualizations['drawdown_analysis'] = drawdown_path
            
            # Create trade distribution
            trade_path = self.create_trade_distribution(results)
            if trade_path:
                visualizations['trade_distribution'] = trade_path
            
            # Create performance dashboard
            dashboard_path = self.create_performance_dashboard(results, metrics)
            if dashboard_path:
                visualizations['performance_dashboard'] = dashboard_path
            
            # Create basis evolution if data available
            if processed_data:
                basis_path = self.create_basis_evolution(processed_data)
                if basis_path:
                    visualizations['basis_evolution'] = basis_path
            
            self.logger.info(f"Created {len(visualizations)} visualizations")
            return visualizations
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations: {e}")
            return visualizations