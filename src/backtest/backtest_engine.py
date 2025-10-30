"""
Main backtesting engine orchestrator.

This module coordinates the complete backtesting process including
signal processing, trade execution, portfolio management, and
performance analysis.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from tqdm import tqdm
import json
from dataclasses import dataclass

from backtest.portfolio import Portfolio, Trade, PortfolioSnapshot
from backtest.execution_simulator import ExecutionSimulator, OrderType
from backtest.funding_calculator import FundingCalculator
from signals.signal_generator import SignalGenerator, Signal, SignalType
from signals.position_manager import Position, PositionDirection, PositionStatus
from config import Config


@dataclass
class BacktestResults:
    """Comprehensive backtesting results."""
    
    # Performance metrics
    performance_metrics: Dict
    
    # Portfolio data
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame
    funding_payments: pd.DataFrame
    
    # Signal data
    signals: pd.DataFrame
    
    # Configuration
    config_params: Dict
    backtest_metadata: Dict
    
    def to_dict(self) -> Dict:
        """Convert results to dictionary for serialization."""
        return {
            'performance_metrics': self.performance_metrics,
            'config_params': self.config_params,
            'backtest_metadata': self.backtest_metadata,
            'data_shapes': {
                'equity_curve': self.equity_curve.shape if not self.equity_curve.empty else (0, 0),
                'trades': self.trades.shape if not self.trades.empty else (0, 0),
                'positions': self.positions.shape if not self.positions.empty else (0, 0),
                'funding_payments': self.funding_payments.shape if not self.funding_payments.empty else (0, 0),
                'signals': self.signals.shape if not self.signals.empty else (0, 0)
            }
        }


class BacktestEngine:
    """
    Main backtesting engine orchestrator.
    
    This class coordinates the complete backtesting process from signal generation
    through trade execution to performance analysis.
    """
    
    def __init__(self, config: Config, data_dir: str = "data"):
        """
        Initialize backtesting engine.
        
        Args:
            config: Configuration object
            data_dir: Base directory for data storage
        """
        self.config = config
        self.data_dir = Path(data_dir)
        self.results_dir = self.data_dir / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.portfolio = Portfolio(
            initial_capital=config.backtest.initial_capital,
            notional_fraction=config.strategy.notional_fraction
        )
        
        self.execution_simulator = ExecutionSimulator(
            maker_fee=config.fees.maker,
            taker_fee=config.fees.taker,
            slippage_pct=config.fees.slippage_pct,
            leverage=config.strategy.perp_leverage
        )
        
        self.funding_calculator = FundingCalculator(
            funding_interval_hours=config.backtest.funding_interval_hours
        )
        
        self.signal_generator = SignalGenerator(config, str(self.data_dir))
        
        # Results storage
        self.backtest_results: Optional[BacktestResults] = None
    
    def run_backtest(self, processed_data: Dict[str, pd.DataFrame],
                    funding_data: Dict[str, pd.DataFrame] = None) -> BacktestResults:
        """
        Run complete backtesting simulation.
        
        Args:
            processed_data: Dictionary with asset -> processed DataFrame
            funding_data: Dictionary with asset -> funding rate DataFrame
            
        Returns:
            BacktestResults object with comprehensive results
        """
        self.logger.info("Starting backtesting simulation")
        
        try:
            # Reset components
            self.portfolio.reset()
            self.execution_simulator.reset_statistics()
            self.funding_calculator.reset()
            
            # Step 1: Generate signals
            self.logger.info("Generating trading signals")
            signals = self.signal_generator.generate_signals(processed_data)
            
            # Step 2: Create combined timeline
            self.logger.info("Creating combined market timeline")
            market_timeline = self._create_market_timeline(processed_data)
            
            # Step 3: Execute backtest
            self.logger.info("Executing backtest simulation")
            self._execute_backtest_simulation(signals, market_timeline, funding_data or {})
            
            # Step 4: Generate results
            self.logger.info("Generating backtest results")
            results = self._generate_backtest_results(signals, processed_data)
            
            # Step 5: Save results
            self.logger.info("Saving backtest results")
            self._save_backtest_results(results)
            
            self.backtest_results = results
            
            self.logger.info("Backtesting simulation completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"Error in backtesting simulation: {e}")
            raise
    
    def _create_market_timeline(self, processed_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Create unified market timeline with all asset data.
        
        Args:
            processed_data: Dictionary with asset -> processed DataFrame
            
        Returns:
            Combined DataFrame with market data for all assets
        """
        try:
            all_data = []
            
            for asset, data in processed_data.items():
                if data.empty:
                    continue
                
                # Select essential columns
                essential_cols = [
                    'datetime', 'spot_price', 'perp_price', 'basis_spread', 'z_score',
                    'open', 'high', 'low', 'close', 'volume'
                ]
                
                available_cols = [col for col in essential_cols if col in data.columns]
                asset_data = data[available_cols].copy()
                asset_data['asset'] = asset
                
                all_data.append(asset_data)
            
            if not all_data:
                raise ValueError("No valid market data available")
            
            # Combine all asset data
            combined_data = pd.concat(all_data, ignore_index=True)
            combined_data['datetime'] = pd.to_datetime(combined_data['datetime'])
            combined_data = combined_data.sort_values(['datetime', 'asset']).reset_index(drop=True)
            
            self.logger.info(f"Created market timeline with {len(combined_data)} data points "
                           f"across {len(processed_data)} assets")
            
            return combined_data
            
        except Exception as e:
            self.logger.error(f"Error creating market timeline: {e}")
            raise
    
    def _execute_backtest_simulation(self, signals: Dict[str, List[Signal]],
                                   market_timeline: pd.DataFrame,
                                   funding_data: Dict[str, pd.DataFrame]) -> None:
        """
        Execute the main backtesting simulation loop.
        
        Args:
            signals: Dictionary with asset -> list of signals
            market_timeline: Combined market data timeline
            funding_data: Funding rate data by asset
        """
        try:
            # Flatten signals into chronological order
            all_signals = []
            for asset, asset_signals in signals.items():
                all_signals.extend(asset_signals)
            
            # Sort signals by timestamp
            all_signals.sort(key=lambda s: s.timestamp)
            
            # Track current positions
            current_positions: Dict[str, Position] = {}
            
            # Process each signal
            signal_idx = 0
            last_nav_update = None
            
            for idx, market_row in tqdm(market_timeline.iterrows(), 
                                      total=len(market_timeline), 
                                      desc="Backtesting"):
                
                current_time = market_row['datetime']
                current_asset = market_row['asset']
                
                # Process any signals at this timestamp
                while (signal_idx < len(all_signals) and 
                       all_signals[signal_idx].timestamp <= current_time and
                       all_signals[signal_idx].asset == current_asset):
                    
                    signal = all_signals[signal_idx]
                    
                    try:
                        self._process_signal(signal, market_row, current_positions)
                    except Exception as e:
                        self.logger.error(f"Error processing signal {signal_idx}: {e}")
                    
                    signal_idx += 1
                
                # Calculate funding payments (every 8 hours)
                if (last_nav_update is None or 
                    (current_time - last_nav_update).total_seconds() >= 3600):  # Every hour
                    
                    # Update NAV
                    current_prices = self._get_current_prices(market_timeline, current_time)
                    self.portfolio.update_nav(current_prices, current_time)
                    
                    # Calculate funding payments if it's a funding time
                    if self._is_funding_time(current_time):
                        self._process_funding_payments(current_time, funding_data)
                    
                    last_nav_update = current_time
            
            # Close any remaining open positions
            self._close_remaining_positions(market_timeline)
            
            self.logger.info(f"Processed {len(all_signals)} signals and "
                           f"{len(self.portfolio.trades)} trades")
            
        except Exception as e:
            self.logger.error(f"Error in backtest simulation: {e}")
            raise
    
    def _process_signal(self, signal: Signal, market_row: pd.Series,
                       current_positions: Dict[str, Position]) -> None:
        """
        Process a single trading signal.
        
        Args:
            signal: Signal to process
            market_row: Current market data row
            current_positions: Dictionary of current positions by asset
        """
        try:
            asset = signal.asset
            
            if signal.signal_type in [SignalType.ENTRY_LONG, SignalType.ENTRY_SHORT]:
                # Entry signal
                if asset not in current_positions:
                    position = self._open_position(signal, market_row)
                    if position:
                        current_positions[asset] = position
                else:
                    self.logger.debug(f"Skipping entry signal for {asset}: position already open")
            
            elif signal.signal_type in [SignalType.EXIT, SignalType.STOP_LOSS, SignalType.TIME_EXIT]:
                # Exit signal
                if asset in current_positions:
                    self._close_position(current_positions[asset], signal, market_row)
                    del current_positions[asset]
                else:
                    self.logger.debug(f"Skipping exit signal for {asset}: no open position")
            
        except Exception as e:
            self.logger.error(f"Error processing signal for {signal.asset}: {e}")
    
    def _open_position(self, signal: Signal, market_row: pd.Series) -> Optional[Position]:
        """
        Open a new position based on signal.
        
        Args:
            signal: Entry signal
            market_row: Current market data
            
        Returns:
            Position object or None if failed
        """
        try:
            # Determine position direction
            if signal.signal_type == SignalType.ENTRY_LONG:
                direction = PositionDirection.LONG_BASIS
            else:  # ENTRY_SHORT
                direction = PositionDirection.SHORT_BASIS
            
            # Get current prices
            spot_price = market_row.get('spot_price', market_row.get('close', 0))
            perp_price = market_row.get('perp_price', market_row.get('close', 0))
            
            if spot_price <= 0 or perp_price <= 0:
                self.logger.warning(f"Invalid prices for {signal.asset}: "
                                  f"spot={spot_price}, perp={perp_price}")
                return None
            
            # Create position
            position = Position(
                asset=signal.asset,
                direction=direction,
                entry_time=signal.timestamp,
                entry_z_score=signal.z_score,
                entry_basis_spread=signal.basis_spread,
                entry_spot_price=spot_price,
                entry_perp_price=perp_price,
                position_size=self.portfolio.calculate_position_size(spot_price),
                max_hold_hours=self.config.strategy.max_hold_hours
            )
            
            # Execute trades
            spot_trade, perp_trade = self.portfolio.open_delta_neutral_position(
                position, spot_price, perp_price, self.config.strategy.perp_leverage
            )
            
            # Simulate execution
            self.execution_simulator.execute_trade(spot_trade, market_row)
            self.execution_simulator.execute_trade(perp_trade, market_row)
            
            # Add trades to portfolio
            self.portfolio.add_trade(spot_trade)
            self.portfolio.add_trade(perp_trade)
            
            self.logger.debug(f"Opened {direction.value} position for {signal.asset}")
            
            return position
            
        except Exception as e:
            self.logger.error(f"Error opening position for {signal.asset}: {e}")
            return None
    
    def _close_position(self, position: Position, signal: Signal, market_row: pd.Series) -> None:
        """
        Close an existing position.
        
        Args:
            position: Position to close
            signal: Exit signal
            market_row: Current market data
        """
        try:
            # Update position exit details
            position.exit_time = signal.timestamp
            position.exit_z_score = signal.z_score
            position.exit_basis_spread = signal.basis_spread
            
            # Get current prices
            spot_price = market_row.get('spot_price', market_row.get('close', 0))
            perp_price = market_row.get('perp_price', market_row.get('close', 0))
            
            position.exit_spot_price = spot_price
            position.exit_perp_price = perp_price
            
            # Set exit reason
            exit_reason_map = {
                SignalType.EXIT: "signal",
                SignalType.STOP_LOSS: "stop_loss",
                SignalType.TIME_EXIT: "time_exit"
            }
            position.exit_reason = exit_reason_map.get(signal.signal_type, "unknown")
            
            # Execute closing trades
            spot_trade, perp_trade = self.portfolio.close_delta_neutral_position(
                position, spot_price, perp_price
            )
            
            # Simulate execution
            self.execution_simulator.execute_trade(spot_trade, market_row)
            self.execution_simulator.execute_trade(perp_trade, market_row)
            
            # Add trades to portfolio
            self.portfolio.add_trade(spot_trade)
            self.portfolio.add_trade(perp_trade)
            
            self.logger.debug(f"Closed position for {position.asset}, "
                            f"P&L: {position.pnl:.2f}")
            
        except Exception as e:
            self.logger.error(f"Error closing position for {position.asset}: {e}")
    
    def _get_current_prices(self, market_timeline: pd.DataFrame, 
                          current_time: datetime) -> Dict[str, Dict[str, float]]:
        """
        Get current prices for all assets at a given time.
        
        Args:
            market_timeline: Market data timeline
            current_time: Current timestamp
            
        Returns:
            Dictionary with asset -> {'spot': price, 'perp': price}
        """
        current_prices = {}
        
        # Get latest prices for each asset up to current_time
        for asset in market_timeline['asset'].unique():
            asset_data = market_timeline[
                (market_timeline['asset'] == asset) & 
                (market_timeline['datetime'] <= current_time)
            ]
            
            if not asset_data.empty:
                latest_row = asset_data.iloc[-1]
                current_prices[asset] = {
                    'spot': latest_row.get('spot_price', latest_row.get('close', 0)),
                    'perp': latest_row.get('perp_price', latest_row.get('close', 0))
                }
        
        return current_prices
    
    def _is_funding_time(self, timestamp: datetime) -> bool:
        """Check if timestamp is a funding payment time."""
        return timestamp.hour % self.config.backtest.funding_interval_hours == 0
    
    def _process_funding_payments(self, current_time: datetime,
                                funding_data: Dict[str, pd.DataFrame]) -> None:
        """Process funding payments for current time."""
        try:
            if not funding_data:
                return
            
            # Calculate funding for the previous interval
            start_time = current_time - timedelta(hours=self.config.backtest.funding_interval_hours)
            end_time = current_time
            
            payments = self.funding_calculator.calculate_funding_payments(
                self.portfolio, funding_data, start_time, end_time
            )
            
            if payments:
                total_funding = sum(p.payment_amount for p in payments)
                self.logger.debug(f"Processed {len(payments)} funding payments, "
                                f"total: {total_funding:.4f}")
            
        except Exception as e:
            self.logger.error(f"Error processing funding payments: {e}")
    
    def _close_remaining_positions(self, market_timeline: pd.DataFrame) -> None:
        """Close any remaining open positions at the end of backtest."""
        if not self.portfolio.open_positions:
            return
        
        # Get final market data
        final_time = market_timeline['datetime'].max()
        final_prices = self._get_current_prices(market_timeline, final_time)
        
        for position_id, position in list(self.portfolio.open_positions.items()):
            try:
                asset = position.asset
                if asset in final_prices:
                    spot_price = final_prices[asset]['spot']
                    perp_price = final_prices[asset]['perp']
                    
                    # Update position
                    position.exit_time = final_time
                    position.exit_spot_price = spot_price
                    position.exit_perp_price = perp_price
                    position.exit_reason = "end_of_backtest"
                    
                    # Close position
                    self.portfolio.close_delta_neutral_position(position, spot_price, perp_price)
                    
                    self.logger.info(f"Closed remaining position for {asset} at backtest end")
                
            except Exception as e:
                self.logger.error(f"Error closing remaining position {position_id}: {e}")
    
    def _generate_backtest_results(self, signals: Dict[str, List[Signal]],
                                 processed_data: Dict[str, pd.DataFrame]) -> BacktestResults:
        """
        Generate comprehensive backtest results.
        
        Args:
            signals: Generated signals
            processed_data: Original processed data
            
        Returns:
            BacktestResults object
        """
        try:
            # Performance metrics
            performance_metrics = self.portfolio.get_performance_metrics()
            
            # Add execution statistics
            execution_stats = self.execution_simulator.get_execution_statistics()
            performance_metrics.update(execution_stats)
            
            # Add funding statistics
            funding_stats = self.funding_calculator.get_funding_statistics()
            performance_metrics.update(funding_stats)
            
            # Get DataFrames
            equity_curve = self.portfolio.get_equity_curve()
            trades_df = self.portfolio.get_trades_dataframe()
            
            # Get positions (from closed positions)
            positions_data = []
            for position in self.portfolio.closed_positions:
                positions_data.append(position.to_dict())
            
            positions_df = pd.DataFrame(positions_data) if positions_data else pd.DataFrame()
            
            # Get funding payments
            funding_df = self.funding_calculator.get_funding_dataframe()
            
            # Get signals DataFrame
            signals_data = []
            for asset, asset_signals in signals.items():
                for signal in asset_signals:
                    signals_data.append({
                        'timestamp': str(signal.timestamp),
                        'asset': signal.asset,
                        'signal_type': signal.signal_type.value,
                        'z_score': signal.z_score,
                        'basis_spread': signal.basis_spread,
                        'confidence': signal.confidence
                    })
            
            signals_df = pd.DataFrame(signals_data) if signals_data else pd.DataFrame()
            
            # Backtest metadata
            backtest_metadata = {
                'backtest_timestamp': datetime.now().isoformat(),
                'start_date': pd.to_datetime(processed_data[list(processed_data.keys())[0]]['datetime'].min()).strftime("%Y-%m-%d %H:%M:%S") if processed_data else None,
                'end_date': pd.to_datetime(processed_data[list(processed_data.keys())[0]]['datetime'].max()).strftime("%Y-%m-%d %H:%M:%S") if processed_data else None,
                'assets': list(processed_data.keys()),
                'total_signals': len(signals_data),
                'total_trades': len(trades_df),
                'total_positions': len(positions_df)
            }
            
            results = BacktestResults(
                performance_metrics=performance_metrics,
                equity_curve=equity_curve,
                trades=trades_df,
                positions=positions_df,
                funding_payments=funding_df,
                signals=signals_df,
                config_params=self.config.get_strategy_params(),
                backtest_metadata=backtest_metadata
            )
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error generating backtest results: {e}")
            raise
    
    def _save_backtest_results(self, results: BacktestResults) -> None:
        """Save backtest results to files."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save DataFrames
            if not results.equity_curve.empty:
                results.equity_curve.to_csv(self.results_dir / f"equity_curve_{timestamp}.csv", index=False)
            
            if not results.trades.empty:
                results.trades.to_csv(self.results_dir / f"trades_{timestamp}.csv", index=False)
            
            if not results.positions.empty:
                results.positions.to_csv(self.results_dir / f"positions_{timestamp}.csv", index=False)
            
            if not results.funding_payments.empty:
                results.funding_payments.to_csv(self.results_dir / f"funding_payments_{timestamp}.csv", index=False)
            
            if not results.signals.empty:
                results.signals.to_csv(self.results_dir / f"signals_{timestamp}.csv", index=False)
            
            # Save summary JSON
            summary = results.to_dict()
            with open(self.results_dir / f"backtest_summary_{timestamp}.json", 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            self.logger.info(f"Saved backtest results to {self.results_dir}")
            
        except Exception as e:
            self.logger.error(f"Error saving backtest results: {e}")
    
    def get_results(self) -> Optional[BacktestResults]:
        """Get the latest backtest results."""
        return self.backtest_results