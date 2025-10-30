"""
Unit tests for core calculation functions.

This module tests the fundamental calculations used throughout
the delta basis trading system.
"""

import unittest
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from processing.basis_calculator import BasisCalculator
from processing.statistical_indicators import StatisticalIndicators
from signals.threshold_strategy import ThresholdStrategy, SignalType
from backtest.portfolio import Portfolio


class TestBasisCalculator(unittest.TestCase):
    """Test basis spread calculations."""
    
    def setUp(self):
        """Set up test data."""
        self.calculator = BasisCalculator()
        
        # Create sample data
        dates = pd.date_range('2023-01-01', periods=100, freq='1H')
        self.spot_data = pd.DataFrame({
            'datetime': dates,
            'open': 30000 + np.random.randn(100) * 10,
            'high': 30050 + np.random.randn(100) * 10,
            'low': 29950 + np.random.randn(100) * 10,
            'close': 30000 + np.random.randn(100) * 10,
            'volume': np.random.exponential(1000, 100)
        })
        
        self.perp_data = self.spot_data.copy()
        # Add small basis
        basis = np.random.normal(5, 2, 100)
        for col in ['open', 'high', 'low', 'close']:
            self.perp_data[col] += basis
    
    def test_basis_calculation(self):
        """Test basic basis spread calculation."""
        result = self.calculator.calculate_basis_spread(self.spot_data, self.perp_data)
        
        self.assertFalse(result.empty)
        self.assertIn('basis_spread', result.columns)
        self.assertIn('basis_spread_pct', result.columns)
        self.assertEqual(len(result), len(self.spot_data))
    
    def test_basis_statistics(self):
        """Test basis statistics calculation."""
        basis_data = self.calculator.calculate_basis_spread(self.spot_data, self.perp_data)
        stats = self.calculator.calculate_basis_statistics(basis_data)
        
        self.assertIn('mean', stats)
        self.assertIn('std', stats)
        self.assertIn('min', stats)
        self.assertIn('max', stats)
        self.assertGreater(stats['count'], 0)


class TestStatisticalIndicators(unittest.TestCase):
    """Test statistical indicator calculations."""
    
    def setUp(self):
        """Set up test data."""
        self.indicators = StatisticalIndicators()
        
        # Create sample basis data
        dates = pd.date_range('2023-01-01', periods=500, freq='1H')
        basis_spread = np.random.normal(0, 5, 500)
        
        self.test_data = pd.DataFrame({
            'datetime': dates,
            'basis_spread': basis_spread
        })
    
    def test_z_score_calculation(self):
        """Test z-score calculation."""
        result = self.indicators.calculate_z_scores(self.test_data, 'basis_spread', 168)
        
        self.assertIn('z_score', result.columns)
        self.assertIn('rolling_mean', result.columns)
        self.assertIn('rolling_std', result.columns)
        
        # Check z-score properties (should be approximately normal)
        z_scores = result['z_score'].dropna()
        self.assertGreater(len(z_scores), 100)  # Should have sufficient data
    
    def test_moving_averages(self):
        """Test moving average calculations."""
        result = self.indicators.calculate_moving_averages(self.test_data, 'basis_spread')
        
        self.assertIn('sma_24', result.columns)
        self.assertIn('ema_24', result.columns)
        self.assertIn('std_24', result.columns)


class TestThresholdStrategy(unittest.TestCase):
    """Test threshold-based signal generation."""
    
    def setUp(self):
        """Set up test data."""
        self.strategy = ThresholdStrategy(z_entry=2.0, z_exit=0.5, z_stop=4.0)
        
        # Create test data with known z-scores
        dates = pd.date_range('2023-01-01', periods=100, freq='1H')
        z_scores = np.array([0.1, 0.5, 1.5, 2.5, 3.0, 1.0, 0.3, -0.2, -2.1, -1.5] * 10)
        
        self.test_data = pd.DataFrame({
            'datetime': dates,
            'asset': 'BTC/USDT',
            'z_score': z_scores,
            'basis_spread': z_scores * 5  # Arbitrary basis spread
        })
    
    def test_signal_generation(self):
        """Test signal generation logic."""
        signals = self.strategy.generate_signals(self.test_data)
        
        self.assertIsInstance(signals, list)
        
        # Check that signals are generated for extreme z-scores
        entry_signals = [s for s in signals if s.signal_type in [SignalType.ENTRY_LONG, SignalType.ENTRY_SHORT]]
        self.assertGreater(len(entry_signals), 0)
    
    def test_signal_thresholds(self):
        """Test signal threshold logic."""
        # Test entry signal
        entry_signal = self.strategy._evaluate_signal(
            datetime.now(), 'BTC/USDT', 2.5, 10.0, None
        )
        self.assertIn(entry_signal.signal_type, [SignalType.ENTRY_LONG, SignalType.ENTRY_SHORT])
        
        # Test no signal
        no_signal = self.strategy._evaluate_signal(
            datetime.now(), 'BTC/USDT', 1.0, 5.0, None
        )
        self.assertEqual(no_signal.signal_type, SignalType.NO_SIGNAL)


class TestPortfolio(unittest.TestCase):
    """Test portfolio management functions."""
    
    def setUp(self):
        """Set up test portfolio."""
        self.portfolio = Portfolio(initial_capital=100000, notional_fraction=0.5)
    
    def test_portfolio_initialization(self):
        """Test portfolio initialization."""
        self.assertEqual(self.portfolio.nav, 100000)
        self.assertEqual(self.portfolio.cash, 100000)
        self.assertEqual(len(self.portfolio.open_positions), 0)
    
    def test_position_sizing(self):
        """Test position size calculation."""
        asset_price = 30000
        position_size = self.portfolio.calculate_position_size(asset_price)
        
        expected_size = (100000 * 0.5) / 30000  # 50% of NAV / price
        self.assertAlmostEqual(position_size, expected_size, places=6)
    
    def test_nav_update(self):
        """Test NAV update with price changes."""
        # Add some positions first (simplified)
        self.portfolio.spot_positions['BTC/USDT'] = 1.0
        self.portfolio.perp_positions['BTC/USDT'] = -3.0
        
        # Update with new prices
        current_prices = {
            'BTC/USDT': {'spot': 31000, 'perp': 31050}
        }
        
        self.portfolio.update_nav(current_prices, datetime.now())
        
        # NAV should be updated (exact value depends on implementation)
        self.assertIsInstance(self.portfolio.nav, float)
        self.assertGreater(len(self.portfolio.snapshots), 1)


if __name__ == '__main__':
    # Run all tests
    unittest.main(verbosity=2)