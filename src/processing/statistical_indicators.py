"""
Statistical indicators module for basis trading signals.

This module provides statistical indicators including z-scores, moving averages,
volatility measures, and other technical indicators used for mean-reversion
trading strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import logging
from scipy import stats


class StatisticalIndicators:
    """
    Calculator for statistical indicators used in basis trading strategies.
    
    This class provides methods to calculate z-scores, moving averages,
    volatility measures, and other statistical indicators for mean-reversion
    trading signals.
    """
    
    def __init__(self, min_periods: int = 100):
        """
        Initialize the statistical indicators calculator.
        
        Args:
            min_periods: Minimum number of periods required for calculations
        """
        self.min_periods = min_periods
        self.logger = logging.getLogger(__name__)
    
    def calculate_z_scores(self, data: pd.DataFrame, value_column: str = 'basis_spread',
                          lookback_hours: int = 336) -> pd.DataFrame:
        """
        Calculate rolling z-scores for basis spreads.
        
        Args:
            data: DataFrame with basis spread data
            value_column: Column name containing values for z-score calculation
            lookback_hours: Rolling window size in hours (default: 336 = 14 days)
            
        Returns:
            DataFrame with z-score calculations
        """
        try:
            if data.empty or value_column not in data.columns:
                self.logger.warning(f"Invalid data or missing column: {value_column}")
                return data
            
            result_data = data.copy()
            values = result_data[value_column]
            
            # Calculate rolling statistics
            rolling_mean = values.rolling(window=lookback_hours, min_periods=self.min_periods).mean()
            rolling_std = values.rolling(window=lookback_hours, min_periods=self.min_periods).std()
            
            # Calculate z-scores
            result_data['z_score'] = (values - rolling_mean) / rolling_std
            result_data['rolling_mean'] = rolling_mean
            result_data['rolling_std'] = rolling_std
            
            # Calculate additional z-score metrics
            result_data['z_score_abs'] = abs(result_data['z_score'])
            result_data['z_score_squared'] = result_data['z_score'] ** 2
            
            # Flag extreme z-scores
            result_data['z_extreme_2'] = abs(result_data['z_score']) > 2.0
            result_data['z_extreme_3'] = abs(result_data['z_score']) > 3.0
            result_data['z_extreme_4'] = abs(result_data['z_score']) > 4.0
            
            # Calculate percentile ranks
            result_data['percentile_rank'] = values.rolling(
                window=lookback_hours, min_periods=self.min_periods
            ).apply(lambda x: stats.percentileofscore(x, x.iloc[-1]) / 100, raw=False)
            
            valid_z_scores = result_data['z_score'].dropna()
            if not valid_z_scores.empty:
                self.logger.info(f"Calculated z-scores for {len(valid_z_scores)} periods. "
                               f"Mean: {valid_z_scores.mean():.3f}, Std: {valid_z_scores.std():.3f}")
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Error calculating z-scores: {e}")
            return data
    
    def calculate_multiple_z_scores(self, basis_data: Dict[str, pd.DataFrame],
                                   lookback_hours: int = 336) -> Dict[str, pd.DataFrame]:
        """
        Calculate z-scores for multiple assets.
        
        Args:
            basis_data: Dictionary with asset -> DataFrame of basis spreads
            lookback_hours: Rolling window size in hours
            
        Returns:
            Dictionary with asset -> DataFrame including z-scores
        """
        z_score_data = {}
        
        for asset, data in basis_data.items():
            self.logger.info(f"Calculating z-scores for {asset}")
            
            try:
                z_scores = self.calculate_z_scores(data, 'basis_spread', lookback_hours)
                z_score_data[asset] = z_scores
                
                # Log statistics
                valid_z = z_scores['z_score'].dropna()
                if not valid_z.empty:
                    extreme_count = (abs(valid_z) > 2.0).sum()
                    self.logger.info(f"{asset}: {len(valid_z)} z-scores calculated, "
                                   f"{extreme_count} extreme values (|z| > 2.0)")
                
            except Exception as e:
                self.logger.error(f"Error calculating z-scores for {asset}: {e}")
                z_score_data[asset] = data  # Return original data if calculation fails
        
        return z_score_data
    
    def calculate_moving_averages(self, data: pd.DataFrame, value_column: str = 'basis_spread',
                                 windows: List[int] = [24, 72, 168]) -> pd.DataFrame:
        """
        Calculate multiple moving averages.
        
        Args:
            data: DataFrame with data
            value_column: Column to calculate moving averages for
            windows: List of window sizes in hours
            
        Returns:
            DataFrame with moving averages
        """
        try:
            if data.empty or value_column not in data.columns:
                return data
            
            result_data = data.copy()
            values = result_data[value_column]
            
            for window in windows:
                # Simple moving average
                result_data[f'sma_{window}'] = values.rolling(window=window).mean()
                
                # Exponential moving average
                result_data[f'ema_{window}'] = values.ewm(span=window).mean()
                
                # Moving standard deviation
                result_data[f'std_{window}'] = values.rolling(window=window).std()
                
                # Bollinger Bands
                sma = result_data[f'sma_{window}']
                std = result_data[f'std_{window}']
                result_data[f'bb_upper_{window}'] = sma + (2 * std)
                result_data[f'bb_lower_{window}'] = sma - (2 * std)
                result_data[f'bb_position_{window}'] = (values - sma) / (2 * std)
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Error calculating moving averages: {e}")
            return data
    
    def calculate_volatility_indicators(self, data: pd.DataFrame, 
                                      value_column: str = 'basis_spread',
                                      windows: List[int] = [24, 72, 168]) -> pd.DataFrame:
        """
        Calculate volatility indicators.
        
        Args:
            data: DataFrame with data
            value_column: Column to calculate volatility for
            windows: List of window sizes in hours
            
        Returns:
            DataFrame with volatility indicators
        """
        try:
            if data.empty or value_column not in data.columns:
                return data
            
            result_data = data.copy()
            values = result_data[value_column]
            
            # Calculate returns
            result_data['returns'] = values.pct_change()
            result_data['log_returns'] = np.log(values / values.shift(1))
            
            for window in windows:
                returns = result_data['returns']
                log_returns = result_data['log_returns']
                
                # Rolling volatility (standard deviation of returns)
                result_data[f'volatility_{window}'] = returns.rolling(window=window).std()
                
                # Annualized volatility (assuming 24 hours per day, 365 days per year)
                result_data[f'volatility_annualized_{window}'] = (
                    result_data[f'volatility_{window}'] * np.sqrt(24 * 365)
                )
                
                # Average True Range (ATR) approximation
                high_low = abs(values.rolling(window=2).max() - values.rolling(window=2).min())
                result_data[f'atr_{window}'] = high_low.rolling(window=window).mean()
                
                # Realized volatility using log returns
                result_data[f'realized_vol_{window}'] = (
                    log_returns.rolling(window=window).std() * np.sqrt(24 * 365)
                )
                
                # GARCH-like volatility (exponentially weighted)
                result_data[f'ewm_vol_{window}'] = (
                    returns.ewm(span=window).std() * np.sqrt(24 * 365)
                )
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Error calculating volatility indicators: {e}")
            return data
    
    def calculate_momentum_indicators(self, data: pd.DataFrame,
                                    value_column: str = 'basis_spread',
                                    windows: List[int] = [24, 72, 168]) -> pd.DataFrame:
        """
        Calculate momentum indicators.
        
        Args:
            data: DataFrame with data
            value_column: Column to calculate momentum for
            windows: List of window sizes in hours
            
        Returns:
            DataFrame with momentum indicators
        """
        try:
            if data.empty or value_column not in data.columns:
                return data
            
            result_data = data.copy()
            values = result_data[value_column]
            
            for window in windows:
                # Rate of Change (ROC)
                result_data[f'roc_{window}'] = (values / values.shift(window) - 1) * 100
                
                # Momentum
                result_data[f'momentum_{window}'] = values - values.shift(window)
                
                # RSI (Relative Strength Index)
                delta = values.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
                rs = gain / loss
                result_data[f'rsi_{window}'] = 100 - (100 / (1 + rs))
                
                # Stochastic Oscillator
                lowest_low = values.rolling(window=window).min()
                highest_high = values.rolling(window=window).max()
                result_data[f'stoch_{window}'] = (
                    (values - lowest_low) / (highest_high - lowest_low) * 100
                )
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Error calculating momentum indicators: {e}")
            return data
    
    def calculate_mean_reversion_indicators(self, data: pd.DataFrame,
                                          value_column: str = 'basis_spread',
                                          lookback_hours: int = 336) -> pd.DataFrame:
        """
        Calculate mean reversion specific indicators.
        
        Args:
            data: DataFrame with data
            value_column: Column to analyze
            lookback_hours: Lookback period for calculations
            
        Returns:
            DataFrame with mean reversion indicators
        """
        try:
            if data.empty or value_column not in data.columns:
                return data
            
            result_data = data.copy()
            values = result_data[value_column]
            
            # Calculate z-scores first
            result_data = self.calculate_z_scores(result_data, value_column, lookback_hours)
            
            # Mean reversion strength (how quickly values return to mean)
            rolling_mean = values.rolling(window=lookback_hours).mean()
            deviations = abs(values - rolling_mean)
            result_data['mean_reversion_strength'] = (
                deviations.rolling(window=24).mean() / deviations.rolling(window=lookback_hours).mean()
            )
            
            # Half-life of mean reversion (approximate)
            result_data['half_life'] = self._calculate_half_life(values, lookback_hours)
            
            # Hurst exponent (measure of mean reversion vs trending)
            result_data['hurst_exponent'] = self._calculate_hurst_exponent(values, lookback_hours)
            
            # Ornstein-Uhlenbeck process parameters
            ou_params = self._calculate_ou_parameters(values, lookback_hours)
            result_data['ou_theta'] = ou_params['theta']  # Mean reversion speed
            result_data['ou_mu'] = ou_params['mu']        # Long-term mean
            result_data['ou_sigma'] = ou_params['sigma']  # Volatility
            
            # Distance from mean in standard deviations
            result_data['distance_from_mean'] = abs(result_data['z_score'])
            
            # Mean reversion probability (based on historical patterns)
            result_data['reversion_probability'] = self._calculate_reversion_probability(
                result_data, lookback_hours
            )
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Error calculating mean reversion indicators: {e}")
            return data
    
    def _calculate_half_life(self, values: pd.Series, window: int) -> pd.Series:
        """Calculate rolling half-life of mean reversion."""
        try:
            half_lives = []
            
            for i in range(len(values)):
                if i < window:
                    half_lives.append(np.nan)
                    continue
                
                window_data = values.iloc[i-window:i]
                
                # Simple AR(1) model: y_t = alpha + beta * y_{t-1} + epsilon_t
                y = window_data.values[1:]
                y_lag = window_data.values[:-1]
                
                if len(y) > 10:  # Need sufficient data
                    try:
                        # Linear regression
                        beta = np.corrcoef(y, y_lag)[0, 1] * (np.std(y) / np.std(y_lag))
                        
                        if beta > 0 and beta < 1:
                            half_life = -np.log(2) / np.log(beta)
                            half_lives.append(min(half_life, window))  # Cap at window size
                        else:
                            half_lives.append(np.nan)
                    except:
                        half_lives.append(np.nan)
                else:
                    half_lives.append(np.nan)
            
            return pd.Series(half_lives, index=values.index)
            
        except Exception as e:
            self.logger.error(f"Error calculating half-life: {e}")
            return pd.Series(np.nan, index=values.index)
    
    def _calculate_hurst_exponent(self, values: pd.Series, window: int) -> pd.Series:
        """Calculate rolling Hurst exponent."""
        try:
            hurst_values = []
            
            for i in range(len(values)):
                if i < window:
                    hurst_values.append(np.nan)
                    continue
                
                window_data = values.iloc[i-window:i].values
                
                if len(window_data) > 50:  # Need sufficient data
                    try:
                        # Calculate Hurst exponent using R/S analysis
                        n = len(window_data)
                        lags = range(2, min(n//4, 100))
                        
                        rs_values = []
                        for lag in lags:
                            # Calculate R/S statistic
                            mean_val = np.mean(window_data)
                            cumulative_deviations = np.cumsum(window_data - mean_val)
                            
                            # Split into sub-periods
                            sub_periods = n // lag
                            rs_sub = []
                            
                            for j in range(sub_periods):
                                start_idx = j * lag
                                end_idx = (j + 1) * lag
                                sub_data = cumulative_deviations[start_idx:end_idx]
                                
                                if len(sub_data) > 1:
                                    range_val = np.max(sub_data) - np.min(sub_data)
                                    std_val = np.std(window_data[start_idx:end_idx])
                                    
                                    if std_val > 0:
                                        rs_sub.append(range_val / std_val)
                            
                            if rs_sub:
                                rs_values.append(np.mean(rs_sub))
                        
                        if len(rs_values) > 5:
                            # Linear regression of log(R/S) vs log(lag)
                            log_lags = np.log(lags[:len(rs_values)])
                            log_rs = np.log(rs_values)
                            
                            hurst = np.polyfit(log_lags, log_rs, 1)[0]
                            hurst_values.append(max(0, min(1, hurst)))  # Clamp between 0 and 1
                        else:
                            hurst_values.append(np.nan)
                            
                    except:
                        hurst_values.append(np.nan)
                else:
                    hurst_values.append(np.nan)
            
            return pd.Series(hurst_values, index=values.index)
            
        except Exception as e:
            self.logger.error(f"Error calculating Hurst exponent: {e}")
            return pd.Series(np.nan, index=values.index)
    
    def _calculate_ou_parameters(self, values: pd.Series, window: int) -> Dict[str, pd.Series]:
        """Calculate Ornstein-Uhlenbeck process parameters."""
        try:
            theta_values = []
            mu_values = []
            sigma_values = []
            
            for i in range(len(values)):
                if i < window:
                    theta_values.append(np.nan)
                    mu_values.append(np.nan)
                    sigma_values.append(np.nan)
                    continue
                
                window_data = values.iloc[i-window:i]
                
                if len(window_data) > 10:
                    try:
                        # Estimate OU parameters using maximum likelihood
                        y = window_data.values
                        n = len(y)
                        
                        # Calculate differences
                        dy = np.diff(y)
                        y_lag = y[:-1]
                        
                        # Estimate mu (long-term mean)
                        mu = np.mean(y)
                        
                        # Estimate theta (mean reversion speed)
                        y_centered = y_lag - mu
                        if np.var(y_centered) > 0:
                            theta = -np.sum(dy * y_centered) / np.sum(y_centered ** 2)
                            theta = max(0, theta)  # Ensure positive
                        else:
                            theta = 0
                        
                        # Estimate sigma (volatility)
                        if theta > 0:
                            residuals = dy + theta * y_centered
                            sigma = np.sqrt(np.var(residuals) * 2 * theta)
                        else:
                            sigma = np.std(dy)
                        
                        theta_values.append(theta)
                        mu_values.append(mu)
                        sigma_values.append(sigma)
                        
                    except:
                        theta_values.append(np.nan)
                        mu_values.append(np.nan)
                        sigma_values.append(np.nan)
                else:
                    theta_values.append(np.nan)
                    mu_values.append(np.nan)
                    sigma_values.append(np.nan)
            
            return {
                'theta': pd.Series(theta_values, index=values.index),
                'mu': pd.Series(mu_values, index=values.index),
                'sigma': pd.Series(sigma_values, index=values.index)
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating OU parameters: {e}")
            return {
                'theta': pd.Series(np.nan, index=values.index),
                'mu': pd.Series(np.nan, index=values.index),
                'sigma': pd.Series(np.nan, index=values.index)
            }
    
    def _calculate_reversion_probability(self, data: pd.DataFrame, window: int) -> pd.Series:
        """Calculate probability of mean reversion based on historical patterns."""
        try:
            if 'z_score' not in data.columns:
                return pd.Series(np.nan, index=data.index)
            
            probabilities = []
            z_scores = data['z_score']
            
            for i in range(len(data)):
                if i < window:
                    probabilities.append(np.nan)
                    continue
                
                current_z = z_scores.iloc[i]
                if pd.isna(current_z):
                    probabilities.append(np.nan)
                    continue
                
                # Look at historical data
                historical_z = z_scores.iloc[i-window:i]
                
                # Find similar z-score levels (within 0.5 standard deviations)
                similar_levels = historical_z[abs(historical_z - current_z) < 0.5]
                
                if len(similar_levels) > 5:
                    # Calculate how often these levels reverted within next 24 hours
                    reversion_count = 0
                    total_count = 0
                    
                    for j in similar_levels.index:
                        idx_pos = data.index.get_loc(j)
                        if idx_pos < len(data) - 24:  # Ensure we have 24 hours of future data
                            future_z = z_scores.iloc[idx_pos+1:idx_pos+25]
                            
                            # Check if z-score moved closer to zero
                            if not future_z.empty:
                                min_future_abs_z = abs(future_z).min()
                                if min_future_abs_z < abs(current_z) * 0.7:  # 30% closer to mean
                                    reversion_count += 1
                                total_count += 1
                    
                    if total_count > 0:
                        probability = reversion_count / total_count
                        probabilities.append(probability)
                    else:
                        probabilities.append(0.5)  # Neutral probability
                else:
                    probabilities.append(0.5)  # Neutral probability
            
            return pd.Series(probabilities, index=data.index)
            
        except Exception as e:
            self.logger.error(f"Error calculating reversion probability: {e}")
            return pd.Series(np.nan, index=data.index)