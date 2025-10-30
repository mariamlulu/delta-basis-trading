"""
Abstract base class for exchange connectors.

This module defines the standard interface that all exchange connectors
must implement for consistent data collection across different exchanges.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import pandas as pd
from datetime import datetime
import logging


class ExchangeConnector(ABC):
    """
    Abstract base class for exchange connectors.
    
    This class defines the standard interface for fetching market data
    from cryptocurrency exchanges. All exchange-specific implementations
    must inherit from this class and implement the required methods.
    """
    
    def __init__(self, exchange_name: str, rate_limit: int = 1200):
        """
        Initialize the exchange connector.
        
        Args:
            exchange_name: Name of the exchange (e.g., 'binance', 'bybit')
            rate_limit: API rate limit in requests per minute
        """
        self.exchange_name = exchange_name
        self.rate_limit = rate_limit
        self.logger = logging.getLogger(f"{__name__}.{exchange_name}")
        self._exchange = None
        
    @abstractmethod
    def connect(self) -> bool:
        """
        Establish connection to the exchange API.
        
        Returns:
            True if connection successful, False otherwise
        """
        pass
    
    @abstractmethod
    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int = 1000) -> pd.DataFrame:
        """
        Fetch OHLCV (Open, High, Low, Close, Volume) data for a symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTC/USDT')
            timeframe: Timeframe for the data (e.g., '1h', '1d')
            since: Start timestamp in milliseconds
            limit: Maximum number of candles to fetch
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        pass
    
    @abstractmethod
    def fetch_funding_rates(self, symbol: str, since: int, limit: int = 1000) -> pd.DataFrame:
        """
        Fetch funding rate data for perpetual futures.
        
        Args:
            symbol: Perpetual futures symbol
            since: Start timestamp in milliseconds
            limit: Maximum number of records to fetch
            
        Returns:
            DataFrame with columns: timestamp, funding_rate, funding_time
        """
        pass
    
    @abstractmethod
    def get_spot_symbol(self, base_symbol: str) -> str:
        """
        Get the spot market symbol for a base symbol.
        
        Args:
            base_symbol: Base symbol (e.g., 'BTC/USDT')
            
        Returns:
            Exchange-specific spot symbol
        """
        pass
    
    @abstractmethod
    def get_perp_symbol(self, base_symbol: str) -> str:
        """
        Get the perpetual futures symbol for a base symbol.
        
        Args:
            base_symbol: Base symbol (e.g., 'BTC/USDT')
            
        Returns:
            Exchange-specific perpetual futures symbol
        """
        pass
    
    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if a symbol is available on the exchange.
        
        Args:
            symbol: Symbol to validate
            
        Returns:
            True if symbol is valid, False otherwise
        """
        try:
            if not self._exchange:
                self.connect()
            
            markets = self._exchange.load_markets()
            return symbol in markets
            
        except Exception as e:
            self.logger.error(f"Error validating symbol {symbol}: {e}")
            return False
    
    def get_market_info(self, symbol: str) -> Optional[Dict]:
        """
        Get market information for a symbol.
        
        Args:
            symbol: Symbol to get info for
            
        Returns:
            Dictionary with market information or None if not found
        """
        try:
            if not self._exchange:
                self.connect()
                
            markets = self._exchange.load_markets()
            return markets.get(symbol)
            
        except Exception as e:
            self.logger.error(f"Error getting market info for {symbol}: {e}")
            return None
    
    def fetch_ohlcv_batch(self, symbol: str, timeframe: str, start_time: datetime, 
                         end_time: datetime, market_type: str = 'spot') -> pd.DataFrame:
        """
        Fetch OHLCV data in batches for a date range.
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe for the data
            start_time: Start datetime
            end_time: End datetime
            market_type: 'spot' or 'perp' for market type
            
        Returns:
            Combined DataFrame with all OHLCV data
        """
        try:
            # Convert symbol based on market type
            if market_type == 'spot':
                exchange_symbol = self.get_spot_symbol(symbol)
            else:
                exchange_symbol = self.get_perp_symbol(symbol)
            
            # Calculate time range
            start_ms = int(start_time.timestamp() * 1000)
            end_ms = int(end_time.timestamp() * 1000)
            
            # Determine batch size based on timeframe
            timeframe_ms = self._get_timeframe_ms(timeframe)
            max_candles = 1000  # Most exchanges limit to 1000 candles per request
            batch_ms = timeframe_ms * max_candles
            
            all_data = []
            current_ms = start_ms
            
            self.logger.info(f"Fetching {market_type} data for {symbol} from {start_time} to {end_time}")
            
            while current_ms < end_ms:
                try:
                    # Fetch batch
                    batch_data = self.fetch_ohlcv(exchange_symbol, timeframe, current_ms, max_candles)
                    
                    if batch_data.empty:
                        self.logger.warning(f"No data returned for {symbol} at {current_ms}")
                        break
                    
                    # Filter data within our time range
                    batch_data = batch_data[
                        (batch_data['timestamp'] >= start_ms) & 
                        (batch_data['timestamp'] <= end_ms)
                    ]
                    
                    if not batch_data.empty:
                        all_data.append(batch_data)
                        self.logger.debug(f"Fetched {len(batch_data)} candles for {symbol}")
                    
                    # Update current timestamp
                    if len(batch_data) > 0:
                        current_ms = int(batch_data['timestamp'].iloc[-1]) + timeframe_ms
                    else:
                        current_ms += batch_ms
                        
                    # Rate limiting
                    import time
                    time.sleep(60 / self.rate_limit)  # Respect rate limits
                    
                except Exception as e:
                    self.logger.error(f"Error fetching batch for {symbol}: {e}")
                    current_ms += batch_ms
                    continue
            
            if all_data:
                combined_data = pd.concat(all_data, ignore_index=True)
                combined_data = combined_data.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
                
                # Add metadata columns
                combined_data['exchange'] = self.exchange_name
                combined_data['symbol'] = symbol
                combined_data['market_type'] = market_type
                
                self.logger.info(f"Successfully fetched {len(combined_data)} candles for {symbol} {market_type}")
                return combined_data
            else:
                self.logger.warning(f"No data fetched for {symbol} {market_type}")
                return pd.DataFrame()
                
        except Exception as e:
            self.logger.error(f"Error in batch fetch for {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_funding_rates_batch(self, symbol: str, start_time: datetime, 
                                 end_time: datetime) -> pd.DataFrame:
        """
        Fetch funding rate data in batches for a date range.
        
        Args:
            symbol: Perpetual futures symbol
            start_time: Start datetime
            end_time: End datetime
            
        Returns:
            DataFrame with funding rate data
        """
        try:
            perp_symbol = self.get_perp_symbol(symbol)
            start_ms = int(start_time.timestamp() * 1000)
            end_ms = int(end_time.timestamp() * 1000)
            
            all_data = []
            current_ms = start_ms
            
            self.logger.info(f"Fetching funding rates for {symbol} from {start_time} to {end_time}")
            
            while current_ms < end_ms:
                try:
                    batch_data = self.fetch_funding_rates(perp_symbol, current_ms, 1000)
                    
                    if batch_data.empty:
                        break
                    
                    # Filter data within our time range
                    batch_data = batch_data[
                        (batch_data['timestamp'] >= start_ms) & 
                        (batch_data['timestamp'] <= end_ms)
                    ]
                    
                    if not batch_data.empty:
                        all_data.append(batch_data)
                    
                    # Update timestamp (funding rates are typically 8 hours apart)
                    if len(batch_data) > 0:
                        current_ms = int(batch_data['timestamp'].iloc[-1]) + (8 * 60 * 60 * 1000)
                    else:
                        current_ms += (24 * 60 * 60 * 1000)  # Skip 24 hours if no data
                    
                    # Rate limiting
                    import time
                    time.sleep(60 / self.rate_limit)
                    
                except Exception as e:
                    self.logger.error(f"Error fetching funding rates for {symbol}: {e}")
                    current_ms += (24 * 60 * 60 * 1000)
                    continue
            
            if all_data:
                combined_data = pd.concat(all_data, ignore_index=True)
                combined_data = combined_data.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
                
                # Add metadata
                combined_data['exchange'] = self.exchange_name
                combined_data['symbol'] = symbol
                
                self.logger.info(f"Successfully fetched {len(combined_data)} funding rate records for {symbol}")
                return combined_data
            else:
                return pd.DataFrame()
                
        except Exception as e:
            self.logger.error(f"Error fetching funding rates for {symbol}: {e}")
            return pd.DataFrame()
    
    def _get_timeframe_ms(self, timeframe: str) -> int:
        """
        Convert timeframe string to milliseconds.
        
        Args:
            timeframe: Timeframe string (e.g., '1m', '1h', '1d')
            
        Returns:
            Timeframe in milliseconds
        """
        timeframe_map = {
            '1m': 60 * 1000,
            '5m': 5 * 60 * 1000,
            '15m': 15 * 60 * 1000,
            '30m': 30 * 60 * 1000,
            '1h': 60 * 60 * 1000,
            '4h': 4 * 60 * 60 * 1000,
            '1d': 24 * 60 * 60 * 1000
        }
        return timeframe_map.get(timeframe, 60 * 60 * 1000)  # Default to 1 hour
    
    def health_check(self) -> Dict[str, bool]:
        """
        Perform a health check on the exchange connection.
        
        Returns:
            Dictionary with health check results
        """
        results = {
            'connection': False,
            'markets_loaded': False,
            'api_responsive': False
        }
        
        try:
            # Test connection
            if self.connect():
                results['connection'] = True
                
                # Test market loading
                markets = self._exchange.load_markets()
                if markets:
                    results['markets_loaded'] = True
                
                # Test API responsiveness with a simple call
                ticker = self._exchange.fetch_ticker('BTC/USDT')
                if ticker:
                    results['api_responsive'] = True
                    
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
        
        return results