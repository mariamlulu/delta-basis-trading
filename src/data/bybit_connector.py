"""
Bybit exchange connector implementation.

This module provides a concrete implementation of the ExchangeConnector
for the Bybit cryptocurrency exchange, supporting both spot and
perpetual futures markets.
"""

import ccxt
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime
import time
import logging

from data.exchange_connector import ExchangeConnector


class BybitConnector(ExchangeConnector):
    """
    Bybit exchange connector for fetching market data.
    
    This class implements the ExchangeConnector interface specifically
    for Bybit, handling both spot and perpetual futures markets.
    """
    
    def __init__(self, api_key: Optional[str] = None, api_secret: Optional[str] = None, 
                 sandbox: bool = False):
        """
        Initialize Bybit connector.
        
        Args:
            api_key: Bybit API key (optional for public data)
            api_secret: Bybit API secret (optional for public data)
            sandbox: Whether to use sandbox/testnet environment
        """
        super().__init__('bybit', rate_limit=600)  # 600 requests per minute for Bybit
        
        self.api_key = api_key
        self.api_secret = api_secret
        self.sandbox = sandbox
        self._exchange = None
        
    def connect(self) -> bool:
        """
        Establish connection to Bybit API.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Initialize Bybit exchange
            self._exchange = ccxt.bybit({
                'apiKey': self.api_key,
                'secret': self.api_secret,
                'sandbox': self.sandbox,
                'enableRateLimit': True,
                'options': {
                    'unified': True  # Use unified trading account
                }
            })
            
            # Test connection
            self._exchange.load_markets()
            
            self.logger.info("Successfully connected to Bybit API")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect to Bybit: {e}")
            return False
    
    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int = 1000) -> pd.DataFrame:
        """
        Fetch OHLCV data from Bybit.
        
        Args:
            symbol: Trading symbol (e.g., 'BTC/USDT')
            timeframe: Timeframe for the data (e.g., '1h')
            since: Start timestamp in milliseconds
            limit: Maximum number of candles to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            if not self._exchange:
                self.connect()
            
            # Bybit has a limit of 1000 candles per request
            limit = min(limit, 1000)
            
            # Fetch OHLCV data
            ohlcv_data = self._exchange.fetch_ohlcv(symbol, timeframe, since, limit)
            
            if not ohlcv_data:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(ohlcv_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
            # Convert timestamp to datetime for easier handling
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            
            self.logger.debug(f"Fetched {len(df)} candles for {symbol}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching OHLCV for {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_funding_rates(self, symbol: str, since: int, limit: int = 1000) -> pd.DataFrame:
        """
        Fetch funding rate data from Bybit.
        
        Args:
            symbol: Perpetual futures symbol
            since: Start timestamp in milliseconds
            limit: Maximum number of records to fetch
            
        Returns:
            DataFrame with funding rate data
        """
        try:
            if not self._exchange:
                self.connect()
            
            # Bybit uses a different method for funding rates
            funding_data = self._exchange.fetch_funding_rate_history(symbol, since, limit)
            
            if not funding_data:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(funding_data)
            
            # Standardize column names based on Bybit's response format
            column_mapping = {
                'timestamp': 'funding_time',
                'fundingRate': 'funding_rate',
                'funding_rate': 'funding_rate',  # In case it's already named correctly
                'fundingTimestamp': 'funding_time'
            }
            
            for old_col, new_col in column_mapping.items():
                if old_col in df.columns:
                    df = df.rename(columns={old_col: new_col})
            
            # Ensure we have the required columns
            required_columns = ['funding_time', 'funding_rate']
            for col in required_columns:
                if col not in df.columns:
                    self.logger.warning(f"Missing column {col} in funding rate data")
                    return pd.DataFrame()
            
            # Add timestamp column for consistency
            df['timestamp'] = df['funding_time']
            
            # Convert funding_time to datetime
            df['datetime'] = pd.to_datetime(df['funding_time'], unit='ms')
            
            self.logger.debug(f"Fetched {len(df)} funding rate records for {symbol}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching funding rates for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_spot_symbol(self, base_symbol: str) -> str:
        """
        Get Bybit spot symbol format.
        
        Args:
            base_symbol: Base symbol (e.g., 'BTC/USDT')
            
        Returns:
            Bybit spot symbol format
        """
        # Bybit spot symbols are typically in format 'BTC/USDT'
        if '/' in base_symbol:
            return base_symbol
        else:
            # Handle cases where symbol might be in different format
            if base_symbol.endswith('USDT'):
                base = base_symbol[:-4]
                return f"{base}/USDT"
            else:
                return f"{base_symbol}/USDT"
    
    def get_perp_symbol(self, base_symbol: str) -> str:
        """
        Get Bybit perpetual futures symbol format.
        
        Args:
            base_symbol: Base symbol (e.g., 'BTC/USDT')
            
        Returns:
            Bybit perpetual futures symbol format
        """
        # Bybit perpetual futures symbols are in format 'BTC/USDT:USDT'
        if ':USDT' in base_symbol:
            return base_symbol
        elif '/' in base_symbol:
            return f"{base_symbol}:USDT"
        else:
            if base_symbol.endswith('USDT'):
                base = base_symbol[:-4]
                return f"{base}/USDT:USDT"
            else:
                return f"{base_symbol}/USDT:USDT"
    
    def get_available_symbols(self, market_type: str = 'spot') -> List[str]:
        """
        Get list of available symbols for a market type.
        
        Args:
            market_type: 'spot' or 'swap' (Bybit uses 'swap' for perpetuals)
            
        Returns:
            List of available symbols
        """
        try:
            if not self._exchange:
                self.connect()
            
            markets = self._exchange.load_markets()
            
            # Filter symbols based on market type and USDT pairs
            filtered_symbols = []
            for symbol, market_info in markets.items():
                if 'USDT' in symbol:
                    if market_type == 'spot' and market_info.get('spot', False):
                        filtered_symbols.append(symbol)
                    elif market_type == 'swap' and market_info.get('swap', False):
                        filtered_symbols.append(symbol)
            
            return sorted(filtered_symbols)
            
        except Exception as e:
            self.logger.error(f"Error getting available symbols: {e}")
            return []
    
    def get_market_info(self, symbol: str) -> Optional[Dict]:
        """
        Get detailed market information for a symbol.
        
        Args:
            symbol: Symbol to get info for
            
        Returns:
            Dictionary with market information
        """
        try:
            if not self._exchange:
                self.connect()
            
            markets = self._exchange.load_markets()
            market_info = markets.get(symbol)
            
            if market_info:
                return {
                    'symbol': symbol,
                    'base': market_info.get('base'),
                    'quote': market_info.get('quote'),
                    'active': market_info.get('active'),
                    'type': market_info.get('type'),
                    'spot': market_info.get('spot'),
                    'future': market_info.get('future'),
                    'swap': market_info.get('swap'),
                    'precision': market_info.get('precision'),
                    'limits': market_info.get('limits')
                }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting market info for {symbol}: {e}")
            return None
    
    def fetch_ticker(self, symbol: str) -> Optional[Dict]:
        """
        Fetch current ticker information for a symbol.
        
        Args:
            symbol: Symbol to fetch ticker for
            
        Returns:
            Dictionary with ticker information
        """
        try:
            if not self._exchange:
                self.connect()
            
            ticker = self._exchange.fetch_ticker(symbol)
            
            return {
                'symbol': symbol,
                'timestamp': ticker.get('timestamp'),
                'datetime': ticker.get('datetime'),
                'high': ticker.get('high'),
                'low': ticker.get('low'),
                'bid': ticker.get('bid'),
                'ask': ticker.get('ask'),
                'last': ticker.get('last'),
                'close': ticker.get('close'),
                'baseVolume': ticker.get('baseVolume'),
                'quoteVolume': ticker.get('quoteVolume')
            }
            
        except Exception as e:
            self.logger.error(f"Error fetching ticker for {symbol}: {e}")
            return None
    
    def validate_connection(self) -> bool:
        """
        Validate that the connection to Bybit is working.
        
        Returns:
            True if connection is valid, False otherwise
        """
        try:
            if not self._exchange:
                self.connect()
            
            # Test connection with a simple ticker fetch
            ticker = self._exchange.fetch_ticker('BTC/USDT')
            return ticker is not None
            
        except Exception as e:
            self.logger.error(f"Connection validation failed: {e}")
            return False
    
    def get_server_time(self) -> Optional[int]:
        """
        Get Bybit server time.
        
        Returns:
            Server timestamp in milliseconds
        """
        try:
            if not self._exchange:
                self.connect()
            
            # Bybit provides server time through a specific method
            server_time = self._exchange.fetch_time()
            return server_time
            
        except Exception as e:
            self.logger.error(f"Error getting server time: {e}")
            return None
    
    def get_exchange_info(self) -> Dict:
        """
        Get comprehensive exchange information.
        
        Returns:
            Dictionary with exchange information
        """
        try:
            info = {
                'name': 'Bybit',
                'id': 'bybit',
                'available': self._exchange is not None,
                'rate_limit': self.rate_limit,
                'sandbox': self.sandbox
            }
            
            if self._exchange:
                markets = self._exchange.load_markets()
                info['total_markets'] = len(markets)
                
                # Count different market types
                spot_count = sum(1 for m in markets.values() if m.get('spot', False))
                swap_count = sum(1 for m in markets.values() if m.get('swap', False))
                
                info['spot_markets_count'] = spot_count
                info['swap_markets_count'] = swap_count
            
            return info
            
        except Exception as e:
            self.logger.error(f"Error getting exchange info: {e}")
            return {'name': 'Bybit', 'error': str(e)}
    
    def fetch_order_book(self, symbol: str, limit: int = 100) -> Optional[Dict]:
        """
        Fetch order book data for a symbol.
        
        Args:
            symbol: Symbol to fetch order book for
            limit: Number of order book entries to fetch
            
        Returns:
            Dictionary with order book data
        """
        try:
            if not self._exchange:
                self.connect()
            
            order_book = self._exchange.fetch_order_book(symbol, limit)
            
            return {
                'symbol': symbol,
                'timestamp': order_book.get('timestamp'),
                'datetime': order_book.get('datetime'),
                'bids': order_book.get('bids', []),
                'asks': order_book.get('asks', []),
                'nonce': order_book.get('nonce')
            }
            
        except Exception as e:
            self.logger.error(f"Error fetching order book for {symbol}: {e}")
            return None
    
    def get_funding_rate_info(self, symbol: str) -> Optional[Dict]:
        """
        Get current funding rate information for a perpetual symbol.
        
        Args:
            symbol: Perpetual futures symbol
            
        Returns:
            Dictionary with funding rate information
        """
        try:
            if not self._exchange:
                self.connect()
            
            # Fetch current funding rate
            funding_rate = self._exchange.fetch_funding_rate(symbol)
            
            return {
                'symbol': symbol,
                'funding_rate': funding_rate.get('fundingRate'),
                'funding_timestamp': funding_rate.get('fundingTimestamp'),
                'funding_datetime': funding_rate.get('fundingDatetime'),
                'next_funding_time': funding_rate.get('nextFundingTime'),
                'next_funding_datetime': funding_rate.get('nextFundingDatetime')
            }
            
        except Exception as e:
            self.logger.error(f"Error getting funding rate info for {symbol}: {e}")
            return None