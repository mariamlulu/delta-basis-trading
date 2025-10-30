"""
Binance exchange connector implementation.

This module provides a concrete implementation of the ExchangeConnector
for the Binance cryptocurrency exchange, supporting both spot and
perpetual futures markets.
"""

import ccxt
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime
import time
import logging

from data.exchange_connector import ExchangeConnector


class BinanceConnector(ExchangeConnector):
    """
    Binance exchange connector for fetching market data.
    
    This class implements the ExchangeConnector interface specifically
    for Binance, handling both spot and perpetual futures markets.
    """
    
    def __init__(self, api_key: Optional[str] = None, api_secret: Optional[str] = None, 
                 sandbox: bool = False):
        """
        Initialize Binance connector.
        
        Args:
            api_key: Binance API key (optional for public data)
            api_secret: Binance API secret (optional for public data)
            sandbox: Whether to use sandbox/testnet environment
        """
        super().__init__('binance', rate_limit=1200)  # 1200 requests per minute
        
        self.api_key = api_key
        self.api_secret = api_secret
        self.sandbox = sandbox
        self._spot_exchange = None
        self._futures_exchange = None
        
    def connect(self) -> bool:
        """
        Establish connection to Binance API.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Initialize spot exchange
            self._spot_exchange = ccxt.binance({
                'apiKey': self.api_key,
                'secret': self.api_secret,
                'sandbox': self.sandbox,
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'spot'
                }
            })
            
            # Initialize futures exchange
            self._futures_exchange = ccxt.binance({
                'apiKey': self.api_key,
                'secret': self.api_secret,
                'sandbox': self.sandbox,
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'future'
                }
            })
            
            # Test connections
            self._spot_exchange.load_markets()
            self._futures_exchange.load_markets()
            
            self.logger.info("Successfully connected to Binance API")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect to Binance: {e}")
            return False
    
    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int = 1000) -> pd.DataFrame:
        """
        Fetch OHLCV data from Binance.
        
        Args:
            symbol: Trading symbol (e.g., 'BTC/USDT')
            timeframe: Timeframe for the data (e.g., '1h')
            since: Start timestamp in milliseconds
            limit: Maximum number of candles to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Determine which exchange to use based on symbol
            if symbol.endswith('USDT'):
                # Check if it's a perpetual futures symbol
                if any(perp_suffix in symbol for perp_suffix in ['/USDT:USDT', 'USDT-PERP']):
                    exchange = self._futures_exchange
                else:
                    exchange = self._spot_exchange
            else:
                exchange = self._spot_exchange
            
            if not exchange:
                self.connect()
                exchange = self._spot_exchange if 'PERP' not in symbol else self._futures_exchange
            
            # Fetch OHLCV data
            ohlcv_data = exchange.fetch_ohlcv(symbol, timeframe, since, limit)
            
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
        Fetch funding rate data from Binance futures.
        
        Args:
            symbol: Perpetual futures symbol
            since: Start timestamp in milliseconds
            limit: Maximum number of records to fetch
            
        Returns:
            DataFrame with funding rate data
        """
        try:
            if not self._futures_exchange:
                self.connect()
            
            # Binance uses a different method for funding rates
            funding_data = self._futures_exchange.fetch_funding_rate_history(symbol, since, limit)
            
            if not funding_data:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(funding_data)
            
            # Standardize column names
            if 'timestamp' in df.columns:
                df = df.rename(columns={'timestamp': 'funding_time'})
            if 'fundingRate' in df.columns:
                df = df.rename(columns={'fundingRate': 'funding_rate'})
            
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
        Get Binance spot symbol format.
        
        Args:
            base_symbol: Base symbol (e.g., 'BTC/USDT')
            
        Returns:
            Binance spot symbol format
        """
        # Binance spot symbols are typically in format 'BTC/USDT'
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
        Get Binance perpetual futures symbol format.
        
        Args:
            base_symbol: Base symbol (e.g., 'BTC/USDT')
            
        Returns:
            Binance perpetual futures symbol format
        """
        # Binance perpetual futures symbols are in format 'BTC/USDT:USDT'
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
            market_type: 'spot' or 'future'
            
        Returns:
            List of available symbols
        """
        try:
            if market_type == 'spot':
                if not self._spot_exchange:
                    self.connect()
                markets = self._spot_exchange.load_markets()
            else:
                if not self._futures_exchange:
                    self.connect()
                markets = self._futures_exchange.load_markets()
            
            # Filter for USDT pairs
            usdt_symbols = [symbol for symbol in markets.keys() if 'USDT' in symbol]
            
            return sorted(usdt_symbols)
            
        except Exception as e:
            self.logger.error(f"Error getting available symbols: {e}")
            return []
    
    def get_market_info(self, symbol: str, market_type: str = 'spot') -> Optional[Dict]:
        """
        Get detailed market information for a symbol.
        
        Args:
            symbol: Symbol to get info for
            market_type: 'spot' or 'future'
            
        Returns:
            Dictionary with market information
        """
        try:
            if market_type == 'spot':
                exchange = self._spot_exchange
            else:
                exchange = self._futures_exchange
            
            if not exchange:
                self.connect()
                exchange = self._spot_exchange if market_type == 'spot' else self._futures_exchange
            
            markets = exchange.load_markets()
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
    
    def fetch_ticker(self, symbol: str, market_type: str = 'spot') -> Optional[Dict]:
        """
        Fetch current ticker information for a symbol.
        
        Args:
            symbol: Symbol to fetch ticker for
            market_type: 'spot' or 'future'
            
        Returns:
            Dictionary with ticker information
        """
        try:
            if market_type == 'spot':
                exchange = self._spot_exchange
            else:
                exchange = self._futures_exchange
            
            if not exchange:
                self.connect()
                exchange = self._spot_exchange if market_type == 'spot' else self._futures_exchange
            
            ticker = exchange.fetch_ticker(symbol)
            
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
        Validate that the connection to Binance is working.
        
        Returns:
            True if connection is valid, False otherwise
        """
        try:
            # Test spot connection
            if self._spot_exchange:
                spot_ticker = self._spot_exchange.fetch_ticker('BTC/USDT')
                if not spot_ticker:
                    return False
            
            # Test futures connection
            if self._futures_exchange:
                futures_ticker = self._futures_exchange.fetch_ticker('BTC/USDT:USDT')
                if not futures_ticker:
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Connection validation failed: {e}")
            return False
    
    def get_server_time(self) -> Optional[int]:
        """
        Get Binance server time.
        
        Returns:
            Server timestamp in milliseconds
        """
        try:
            if not self._spot_exchange:
                self.connect()
            
            # Binance provides server time through a specific method
            server_time = self._spot_exchange.fetch_time()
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
                'name': 'Binance',
                'id': 'binance',
                'spot_available': self._spot_exchange is not None,
                'futures_available': self._futures_exchange is not None,
                'rate_limit': self.rate_limit,
                'sandbox': self.sandbox
            }
            
            if self._spot_exchange:
                spot_markets = self._spot_exchange.load_markets()
                info['spot_markets_count'] = len(spot_markets)
            
            if self._futures_exchange:
                futures_markets = self._futures_exchange.load_markets()
                info['futures_markets_count'] = len(futures_markets)
            
            return info
            
        except Exception as e:
            self.logger.error(f"Error getting exchange info: {e}")
            return {'name': 'Binance', 'error': str(e)}