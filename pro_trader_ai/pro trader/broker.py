# broker.py - ROBUST BROKER INTERFACE WITH DEPENDENCY HANDLING
import abc
import logging
import time
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import requests
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

# Optional imports with fallbacks
try:
    import alpaca_trade_api as tradeapi
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logger.warning("alpaca-trade-api not available. Alpaca functionality disabled.")
except Exception as e:
    ALPACA_AVAILABLE = False
    logger.warning(f"Alpaca import failed: {e}. Alpaca functionality disabled.")

try:
    from alpha_vantage.timeseries import TimeSeries
    ALPHA_VANTAGE_AVAILABLE = True
except ImportError:
    ALPHA_VANTAGE_AVAILABLE = False
    logger.warning("Alpha Vantage not available. Alpha Vantage functionality disabled.")


class BrokerInterface(abc.ABC):
    """Abstract base class for broker interfaces"""

    @abc.abstractmethod
    def connect(self):
        """Connect to broker API"""
        pass

    @abc.abstractmethod
    def get_account_info(self):
        """Get account information"""
        pass

    @abc.abstractmethod
    def get_positions(self):
        """Get current positions"""
        pass

    @abc.abstractmethod
    def place_order(self, symbol: str, quantity: float,
                    order_type: str, side: str, **kwargs):
        """Place an order"""
        pass

    @abc.abstractmethod
    def cancel_order(self, order_id: str):
        """Cancel an order"""
        pass

    @abc.abstractmethod
    def get_order_status(self, order_id: str):
        """Get order status"""
        pass

    @abc.abstractmethod
    def get_market_data(self, symbol: str, **kwargs):
        """Get market data"""
        pass


class AlpacaBroker(BrokerInterface):
    """Alpaca broker implementation with robust error handling"""

    def __init__(self, api_key: str, secret_key: str, base_url: str, paper: bool = True):
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url
        self.paper = paper
        self.api = None
        self.connected = False

    def connect(self):
        """Connect to Alpaca API with robust error handling"""
        if not ALPACA_AVAILABLE:
            logger.error("Alpaca package not available. Cannot connect.")
            return False

        try:
            self.api = tradeapi.REST(
                self.api_key,
                self.secret_key,
                self.base_url,
                api_version='v2'
            )
            # Test connection
            self.api.get_account()
            self.connected = True
            logger.info("Connected to Alpaca API")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Alpaca API: {e}")
            self.connected = False
            return False

    def get_account_info(self):
        """Get account information with error handling"""
        if not self.connected:
            if not self.connect():
                return {}

        try:
            account = self.api.get_account()
            return {
                'equity': float(account.equity),
                'cash': float(account.cash),
                'buying_power': float(account.buying_power),
                'portfolio_value': float(account.portfolio_value),
                'status': account.status,
                'currency': account.currency
            }
        except Exception as e:
            logger.error(f"Failed to get account info: {e}")
            return {}

    def get_positions(self):
        """Get current positions with error handling"""
        if not self.connected:
            if not self.connect():
                return []

        try:
            positions = self.api.list_positions()
            positions_data = []

            for position in positions:
                positions_data.append({
                    'symbol': position.symbol,
                    'qty': float(position.qty),
                    'avg_entry_price': float(position.avg_entry_price),
                    'current_price': float(position.current_price),
                    'market_value': float(position.market_value),
                    'unrealized_pl': float(position.unrealized_pl),
                    'unrealized_plpc': float(position.unrealized_plpc),
                    'side': position.side
                })

            return positions_data
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def place_order(self, symbol: str, quantity: float,
                    order_type: str = 'market', side: str = 'buy', **kwargs):
        """Place an order with enhanced error handling and retry logic"""
        if not self.connected:
            if not self.connect():
                return None

        try:
            # Validate inputs
            if quantity <= 0:
                logger.error(f"Invalid quantity: {quantity}")
                return None

            if symbol is None or symbol.strip() == "":
                logger.error("Invalid symbol")
                return None

            # Prepare order parameters
            order_params = {
                'symbol': symbol.upper().strip(),
                'qty': quantity,
                'side': side.lower(),
                'type': order_type.lower(),
                'time_in_force': 'gtc'
            }

            # Validate order type
            valid_order_types = ['market', 'limit', 'stop', 'stop_limit', 'trailing_stop']
            if order_params['type'] not in valid_order_types:
                logger.error(f"Invalid order type: {order_params['type']}")
                return None

            # Validate side
            if order_params['side'] not in ['buy', 'sell']:
                logger.error(f"Invalid side: {order_params['side']}")
                return None

            # Add optional parameters
            optional_params = ['limit_price', 'stop_price', 'trail_price', 'trail_percent']
            for param in optional_params:
                if param in kwargs:
                    order_params[param] = kwargs[param]

            # Place order
            order = self.api.submit_order(**order_params)

            logger.info(f"Order placed: {order.id} - {side} {quantity} {symbol} @ {order_type}")

            return {
                'order_id': order.id,
                'status': order.status,
                'symbol': order.symbol,
                'qty': float(order.qty),
                'filled_qty': float(order.filled_qty),
                'side': order.side,
                'type': order.type,
                'submitted_at': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            # Check if it's a rate limiting error
            if "rate limit" in str(e).lower():
                logger.warning("Rate limit exceeded, waiting before retry")
                time.sleep(5)
            raise e

    def cancel_order(self, order_id: str):
        """Cancel an order"""
        if not self.connected:
            if not self.connect():
                return False

        try:
            self.api.cancel_order(order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def get_order_status(self, order_id: str):
        """Get order status"""
        if not self.connected:
            if not self.connect():
                return None

        try:
            order = self.api.get_order(order_id)
            return {
                'order_id': order.id,
                'status': order.status,
                'symbol': order.symbol,
                'qty': float(order.qty),
                'filled_qty': float(order.filled_qty),
                'filled_avg_price': float(order.filled_avg_price) if order.filled_avg_price else None,
                'side': order.side,
                'type': order.type,
                'submitted_at': order.submitted_at
            }
        except Exception as e:
            logger.error(f"Failed to get order status for {order_id}: {e}")
            return None

    def get_market_data(self, symbol: str, **kwargs):
        """Get market data"""
        if not self.connected:
            if not self.connect():
                return None

        try:
            # Get bars data
            timeframe = kwargs.get('timeframe', '1D')
            limit = kwargs.get('limit', 100)

            bars = self.api.get_bars(symbol, timeframe, limit=limit).df

            # Get quote data
            quote = self.api.get_last_quote(symbol)

            return {
                'bars': bars,
                'quote': {
                    'ask_price': float(quote.askprice),
                    'ask_size': int(quote.asksize),
                    'bid_price': float(quote.bidprice),
                    'bid_size': int(quote.bidsize),
                    'timestamp': quote.timestamp
                }
            }
        except Exception as e:
            logger.error(f"Failed to get market data for {symbol}: {e}")
            return None


class MockBroker(BrokerInterface):
    """Mock broker for testing and development when real brokers are unavailable"""

    def __init__(self):
        self.positions = {}
        self.orders = {}
        self.account_balance = 100000.0
        self.connected = True

    def connect(self):
        """Mock connection always succeeds"""
        self.connected = True
        logger.info("Connected to Mock Broker")
        return True

    def get_account_info(self):
        """Get mock account information"""
        return {
            'equity': self.account_balance,
            'cash': self.account_balance,
            'buying_power': self.account_balance * 2,
            'portfolio_value': self.account_balance,
            'status': 'ACTIVE',
            'currency': 'USD'
        }

    def get_positions(self):
        """Get mock positions"""
        return list(self.positions.values())

    def place_order(self, symbol: str, quantity: float,
                    order_type: str = 'market', side: str = 'buy', **kwargs):
        """Place mock order"""
        order_id = f"mock_order_{len(self.orders) + 1}"

        order = {
            'order_id': order_id,
            'status': 'filled',
            'symbol': symbol,
            'qty': quantity,
            'filled_qty': quantity,
            'side': side,
            'type': order_type,
            'submitted_at': datetime.now().isoformat()
        }

        self.orders[order_id] = order

        # Update positions
        if symbol not in self.positions:
            self.positions[symbol] = {
                'symbol': symbol,
                'qty': quantity if side == 'buy' else -quantity,
                'avg_entry_price': 100.0,  # Mock price
                'current_price': 100.0,
                'market_value': quantity * 100.0,
                'side': 'long' if side == 'buy' else 'short'
            }
        else:
            self.positions[symbol]['qty'] += quantity if side == 'buy' else -quantity

        logger.info(f"Mock order placed: {side} {quantity} {symbol}")
        return order

    def cancel_order(self, order_id: str):
        """Cancel mock order"""
        if order_id in self.orders:
            del self.orders[order_id]
            logger.info(f"Mock order cancelled: {order_id}")
            return True
        return False

    def get_order_status(self, order_id: str):
        """Get mock order status"""
        return self.orders.get(order_id)

    def get_market_data(self, symbol: str, **kwargs):
        """Get mock market data"""
        # Create mock price data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        prices = np.random.normal(100, 10, 100).cumsum()

        bars = pd.DataFrame({
            'open': prices,
            'high': prices * 1.02,
            'low': prices * 0.98,
            'close': prices,
            'volume': np.random.randint(1000000, 5000000, 100)
        }, index=dates)

        return {
            'bars': bars,
            'quote': {
                'ask_price': prices[-1] * 1.001,
                'ask_size': 1000,
                'bid_price': prices[-1] * 0.999,
                'bid_size': 1000,
                'timestamp': datetime.now()
            }
        }


class BrokerFactory:
    """Factory class for creating broker instances with fallbacks"""

    @staticmethod
    def create_broker(broker_type: str, config: Dict[str, Any]) -> BrokerInterface:
        """Create broker instance based on type with fallback to mock broker"""
        try:
            if broker_type == "alpaca" and ALPACA_AVAILABLE:
                return AlpacaBroker(
                    api_key=config.get('ALPACA_API_KEY', ''),
                    secret_key=config.get('ALPACA_SECRET_KEY', ''),
                    base_url=config.get('ALPACA_BASE_URL', ''),
                    paper=config.get('ALPACA_PAPER', True)
                )
            else:
                logger.warning(f"Broker type {broker_type} not available or not configured. Using mock broker.")
                return MockBroker()

        except Exception as e:
            logger.error(f"Failed to create {broker_type} broker: {e}. Using mock broker.")
            return MockBroker()