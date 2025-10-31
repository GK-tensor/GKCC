# core.py - CORE COMPONENTS TO BREAK CIRCULAR IMPORTS
import logging
from typing import Dict, List, Optional, Any
from config import Config

logger = logging.getLogger(__name__)


class TradingCore:
    """Core trading functionality to break circular imports"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config if config is not None else Config()

    def calculate_position_size(self, symbol: str, signal: Dict) -> float:
        """Calculate position size based on risk management rules"""
        # Use a fixed portfolio value for backtesting
        portfolio_value = 100000.0  # Default for backtesting

        # Simplified position sizing
        position_fraction = min(
            signal.get('confidence', 0.5) * 0.1,  # Max 10% of portfolio per trade
            self.config.MAX_POSITION_SIZE,
            self.config.RISK_PER_TRADE / 0.02  # Default volatility
        )

        return position_fraction * portfolio_value