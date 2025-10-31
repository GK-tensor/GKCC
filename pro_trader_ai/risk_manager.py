# risk_manager.py - ENHANCED RISK MANAGER
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class RiskManager:
    def __init__(self, max_position_concentration: float = 0.2,
                 max_leverage: float = 1.0,
                 stop_loss: float = 0.08,
                 max_position_size: float = 0.1,
                 circuit_breaker_loss: float = 0.1,
                 sector_limits: Dict[str, float] = None):
        self.max_concentration = max_position_concentration
        self.max_leverage = max_leverage
        self.stop_loss = stop_loss
        self.max_position_size = max_position_size
        self.circuit_breaker_loss = circuit_breaker_loss
        self.sector_limits = sector_limits or {}
        self.daily_pnl = 0.0

    def validate_positions(self, positions: Dict[str, float],
                           current_prices: Dict[str, float],
                           sector_info: Dict[str, str] = None) -> Dict[str, float]:
        """Validate and adjust positions based on risk rules"""
        adjusted_positions = positions.copy()

        # Check if circuit breaker is triggered
        if self.daily_pnl <= -self.circuit_breaker_loss:
            logger.warning(f"Circuit breaker triggered! Daily PnL: {self.daily_pnl:.2%}")
            return {symbol: 0 for symbol in positions.keys()}

        # Check concentration limits
        total_exposure = sum(abs(pos) for pos in positions.values())
        for symbol, position in positions.items():
            position_value = abs(position) * current_prices.get(symbol, 1)
            concentration = position_value / total_exposure if total_exposure > 0 else 0

            # Check max position size
            if abs(position) > self.max_position_size:
                scale_factor = self.max_position_size / abs(position)
                adjusted_positions[symbol] = position * scale_factor
                logger.info(
                    f"Reduced {symbol} position due to size limit: {position:.4f} -> {adjusted_positions[symbol]:.4f}")

            # Check concentration limits
            elif concentration > self.max_concentration:
                scale_factor = self.max_concentration / concentration
                adjusted_positions[symbol] = position * scale_factor
                logger.info(
                    f"Reduced {symbol} position due to concentration limit: {position:.4f} -> {adjusted_positions[symbol]:.4f}")

        # Check sector limits if sector info is provided
        if sector_info and self.sector_limits:
            adjusted_positions = self._apply_sector_limits(adjusted_positions, current_prices, sector_info)

        # Check overall leverage
        total_exposure_adj = sum(abs(pos) for pos in adjusted_positions.values())
        if total_exposure_adj > self.max_leverage:
            scale_factor = self.max_leverage / total_exposure_adj
            adjusted_positions = {sym: pos * scale_factor
                                  for sym, pos in adjusted_positions.items()}
            logger.info(f"Reduced all positions due to leverage limit")

        return adjusted_positions

    def _apply_sector_limits(self, positions: Dict[str, float],
                             current_prices: Dict[str, float],
                             sector_info: Dict[str, str]) -> Dict[str, float]:
        """Apply sector-based position limits"""
        sector_exposure = {}
        adjusted_positions = positions.copy()

        # Calculate current sector exposures
        for symbol, position in positions.items():
            if symbol in sector_info and symbol in current_prices:
                sector = sector_info[symbol]
                exposure = abs(position) * current_prices[symbol]
                sector_exposure[sector] = sector_exposure.get(sector, 0) + exposure

        total_portfolio_value = sum(abs(pos) * current_prices.get(sym, 1)
                                    for sym, pos in positions.items())

        # Adjust positions that exceed sector limits
        for symbol, position in positions.items():
            if symbol in sector_info and symbol in current_prices:
                sector = sector_info[symbol]
                sector_limit = self.sector_limits.get(sector, 1.0)  # Default to no limit

                current_sector_exposure = sector_exposure.get(sector, 0)
                sector_percentage = current_sector_exposure / total_portfolio_value

                if sector_percentage > sector_limit:
                    # This position contributes to exceeding the sector limit
                    reduction_factor = sector_limit / sector_percentage
                    adjusted_positions[symbol] = position * reduction_factor
                    logger.info(
                        f"Reduced {symbol} position due to sector limit: {sector_percentage:.2%} > {sector_limit:.2%}")

        return adjusted_positions

    def update_daily_pnl(self, pnl_change: float):
        """Update daily PnL for circuit breaker checks"""
        self.daily_pnl += pnl_change

    def reset_daily_pnl(self):
        """Reset daily PnL at market open"""
        self.daily_pnl = 0.0

    def check_stop_loss(self, current_price: float, entry_price: float,
                        position_size: float) -> Tuple[bool, float]:
        """Check if stop loss is triggered"""
        if entry_price == 0:  # Avoid division by zero
            return False, 0.0

        price_change = (current_price - entry_price) / entry_price
        if position_size > 0 and price_change <= -self.stop_loss:
            return True, position_size  # Sell entire long position
        elif position_size < 0 and price_change >= self.stop_loss:
            return True, position_size  # Sell entire short position
        return False, 0.0