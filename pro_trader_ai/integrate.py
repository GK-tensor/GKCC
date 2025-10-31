# integrate.py - COMPREHENSIVE SYSTEM INTEGRATION
import logging
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional

from config import Config
from pipeline import EnhancedTradingPipeline
from model_monitor import ModelMonitor
from broker import BrokerFactory
from model_registry import ModelRegistry

# === GK: numpy-safe string conversion ===
import numpy as _np

def gk_safe_to_str(x):
    try:
        if isinstance(x, (_np.integer, _np.floating)):
            return str(x.item())
        return str(x)
    except Exception:
        try:
            return str(float(x))
        except Exception:
            return "<unrepr>"
# === End GK ===

# === GK: risk-aware position sizing ===
def gk_position_size(signal_strength: float, confidence: float, recent_vol: float = None, max_leverage: float = 1.0):
    """
    Map signal/confidence to position size using simple volatility targeting.
    recent_vol: daily return std (e.g., 0.02); if None, assume 2%
    """
    try:
        vol = 0.02 if (recent_vol is None or recent_vol <= 0) else float(recent_vol)
        # target risk per position ~ 1% of equity
        target_risk = 0.01
        # Size inversely with vol; cap by max_leverage
        base_size = min(max_leverage, target_risk / vol)
        size = float(signal_strength) * float(confidence) * base_size
        # Clamp
        size = max(-max_leverage, min(max_leverage, size))
        return size
    except Exception:
        return float(signal_strength) * float(confidence) * 0.5
# === End GK risk sizing ===

logger = logging.getLogger(__name__)

class EnhancedTradingSystem:
    """Complete integrated trading system with all components"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config if config is not None else Config()
        self.pipeline = EnhancedTradingPipeline(self.config)
        self.model_monitor = ModelMonitor(
            drift_threshold=self.config.MODEL_MONITORING["drift_threshold"],
            performance_threshold=self.config.MODEL_MONITORING["performance_alert_threshold"],
            retrain_interval=self.config.MODEL_MONITORING["retrain_interval"],
            registry_path=self.config.MODEL_REGISTRY_PATH
        )

        self.broker = None
        if self.config.LIVE_TRADING:
            self.broker = BrokerFactory.create_broker(
                self.config.BROKER,
                {
                    'ALPACA_API_KEY': self.config.ALPACA_API_KEY,
                    'ALPACA_SECRET_KEY': self.config.ALPACA_SECRET_KEY,
                    'ALPACA_BASE_URL': self.config.ALPACA_BASE_URL,
                    'ALPACA_PAPER': self.config.ALPACA_PAPER
                }
            )
            if self.broker:
                self.broker.connect()

        self.model_registry = ModelRegistry(self.config.MODEL_REGISTRY_PATH)
        self.current_positions = {}

        logger.info("Enhanced Trading System initialized")

    def run_full_backtest(self) -> Dict:
        """Run complete backtest on all symbols - SYNCHRONOUS version"""
        logger.info("Starting comprehensive backtest...")

        # Train models first
        self.pipeline.train_models()

        # Run portfolio backtest - CALL SYNC VERSION
        results = self.pipeline.run_portfolio_backtest()

        # Generate reports
        self.pipeline.generate_trading_report(results)
        self.pipeline.export_results_to_csv(results)

        logger.info("Backtest completed successfully")
        return results

    def _format_backtest_results(self, results: Dict) -> Dict:
        """Format backtest results for dashboard consumption"""
        if not results:
            return {}

        formatted = {
            'portfolio_stats': {},
            'portfolio_equity': {},
            'symbol_results': {}
        }

        # Extract portfolio-level metrics if available
        total_return = 0
        total_sharpe = 0
        count = 0

        for symbol, result in results.items():
            if 'metrics' in result:
                metrics = result['metrics']
                total_return += metrics.get('total_return', 0)
                total_sharpe += metrics.get('sharpe_ratio', 0)
                count += 1

                # Store individual symbol results
                formatted['symbol_results'][symbol] = {
                    'stats': metrics,
                    'equity_curve': result.get('results_df', {}).get('equity_net', {})
                }

        # Calculate portfolio averages
        if count > 0:
            formatted['portfolio_stats'] = {
                'total_return': total_return / count,
                'sharpe_ratio': total_sharpe / count,
                'max_drawdown': 0.0,  # You'll need to calculate this
                'win_rate': 0.0,  # You'll need to calculate this
                'number_of_trades': 0  # You'll need to calculate this
            }

        return formatted

    def run_live_trading(self) -> None:
        """Run live trading loop - DISABLED FOR NOW"""
        if not self.config.LIVE_TRADING:
            logger.error("Live trading is disabled in configuration")
            return

        logger.info("Live trading is currently disabled. Enable it in config when you have API keys.")
        return

    def execute_trades(self, signals: Dict) -> None:
        """Execute trades based on signals - DISABLED FOR NOW"""
        logger.info("Trade execution is currently disabled. Enable live trading in config when ready.")
        return

    def update_positions(self) -> None:
        """Update current positions from broker - DISABLED FOR NOW"""
        logger.info("Position updating is currently disabled.")
        return

    def monitor_models(self) -> None:
        """Monitor model performance and retrain if needed - DISABLED FOR NOW"""
        logger.info("Model monitoring is currently disabled.")
        return

    def retrain_meta_model(self, pipeline, model_id: str) -> bool:
        """Retrain meta model"""
        try:
            pipeline._train_meta_model(pipeline.cfg.SYMBOLS)
            return True
        except Exception as e:
            logger.error(f"Failed to retrain meta model: {e}")
            return False

    def retrain_lstm_model(self, pipeline, model_id: str) -> bool:
        """Retrain LSTM model for specific symbol"""
        try:
            symbol = model_id.replace('lstm_', '')
            pipeline._train_lstm_models([symbol])
            return True
        except Exception as e:
            logger.error(f"Failed to retrain LSTM model for {symbol}: {e}")
            return False

    def calculate_position_size(self, symbol: str, signal: Dict) -> float:
        """Calculate position size based on risk management rules"""
        # Use a fixed portfolio value for backtesting
        portfolio_value = 100000.0  # Default for backtesting

        # Get current volatility from pipeline data
        df = self.pipeline.load_and_preprocess_data(symbol, live=False)
        if df is not None and not df.empty and 'vol_20' in df.columns:
            volatility = df['vol_20'].iloc[-1]
        else:
            volatility = 0.02  # Default volatility

        # Calculate position size using Kelly criterion with constraints
        position_fraction = min(
            signal['confidence'] * 0.1,  # Max 10% of portfolio per trade
            self.config.MAX_POSITION_SIZE,
            self.config.RISK_PER_TRADE / max(volatility, 0.01)
        )

        position_value = portfolio_value * position_fraction

        # Get current price for share calculation
        current_price = df['close'].iloc[-1] if df is not None and not df.empty else 1.0

        return round(position_value / current_price)