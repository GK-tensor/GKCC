# config.py - ENHANCED CONFIGURATION WITH VALIDATION
import json
import os
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Any, Tuple
import dotenv
from enum import Enum
import logging

# Load environment variables
dotenv.load_dotenv();
dotenv.load_dotenv('API.env', override=False)

logger = logging.getLogger(__name__)


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


@dataclass
class Config:
    # Environment
    ENV: Environment = Environment.DEVELOPMENT

    # API Keys with fallbacks
    ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
    ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
    ALPACA_PAPER: bool = True
    ALPACA_BASE_URL: str = field(init=False)

    ALPHA_VANTAGE_API_KEY: str = os.getenv("ALPHA_VANTAGE_API_KEY", "")
    POLYGON_API_KEY: str = os.getenv("POLYGON_API_KEY", "")
    FINNHUB_API_KEY: str = os.getenv("FINNHUB_API_KEY", "")

    # Broker configuration
    BROKER: str = "alpaca"
    BROKER_FALLBACKS: List[str] = field(default_factory=lambda: ["alpaca", "interactive_brokers", "tradier"])

    # Data
    SYMBOLS: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"])
    PERIOD: str = "2y"
    INTERVAL: str = "1d"
    DATA_SOURCES: List[str] = field(default_factory=lambda: ["yfinance", "alpha_vantage", "polygon", "alpaca"])
    LIVE_DATA_REFRESH: int = 300
    MAX_DATA_RETRIES: int = 3
    DATA_RETRY_DELAY: int = 2

    # Feature Engineering
    USE_TA: bool = True
    USE_NLP: bool = True
    USE_LSTM: bool = True
    USE_META: bool = True
    USE_MACRO: bool = True

    # NLP
    FINBERT_MODEL: str = "ProsusAI/finbert"
    NLP_MAX_TXT: int = 512
    NLP_LOOKBACK_DAYS: int = 30
    NEWS_SOURCES: List[str] = field(default_factory=lambda: ["Alpha Vantage", "Yahoo Finance"])
    NLP_FALLBACK_SOURCES: List[str] = field(default_factory=lambda: ["Yahoo Finance", "Manual Input"])

    # Technical Analysis
    SMA_FAST: int = 5
    SMA_SLOW: int = 20
    RSI_PERIOD: int = 14
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9
    BB_PERIOD: int = 20
    BB_STD: float = 2.0
    TARGET_HORIZON = 5
    # LSTM
    LSTM_LOOKBACK: int = 60
    LSTM_PRED_HORIZON: int = 5
    LSTM_HIDDEN: int = 64
    LSTM_LAYERS: int = 2
    LSTM_DROPOUT: float = 0.2
    LSTM_EPOCHS: int = 15
    LSTM_LR: float = 0.001
    LSTM_BATCH: int = 32
    LSTM_SEQ_LEN: int = 30

    # Meta Model
    N_SPLITS: int = 5
    TEST_SIZE_MIN: int = 100
    META_MODEL_TYPE: str = "xgb"
    META_MODEL_FALLBACKS: List[str] = field(default_factory=lambda: ["lgbm", "xgb", "catboost", "rf"])

    # Risk Management
    FEE_BPS: float = 3.0
    SLIPPAGE_BPS: float = 5.0
    STOP_LOSS: float = 0.05
    TRAILING_STOP: float = 0.05
    TAKE_PROFIT: float = 0.10
    VOL_TARGET: float = 0.18
    POS_MAX: float = 0.25
    POS_MIN: float = -0.25
    RISK_PER_TRADE: float = 0.02
    MAX_DAILY_LOSS: float = 0.03
    MAX_POSITION_CONCENTRATION: float = 0.2
    MAX_POSITION_SIZE: float = 0.25
    CIRCUIT_BREAKER_LOSS: float = 0.1
    MAX_LEVERAGE: float = 1.0

    # Signal Thresholds
    META_PROBA_BUY: float = 0.52
    META_PROBA_SELL: float = 0.48
    SIGNAL_CONFIRMATION_BARS: int = 2

    # Execution
    OUTDIR: str = "out_pro_trader"
    CACHE_DIR: str = "cache"
    MAX_RETRIES: int = 3
    RETRY_DELAY: int = 2
    LIVE_TRADING: bool = False  # DISABLED FOR NOW

    # Portfolio
    CORRELATION_THRESHOLD: float = 0.7
    REBALANCE_FREQUENCY: str = "W"
    MIN_CORRELATION_DIVERSIFICATION: float = -0.3
    SECTOR_LIMITS: Dict[str, float] = field(default_factory=lambda: {
        "technology": 0.4,
        "healthcare": 0.2,
        "financial": 0.2,
        "consumer": 0.15,
        "energy": 0.1
    })

    # Macro Economic Data
    MACRO_INDICATORS: List[str] = field(default_factory=lambda: ["VIX", "T10Y2Y", "DGS10", "DFF"])
    MACRO_LOOKBACK: int = 90
    MACRO_FALLBACK_INDICATORS: List[str] = field(default_factory=lambda: ["VIX", "DGS10"])

    # Performance Monitoring
    PERFORMANCE_METRICS: List[str] = field(
        default_factory=lambda: ["sharpe", "sortino", "calmar", "omega", "max_drawdown"])
    BENCHMARK: str = "SPY"
    BENCHMARK_FALLBACKS: List[str] = field(default_factory=lambda: ["SPY", "VTI", "QQQ"])

    # Monitoring and Alerting
    ALERT_EMAIL: Optional[str] = os.getenv("ALERT_EMAIL", None)
    SLACK_WEBHOOK: Optional[str] = os.getenv("SLACK_WEBHOOK", None)
    PERFORMANCE_DASHBOARD_PORT: int = 8050

    # Model Registry
    MODEL_REGISTRY_PATH: str = "model_registry"
    EXPERIMENT_TRACKING: bool = True

    # New: Data Quality Settings
    DATA_QUALITY_THRESHOLDS: Dict[str, float] = field(default_factory=lambda: {
        "max_null_pct": 0.1,
        "min_data_points": 100,
        "max_zero_volume_pct": 0.3,
        "max_price_change": 0.5
    })

    # New: Model Monitoring
    MODEL_MONITORING: Dict[str, Any] = field(default_factory=lambda: {
        "drift_threshold": 0.15,
        "retrain_interval": 30,
        "performance_alert_threshold": 0.2
    })

    def __post_init__(self):
        # Set Alpaca URL based on environment
        if self.ENV == Environment.PRODUCTION:
            self.ALPACA_BASE_URL = "https://api.alpaca.markets"
            # Production-specific settings
            self.LIVE_TRADING = False  # Keep disabled even in production for now
            self.ALPACA_PAPER = False
            self.MAX_RETRIES = 5
            self.DATA_QUALITY_THRESHOLDS["max_null_pct"] = 0.05
            self.MODEL_MONITORING["performance_alert_threshold"] = 0.15
            self.SLIPPAGE_BPS = 2.0  # Higher slippage in production

        elif self.ENV == Environment.STAGING:
            self.ALPACA_BASE_URL = "https://paper-api.alpaca.markets"
            # Staging-specific settings
            self.LIVE_TRADING = False  # Keep disabled
            self.ALPACA_PAPER = True
            self.MAX_RETRIES = 3
            self.DATA_QUALITY_THRESHOLDS["max_null_pct"] = 0.08
            self.SLIPPAGE_BPS = 1.5

        else:  # DEVELOPMENT
            self.ALPACA_BASE_URL = "https://paper-api.alpaca.markets"
            # Development-specific settings
            self.LIVE_TRADING = False  # Keep disabled
            self.ALPACA_PAPER = True
            self.MAX_RETRIES = 2
            self.DATA_QUALITY_THRESHOLDS["max_null_pct"] = 0.1
            self.SLIPPAGE_BPS = 1.0
            self.SYMBOLS = ["AAPL", "MSFT"]  # Fewer symbols for faster development

        # Create output directories
        os.makedirs(self.OUTDIR, exist_ok=True)
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        os.makedirs(self.MODEL_REGISTRY_PATH, exist_ok=True)

        # Load environment variables for API keys if not already set
        if not self.ALPACA_API_KEY:
            self.ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
        if not self.ALPACA_SECRET_KEY:
            self.ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
        if not self.ALPHA_VANTAGE_API_KEY:
            self.ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")
        if not self.FINNHUB_API_KEY:
            self.FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")

    def to_dict(self):
        return asdict(self)

    def save(self, filepath: str):
        """Save configuration to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str):
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        config = cls()
        for key, value in data.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config

    def validate(self):
        """Validate configuration parameters with fallbacks"""
        if not all(isinstance(symbol, str) for symbol in self.SYMBOLS):
            raise ValueError("All symbols must be strings")

        if self.POS_MAX < 0 or self.POS_MIN > 0:
            raise ValueError("POS_MAX should be positive, POS_MIN should be negative")

        if self.RISK_PER_TRADE <= 0 or self.RISK_PER_TRADE > 0.1:
            raise ValueError("RISK_PER_TRADE should be between 0 and 0.1")

        if sum(self.SECTOR_LIMITS.values()) > 1.0:
            raise ValueError("Sector limits sum to more than 100%")

        # Validate data sources
        valid_sources = ["yfinance", "alpaca", "polygon", "alpha_vantage", "finnhub"]
        for source in self.DATA_SOURCES:
            if source not in valid_sources:
                raise ValueError(f"Invalid data source: {source}")

        # Validate API keys for live trading
        if self.LIVE_TRADING:
            if self.BROKER == "alpaca" and (not self.ALPACA_API_KEY or not self.ALPACA_SECRET_KEY):
                raise ValueError("Alpaca API keys required for live trading")

        return True

    def get_environment_config(self) -> Dict[str, Any]:
        """Get environment-specific configuration"""
        env_config = {
            Environment.DEVELOPMENT: {
                "LOG_LEVEL": "DEBUG",
                "DEBUG": True,
                "MODEL_CACHING": False
            },
            Environment.STAGING: {
                "LOG_LEVEL": "INFO",
                "DEBUG": False,
                "MODEL_CACHING": True
            },
            Environment.PRODUCTION: {
                "LOG_LEVEL": "WARNING",
                "DEBUG": False,
                "MODEL_CACHING": True
            }
        }
        return env_config.get(self.ENV, {})