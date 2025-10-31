# data.py - FIXED VERSION (remove async/await)
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
import yfinance as yf
import random
import os, pickle
CACHE_DIR = os.getenv("CACHE_DIR", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
def _cache_get(key):
    path = os.path.join(CACHE_DIR, f"{key}.pkl")
    try:
        if os.path.exists(path):
            with open(path, "rb") as fh:
                return pickle.load(fh)
    except Exception:
        pass
    return None

def _cache_set(key, value):
    path = os.path.join(CACHE_DIR, f"{key}.pkl")
    try:
        with open(path, "wb") as fh:
            pickle.dump(value, fh)
    except Exception:
        pass

import requests
from datetime import datetime, timedelta
import time
import cachetools
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import warnings

# Optional imports with fallbacks
try:
    from alpha_vantage.timeseries import TimeSeries
    ALPHA_VANTAGE_AVAILABLE = True
except ImportError:
    ALPHA_VANTAGE_AVAILABLE = False
    logging.warning("Alpha Vantage not available.")

try:
    import finnhub
    FINNHUB_AVAILABLE = True
except ImportError:
    FINNHUB_AVAILABLE = False
    logging.warning("Finnhub not available.")

try:
    import yfinance
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    logging.warning("yfinance not available.")

try:
    from pandas_market_calendars import get_calendar
    MARKET_CALENDARS_AVAILABLE = True
except ImportError:
    MARKET_CALENDARS_AVAILABLE = False
    logging.warning("pandas-market-calendars not available.")

try:
    import alpaca_trade_api as tradeapi
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logging.warning("alpaca-trade-api not available.")

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# Cache for expensive data operations
data_cache = cachetools.TTLCache(maxsize=100, ttl=3600)


@dataclass
class DataLoader:
    period: str = "2y"
    interval: str = "1d"
    data_source: str = "yfinance"
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    alpha_vantage_key: Optional[str] = None
    finnhub_key: Optional[str] = None
    timeout: int = 30
    max_retries: int = 3

    def __post_init__(self):
        self.session = requests.Session()
        self.session.timeout = self.timeout
        self._initialize_clients()

    def _initialize_clients(self):
        """Initialize API clients"""
        if self.data_source == "polygon" and self.api_key:
            self.session.params = {"apiKey": self.api_key}

        self.av_client = None
        if ALPHA_VANTAGE_AVAILABLE and self.alpha_vantage_key:
            try:
                self.av_client = TimeSeries(key=self.alpha_vantage_key, output_format='pandas')
            except:
                self.av_client = None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def load_prices(self, symbol: str, live: bool = False) -> pd.DataFrame:
        """SYNCHRONOUS version - no async/await"""
        cache_key = f"prices_{symbol}_{self.period}_{self.interval}_{live}"

        if cache_key in data_cache:
            return data_cache[cache_key].copy()

        df = None

        # Try Yahoo Finance first (most reliable)
        try:
            df = self._load_yfinance(symbol, live)
            if not df.empty:
                logger.info(f"Successfully loaded {symbol} from Yahoo Finance: {len(df)} rows")
        except Exception as e:
            logger.warning(f"Yahoo Finance failed for {symbol}: {e}")
            df = None

        # If we have less than 50 rows, try to get more data
        if df is not None and len(df) < 50 and not live:
            try:
                logger.warning(f"Insufficient data for {symbol} ({len(df)} rows), trying longer period")
                # Try loading with a longer period
                ticker = yf.Ticker(symbol)
                extended_df = ticker.history(period="1y", interval=self.interval)
                if not extended_df.empty and len(extended_df) > len(df):
                    df = extended_df
                    logger.info(f"Extended data for {symbol}: {len(df)} rows")
            except Exception as e:
                logger.warning(f"Failed to extend data for {symbol}: {e}")

        # Validate and process
        if df is not None and not df.empty:
            df = self._validate_dates(df)
            df = self._normalize_dataframe(df)
            df = self.validate(df)
            data_cache[cache_key] = df.copy()

        return df if df is not None else pd.DataFrame()
    def _load_from_primary_source(self, symbol: str, live: bool) -> pd.DataFrame:
        if self.data_source == "yfinance":
            return self._load_yfinance(symbol, live)
        elif self.data_source == "alpha_vantage" and self.av_client:
            return self._load_alpha_vantage(symbol, live)
        else:
            return self._load_yfinance(symbol, live)  # Fallback

    def _load_yfinance(self, symbol: str, live: bool = False) -> pd.DataFrame:
        try:
            ticker = yf.Ticker(symbol)

            if live:
                df = ticker.history(period="1mo", interval=self.interval)
            else:
                df = ticker.history(period=self.period, interval=self.interval)

            # FIX: Remove timezone immediately after loading
            if not df.empty and hasattr(df.index, 'tz') and df.index.tz is not None:
                df.index = df.index.tz_convert(None)  # Remove timezone

            return df if not df.empty else pd.DataFrame()

        except Exception as e:
            logger.error(f"Yahoo Finance failed for {symbol}: {e}")
            return pd.DataFrame()

    def _load_alpha_vantage(self, symbol: str, live: bool = False) -> pd.DataFrame:
        """Load from Alpha Vantage"""
        if not ALPHA_VANTAGE_AVAILABLE or not self.av_client:
            return pd.DataFrame()
        try:
            if live:
                data, _ = self.av_client.get_intraday(symbol=symbol, interval=self.interval, outputsize='compact')
            else:
                if self.interval in ['1d', '1W', '1M']:
                    data, _ = self.av_client.get_daily_adjusted(symbol=symbol, outputsize='full')
                else:
                    data, _ = self.av_client.get_intraday(symbol=symbol, interval=self.interval, outputsize='full')
            return data if not data.empty else pd.DataFrame()
        except Exception as e:
            logger.error(f"Alpha Vantage failed: {e}")
            return pd.DataFrame()

    def validate_data_quality(self, df: pd.DataFrame, symbol: str) -> Dict[str, any]:
        """Comprehensive data quality validation"""
        if df.empty:
            return {"is_acceptable": False, "reason": "empty_dataframe"}

        quality_report = {
            "symbol": symbol,
            "total_rows": len(df),
            "null_count": df.isnull().sum().sum(),
            "null_pct": df.isnull().sum().sum() / (len(df) * len(df.columns)) if len(df) > 0 else 1.0,
            "zero_volume_count": (df.get('volume', pd.Series([0])) == 0).sum(),
            "zero_volume_pct": (df.get('volume', pd.Series([0])) == 0).mean(),
            "extreme_moves": self._detect_extreme_moves(df),
            "data_gaps": self._detect_data_gaps(df),
            "is_acceptable": True,
            "issues": []
        }

        # Check quality thresholds
        if quality_report["null_pct"] > 0.1:  # More than 10% null values
            quality_report["is_acceptable"] = False
            quality_report["issues"].append("high_null_percentage")

        if quality_report["zero_volume_pct"] > 0.3:  # More than 30% zero volume
            quality_report["is_acceptable"] = False
            quality_report["issues"].append("high_zero_volume")

        if len(df) < 50:  # Insufficient data points
            quality_report["is_acceptable"] = False
            quality_report["issues"].append("insufficient_data")

        if quality_report["extreme_moves"] > 5:  # More than 5 extreme moves
            quality_report["is_acceptable"] = False
            quality_report["issues"].append("excessive_extreme_moves")

        return quality_report

    def _validate_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean date index to ensure proper time series with timezone handling"""
        if df.empty:
            return df

        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception as e:
                logger.error(f"Could not convert index to datetime: {e}")
                return pd.DataFrame()

        # Handle timezone comparison properly
        current_date = pd.Timestamp.now().normalize()

        # If dataframe index has timezone, make current_date timezone-aware too
        if df.index.tz is not None:
            # Convert current_date to the same timezone as the dataframe
            current_date = current_date.tz_localize('UTC').tz_convert(df.index.tz)
        else:
            # If dataframe has no timezone, remove timezone from current_date if it has one
            current_date = current_date.tz_localize(None) if current_date.tz is not None else current_date

        # Remove future dates
        future_mask = df.index > current_date
        if future_mask.any():
            logger.warning(f"Removing {future_mask.sum()} future dates from data")
            df = df[~future_mask]

        # Remove duplicates
        if df.index.duplicated().any():
            logger.warning(f"Removing {df.index.duplicated().sum()} duplicate dates")
            df = df[~df.index.duplicated(keep='first')]

        # Sort index
        df = df.sort_index()

        return df
    def _detect_extreme_moves(self, df: pd.DataFrame, threshold: float = 0.1) -> int:
        """Detect extreme price movements"""
        if df.empty or 'close' not in df.columns:
            return 0

        returns = df['close'].pct_change().abs()
        extreme_moves = (returns > threshold).sum()
        return extreme_moves

    def _detect_data_gaps(self, df: pd.DataFrame) -> int:
        """Detect gaps in data timeline"""
        if df.empty or not isinstance(df.index, pd.DatetimeIndex):
            return 0

        time_diff = df.index.to_series().diff()
        if len(time_diff) < 2:
            return 0

        avg_interval = time_diff.mean()
        gaps = (time_diff > avg_interval * 2).sum()
        return gaps

    @staticmethod
    def validate(df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean price data - SIMPLIFIED VERSION"""
        if df.empty:
            return df

        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception as e:
                logger.error(f"Could not convert index to datetime: {e}")
                return pd.DataFrame()

        required = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            logger.warning(f"Missing OHLCV columns: {missing}")
            # Create missing columns with NaN values
            for col in missing:
                df[col] = np.nan

        # Remove duplicates
        if df.index.duplicated().any():
            df = df[~df.index.duplicated(keep='first')]

        # SIMPLIFIED: Remove complex market calendar logic
        # Just do basic forward fill for missing values
        try:
            # Forward fill OHLC values but not volume
            ohlc_cols = ['open', 'high', 'low', 'close']
            for col in ohlc_cols:
                if col in df.columns:
                    df[col] = df[col].ffill()

            # For volume, fill with 0 instead of forward fill
            if 'volume' in df.columns:
                df['volume'] = df['volume'].fillna(0)
        except Exception as e:
            logger.warning(f"Data filling failed: {e}")
            # Simple forward fill for fallback
            df = df.ffill().fillna(0)

        # Validate data quality
        if (df['volume'] < 0).any():
            logger.warning("Negative volume detected, taking absolute values")
            df['volume'] = df['volume'].abs()

        if (df['close'] <= 0).any():
            logger.warning("Zero or negative close prices detected")
            # Replace with previous close
            df['close'] = df['close'].replace(0, np.nan).ffill()
            df['open'] = df['open'].replace(0, np.nan).ffill()
            df['high'] = df['high'].replace(0, np.nan).ffill()
            df['low'] = df['low'].replace(0, np.nan).ffill()

        return df.sort_index()

    @staticmethod
    def _check_data_quality(df: pd.DataFrame) -> pd.DataFrame:
        """Perform basic data quality checks - SIMPLIFIED"""
        # Check for extreme price movements (>50% in one day)
        if 'close' in df.columns:
            daily_returns = df['close'].pct_change().abs()
            extreme_moves = daily_returns > 0.5
            if extreme_moves.any():
                logger.warning(f"Found {extreme_moves.sum()} extreme price movements (>50%)")

        # Check for zero volume on non-zero price changes
        if 'volume' in df.columns and 'close' in df.columns:
            zero_volume = (df['volume'] == 0) & (df['close'].pct_change().abs() > 0.001)
            if zero_volume.any():
                logger.warning(f"Found {zero_volume.sum()} cases with zero volume but price change")

        return df

    def _normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize DataFrame to standard format"""
        if df.empty:
            return df

        # Ensure standard column names
        column_mapping = {
            'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume',
            'Adj Close': 'adj_close', 'Dividends': 'dividends', 'Stock Splits': 'splits'
        }

        df = df.rename(columns=column_mapping)

        # Ensure we have required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan

        return df

    def load_macro_data(self, indicators: List[str], lookback_days: int = 90) -> pd.DataFrame:
        """Load macroeconomic data"""
        macro_data = {}

        for indicator in indicators:
            try:
                if indicator == "VIX" and YFINANCE_AVAILABLE:
                    vix = yf.Ticker("^VIX")
                    data = vix.history(period=f"{lookback_days}d")
                    if not data.empty:
                        data.columns = [c.lower() for c in data.columns]
                        macro_data["VIX"] = data['close']

                elif indicator.startswith("DGS"):
                    # Treasury yield data from FRED (simplified)
                    # In production, you would use the FRED API
                    pass

            except Exception as e:
                logger.warning(f"Failed to load macro indicator {indicator}: {e}")
                continue

        if macro_data:
            return pd.DataFrame(macro_data)
        return pd.DataFrame()

    def load_news(self, symbol: str, lookback_days: int = 30) -> pd.DataFrame:
        """Load news data for a symbol with better fallback handling."""
        try:
            # Try multiple data sources
            news_data = []

            # Try Alpha Vantage first if available
            if hasattr(self, 'av_client') and self.av_client:
                try:
                    av_news = self._load_alpha_vantage_news(symbol, lookback_days)
                    if not av_news.empty:
                        news_data.extend(av_news.to_dict('records'))
                except Exception as e:
                    logger.debug(f"Alpha Vantage news failed: {e}")

            # Try Yahoo Finance as fallback
            if not news_data:
                try:
                    yf_news = self._load_yfinance_news(symbol, lookback_days)
                    if not yf_news.empty:
                        news_data.extend(yf_news.to_dict('records'))
                except Exception as e:
                    logger.debug(f"Yahoo Finance news failed: {e}")

            # If still no news, create minimal mock data
            if not news_data:
                logger.info(f"No news found for {symbol}, creating mock data")
                news_data = self._create_mock_news(symbol, lookback_days)

            # Convert to DataFrame and filter by date
            df = pd.DataFrame(news_data)
            if not df.empty and 'publishedAt' in df.columns:
                # Ensure publishedAt is datetime
                df['publishedAt'] = pd.to_datetime(df['publishedAt'], errors='coerce')
                # Filter by lookback period
                cutoff_date = datetime.now() - timedelta(days=lookback_days)
                df = df[df['publishedAt'] >= cutoff_date]

            return df

        except Exception as e:
            logger.warning(f"News loading failed for {symbol}: {e}")
            return self._create_mock_news(symbol, lookback_days)

    def _create_mock_news(self, symbol: str, lookback_days: int) -> List[Dict]:
        """Create more realistic mock news data with varied sentiment"""
        mock_news = []
        current_date = datetime.now()

        # Sentiment variations for more realistic mock data
        sentiment_options = [
            ("positive", ["strong earnings", "market outperformer", "analyst upgrade", "innovation leadership"]),
            ("negative", ["market concerns", "volatility", "competition", "regulatory scrutiny"]),
            ("neutral", ["trading update", "market activity", "quarterly results", "industry trends"])
        ]

        # Create 3-5 mock news items with varied sentiment
        for i in range(5):
            days_ago = random.randint(1, lookback_days)
            publish_date = current_date - timedelta(days=days_ago)

            # Choose random sentiment
            sentiment_type, phrases = random.choice(sentiment_options)
            content_phrase = random.choice(phrases)

            if sentiment_type == "positive":
                title = f"{symbol} Shows Strength in Market"
                summary = f"{symbol} demonstrates robust performance with {content_phrase}. Investors show confidence."
            elif sentiment_type == "negative":
                title = f"{symbol} Faces Market Challenges"
                summary = f"{symbol} experiences {content_phrase}. Market watches developments closely."
            else:
                title = f"{symbol} Market Update"
                summary = f"{symbol} continues normal trading activity with {content_phrase}."

            mock_news.append({
                'title': title,
                'summary': summary,
                'publishedAt': publish_date.isoformat(),
                'source': 'Market Data Service'
            })

        return mock_news