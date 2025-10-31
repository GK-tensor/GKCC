# pipeline.py - SIMPLIFIED TRADING PIPELINE WITHOUT MLFLOW
import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import joblib
import time
import torch
import warnings
from datetime import datetime, timedelta
import pytz

from config import Config
from data import DataLoader
from features import FeatureEngineer, coerce_categorical_to_numeric, safe_numeric_matrix
from models import MetaModel, train_lstm, lstm_next_return
from nlp import EnhancedNewsSentiment
from backtest import EnhancedBacktester
from portfolio_optimizer import EnhancedPortfolioOptimizer
from risk_manager import RiskManager

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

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

class EnhancedTradingPipeline:
    """Enhanced trading pipeline with complete integration of all components"""

    def __init__(self, config: Optional[Config] = None):
        self.cfg = config if config is not None else Config()
        self.outdir = self.cfg.OUTDIR
        os.makedirs(self.outdir, exist_ok=True)

        # Initialize components
        self.data_loader = DataLoader(
            period=self.cfg.PERIOD,
            interval=self.cfg.INTERVAL,
            data_source=self.cfg.DATA_SOURCES[0] if self.cfg.DATA_SOURCES else "yfinance"
        )

        self.feature_engineer = FeatureEngineer(self.cfg.to_dict())
        self.nlp_processor = EnhancedNewsSentiment(
            model_name=self.cfg.FINBERT_MODEL,
            max_chars=self.cfg.NLP_MAX_TXT,
            use_fallback=True
        )
        self.backtester = EnhancedBacktester(initial_equity=100000)
        self.portfolio_optimizer = EnhancedPortfolioOptimizer()
        self.risk_manager = RiskManager()

        # Model storage
        self.meta_model = None
        self.lstm_models = {}
        self.trained_symbols = set()
        self.training_features = set()
        self.meta_model_feature_names = []

        logger.info("Enhanced Trading Pipeline initialized")

    def _add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic features that should always work"""
        df = df.copy()
        # Ensure we're using lowercase column names
        if 'close' not in df.columns and 'Close' in df.columns:
            df = df.rename(columns={'Close': 'close'})

        # Basic price transformations
        df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        df["close_ratio"] = df["close"] / df["close"].shift(1)
        if 'high' in df.columns and 'low' in df.columns:
            df["high_low_ratio"] = df["high"] / df["low"]
        if 'open' in df.columns:
            df["open_close_ratio"] = df["open"] / df["close"].shift(1)

        # Basic returns and volatility
        for period in [1, 5, 10, 20]:
            df[f"ret_{period}"] = df["close"].pct_change(period)
            df[f"vol_{period}"] = df["log_ret"].rolling(period, min_periods=max(1, period // 2)).std() * np.sqrt(252)

        # Add time features
        df = self.feature_engineer.add_time_features(df)

        return df

    def load_and_preprocess_data(self, symbol: str, live: bool = False) -> Optional[pd.DataFrame]:
        """Load and preprocess data with all features - FIXED VERSION"""
        try:
            # Load price data
            df = self.data_loader.load_prices(symbol, live)
            if df is None or df.empty:
                logger.warning(f"No data for {symbol}")
                return None

            logger.info(f"Loaded {symbol}: {len(df)} rows")

            # FIXED: Handle column naming more robustly
            column_mapping = {
                'Open': 'open', 'High': 'high', 'Low': 'low',
                'Close': 'close', 'Volume': 'volume',
                'open': 'open', 'high': 'high', 'low': 'low',
                'close': 'close', 'volume': 'volume'
            }

            df = df.rename(columns=column_mapping)

            # Ensure we have required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            for col in required_cols:
                if col not in df.columns:
                    if col == 'volume':
                        df[col] = 1000000  # Default volume
                    else:
                        df[col] = df['close'] if 'close' in df.columns else 100.0

            # Add basic features first (these should always work)
            df = self._add_basic_features(df)

            # FIXED: Only add technical indicators if we have enough data
            if self.cfg.USE_TA and len(df) > 20:  # Reduced minimum data requirement
                try:
                    df = self.feature_engineer.add_technical_indicators(df)
                    logger.info(f"Added technical indicators for {symbol}")
                except Exception as e:
                    logger.warning(f"Technical indicators failed for {symbol}: {e}")
                    # Continue with basic features only

            # Add time features (always works)
            df = self.feature_engineer.add_time_features(df)

            # Final cleaning
            result = self.feature_engineer._safe_fillna(df)

            # FIXED: Reduced minimum data requirement for backtesting
            min_required_data = max(30, self.cfg.LSTM_LOOKBACK)  # Use 30 as minimum
            if len(result) < min_required_data:
                logger.warning(
                    f"Insufficient data for {symbol}: {len(result)} rows (need at least {min_required_data})")
                return None

            logger.info(f"Final data for {symbol}: {len(result)} rows")
            return result

        except Exception as e:
            logger.error(f"Data preprocessing failed for {symbol}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    def _add_sentiment_features(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        """Add news sentiment features"""
        try:
            news_df = self.data_loader.load_news(symbol, self.cfg.NLP_LOOKBACK_DAYS)
            if not news_df.empty:
                sentiment_df = self.nlp_processor.from_news_data(
                    news_df.to_dict('records'),
                    df.index
                )
                sentiment_df = self.nlp_processor.get_sentiment_timeseries(
                    sentiment_df, window=5
                )
                df = df.join(sentiment_df, how='left')

            # Fill missing sentiment values
            sentiment_cols = ['sent_pos', 'sent_neg', 'sent_neu', 'sent_compound']
            for col in sentiment_cols:
                if col not in df.columns:
                    df[col] = 0.0
            df['sent_neu'] = df['sent_neu'].fillna(1.0)
            df[sentiment_cols] = df[sentiment_cols].fillna(0.0)

            return df
        except Exception as e:
            logger.warning(f"Sentiment features failed for {symbol}: {e}")
            # Add neutral sentiment columns if failed
            sentiment_cols = ['sent_pos', 'sent_neg', 'sent_neu', 'sent_compound']
            for col in sentiment_cols:
                if col not in df.columns:
                    df[col] = 0.0
            df['sent_neu'] = 1.0
            return df

    def create_target(self, df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
        """
        Create target variable for supervised learning
        Returns: 1 if price goes up, 0 if price goes down within horizon
        """
        df = df.copy()

        # Calculate future returns
        future_returns = df['close'].pct_change(horizon).shift(-horizon)

        # Create binary target: 1 if positive return, 0 otherwise
        df['target'] = (future_returns > 0).astype(int)

        # REMOVE THIS LINE - it creates the problematic string column:
        # df['target_class'] = df['target'].map({0: 'DOWN', 1: 'UP'})

        return df

    def train_models(self, symbols: Optional[List[str]] = None):
        """Train meta-model and LSTM models"""
        symbols = symbols or self.cfg.SYMBOLS
        logger.info(f"Training models for symbols: {symbols}")

        if self.cfg.USE_META:
            self._train_meta_model(symbols)

        if self.cfg.USE_LSTM:
            self._train_lstm_models(symbols)

    def _train_meta_model(self, symbols: List[str]):
        """Train meta-model on all symbols"""
        all_features = []
        all_targets = []
        self.training_features = set()  # Store features used during training

        for symbol in symbols:
            df = self.load_and_preprocess_data(symbol)
            if df is not None and len(df) > 100:
                try:
                    # Create target variable
                    df = self.create_target(df, horizon=self.cfg.TARGET_HORIZON)

                    if self.meta_model is None:
                        self.meta_model = MetaModel(
                            n_splits=self.cfg.N_SPLITS,
                            model_type=self.cfg.META_MODEL_TYPE,
                            use_early_stopping=False
                        )

                    X, y = self.meta_model.prepare_xy(df, horizon=self.cfg.LSTM_PRED_HORIZON)
                    if not X.empty and not y.empty:
                        all_features.append(X)
                        all_targets.append(y)
                        # Store feature names
                        self.training_features.update(X.columns.tolist())
                        logger.info(f"Prepared features for {symbol}: {X.shape[0]} samples")
                except Exception as e:
                    logger.error(f"Failed to prepare features for {symbol}: {e}")

        if len(all_features) >= 1:
            try:
                X_full = pd.concat(all_features, axis=0)
                y_full = pd.concat(all_targets, axis=0)

                # Only keep features that are common across all symbols
                common_features = list(self.training_features)
                X_full = X_full[common_features]

                logger.info(f"Training meta model with {X_full.shape[0]} samples, {len(common_features)} features")
                self.meta_model.fit_walkforward(X_full, y_full)

                # Store feature names for prediction
                self.meta_model_feature_names = common_features

                # Save trained model
                model_path = os.path.join(self.outdir, 'meta_model.pkl')
                joblib.dump(self.meta_model, model_path)
                logger.info(f"Meta model trained and saved to {model_path}")

                # Save feature importance
                importance_df = self.meta_model.get_feature_importance()
                importance_path = os.path.join(self.outdir, 'feature_importance.csv')
                importance_df.to_csv(importance_path)
                logger.info(f"Feature importance saved to {importance_path}")

            except Exception as e:
                logger.error(f"Meta model training failed: {e}")
        else:
            logger.warning("Insufficient data for meta model training")

    def _train_lstm_models(self, symbols: List[str]):
        """Train LSTM models for each symbol"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Training LSTM models on device: {device}")

        for symbol in symbols:
            try:
                df = self.data_loader.load_prices(symbol)
                if df is not None and len(df) > self.cfg.LSTM_LOOKBACK * 2:
                    logger.info(f"Training LSTM for {symbol} with {len(df)} data points")

                    model = train_lstm(
                        df['close'],
                        lookback=self.cfg.LSTM_LOOKBACK,
                        epochs=self.cfg.LSTM_EPOCHS,
                        lr=self.cfg.LSTM_LR,
                        batch_size=self.cfg.LSTM_BATCH,
                        hidden_size=self.cfg.LSTM_HIDDEN,
                        num_layers=self.cfg.LSTM_LAYERS,
                        dropout=self.cfg.LSTM_DROPOUT,
                        device=device
                    )
                    self.lstm_models[symbol] = model
                    self.trained_symbols.add(symbol)

                    # Save model
                    model_path = os.path.join(self.outdir, f'lstm_model_{symbol}.pth')
                    torch.save(model.state_dict(), model_path)
                    logger.info(f"LSTM model trained and saved for {symbol}")
            except Exception as e:
                logger.warning(f"LSTM training failed for {symbol}: {e}")

    def _convert_numpy_types(self, obj):
        """Convert numpy data types to native Python types for JSON serialization"""
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        else:
            return obj

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
        """Generate comprehensive trading signal using all available models"""
        # DEBUG: Print what data we're working with
        print(f"🔍 Generating signal for {symbol}")
        print(f"   Data shape: {df.shape}")
        print(f"   Latest date: {df.index[-1] if not df.empty else 'N/A'}")
        print(f"   Latest close: {df['close'].iloc[-1] if not df.empty and 'close' in df.columns else 'N/A'}")

        signals = {}
        latest_data = df.iloc[-1] if not df.empty else None

        if latest_data is None:
            print("❌ No data available for signal generation")
            return {'action': 'HOLD', 'confidence': 0.0, 'position': 0.0}

        # [All your existing signal generation code remains the same...]
        # Technical signals
        if self.cfg.USE_TA:
            tech_signal = self._technical_signal(df)
            signals['technical'] = tech_signal
            print(f"   Technical signal: {tech_signal}")

        # LSTM prediction
        if self.cfg.USE_LSTM and symbol in self.lstm_models:
            lstm_signal = self._lstm_signal(df, symbol)
            signals['lstm'] = lstm_signal
            print(f"   LSTM signal: {lstm_signal}")

        # Meta-model prediction
        if self.cfg.USE_META and self.meta_model is not None:
            meta_signal = self._meta_signal(df)
            signals['meta'] = meta_signal
            print(f"   Meta signal: {meta_signal}")

        # Sentiment analysis
        if self.cfg.USE_NLP:
            sentiment_signal = self._sentiment_signal(symbol, df)
            signals['sentiment'] = sentiment_signal
            print(f"   Sentiment signal: {sentiment_signal}")

        # Combine signals (THIS IS WHERE YOU NEED TO DEFINE THE VARIABLES FIRST)
        weights = {
            'technical': 0.3,
            'lstm': 0.3,
            'meta': 0.3,
            'sentiment': 0.1
        }

        total_signal = 0.0
        total_confidence = 0.0
        weight_sum = 0.0

        for signal_type, signal_data in signals.items():
            weight = weights.get(signal_type, 0.1)
            total_signal += signal_data['signal'] * weight
            total_confidence += signal_data['confidence'] * weight
            weight_sum += weight

        # Normalize
        if weight_sum > 0:
            total_signal /= weight_sum
            total_confidence /= weight_sum

        # Determine action
        if total_signal > 0.1:
            action = 'BUY'
        elif total_signal < -0.1:
            action = 'SELL'
        else:
            action = 'HOLD'

        # NOW you can use these variables in _convert_numpy_types
        final_signal = self._convert_numpy_types({
            'action': action,
            'signal_strength': total_signal,
            'confidence': total_confidence,
            'position': total_signal * total_confidence
        })

        print(f"   Final signal: {final_signal}")

        return final_signal

    def _technical_signal(self, df: pd.DataFrame) -> Dict[str, float]:
        """Generate signal based on technical indicators"""
        if df.empty or len(df) < 20:
            return {'signal': 0.0, 'confidence': 0.0}

        latest = df.iloc[-1]

        # RSI-based signal
        rsi_signal = 0.0
        rsi_confidence = 0.0
        if 'rsi_14' in df.columns:
            rsi = latest['rsi_14']
            if rsi < 30:
                rsi_signal = 1.0  # Oversold - buy
                rsi_confidence = min((30 - rsi) / 30, 1.0)
            elif rsi > 70:
                rsi_signal = -1.0  # Overbought - sell
                rsi_confidence = min((rsi - 70) / 30, 1.0)

        # Moving average crossover
        ma_signal = 0.0
        ma_confidence = 0.0
        if 'sma_5' in df.columns and 'sma_20' in df.columns:
            sma5 = latest['sma_5']
            sma20 = latest['sma_20']
            if sma5 > sma20:
                ma_signal = 1.0
                ma_confidence = min((sma5 - sma20) / sma20, 0.5)
            elif sma5 < sma20:
                ma_signal = -1.0
                ma_confidence = min((sma20 - sma5) / sma5, 0.5)

        # Volatility signal
        vol_signal = 0.0
        if 'vol_20' in df.columns:
            vol = latest['vol_20']
            if vol > 0.4:  # High volatility - reduce position
                vol_signal = -0.5

        # Combine signals
        signal = (rsi_signal * 0.4 + ma_signal * 0.4 + vol_signal * 0.2)
        confidence = (rsi_confidence * 0.4 + ma_confidence * 0.4 + 0.2)

        return {'signal': signal, 'confidence': confidence}

    # In pipeline.py - fix the _lstm_signal method
    def _lstm_signal(self, df: pd.DataFrame, symbol: str) -> Dict[str, float]:
        """Generate signal from LSTM model"""
        if symbol not in self.lstm_models or len(df) < self.cfg.LSTM_LOOKBACK:
            return {'signal': 0.0, 'confidence': 0.0}

        try:
            # Ensure we have a pandas Series, not numpy array
            if isinstance(df['close'], pd.Series):
                close_series = df['close']
            else:
                close_series = pd.Series(df['close'])

            # Get prediction
            pred_return = lstm_next_return(
                self.lstm_models[symbol],
                close_series,  # Pass the Series, not .values
                lookback=self.cfg.LSTM_LOOKBACK
            )

            # Convert return to signal
            signal = np.sign(pred_return)
            confidence = min(abs(pred_return) * 10, 1.0)  # Scale return to confidence

            return {'signal': signal, 'confidence': confidence}
        except Exception as e:
            logger.warning(f"LSTM signal failed for {symbol}: {e}")
            return {'signal': 0.0, 'confidence': 0.0}

    def _meta_signal(self, df: pd.DataFrame) -> Dict[str, float]:
        """Generate signal from meta-model"""
        if self.meta_model is None or len(df) < 20:
            return {'signal': 0.0, 'confidence': 0.0}

        try:
            # Prepare features for prediction
            X_pred = self.meta_model.prepare_x(df.iloc[-20:])

            # Get the feature names that the model expects
            if hasattr(self.meta_model.models, 'feature_names_in_'):
                # For sklearn models
                expected_features = self.meta_model.models.feature_names_in_
            else:
                # Use our stored feature names
                expected_features = self.meta_model_feature_names

            # Create a DataFrame with all expected features, filling missing ones with 0
            X_pred_aligned = pd.DataFrame(index=X_pred.index)

            for feature in expected_features:
                if feature in X_pred.columns:
                    X_pred_aligned[feature] = X_pred[feature]
                else:
                    # Fill missing features with 0 (or appropriate default)
                    X_pred_aligned[feature] = 0.0
                    logger.debug(f"Missing feature {feature} filled with 0")

            # Ensure we have the last row only
            if len(X_pred_aligned) > 0:
                X_final = X_pred_aligned.iloc[-1:].copy()
            else:
                return {'signal': 0.0, 'confidence': 0.0}

            # Make prediction
            prediction = self.meta_model.predict_proba(X_final)

            # For binary classification, get probability of positive class
            if prediction.shape[1] > 1:
                proba_positive = prediction[0, 1]  # Second column is positive class
            else:
                proba_positive = prediction[0, 0]

            # Convert to signal: 1.0 if probability > 0.5, else -1.0
            signal = 1.0 if proba_positive > 0.5 else -1.0
            confidence = abs(proba_positive - 0.5) * 2  # Convert to 0-1 confidence

            return {'signal': signal, 'confidence': confidence}

        except Exception as e:
            logger.warning(f"Meta model signal failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {'signal': 0.0, 'confidence': 0.0}

    def _sentiment_signal(self, symbol: str, df: pd.DataFrame) -> Dict[str, float]:
        """Generate signal from sentiment analysis"""
        try:
            # Load recent news
            news_df = self.data_loader.load_news(symbol, lookback_days=7)

            # Convert string dates to datetime if needed
            if not news_df.empty and 'publishedAt' in news_df.columns:
                if isinstance(news_df['publishedAt'].iloc[0], str):
                    news_df['publishedAt'] = pd.to_datetime(news_df['publishedAt'], errors='coerce')

            print(f"   News loaded for {symbol}: {len(news_df)} articles")

            if news_df.empty:
                print(f"   No news found, using price-based sentiment")
                return self._mock_sentiment_from_price_action(df)

            # Ensure we have text content
            if 'summary' not in news_df.columns and 'title' in news_df.columns:
                news_df['summary'] = news_df['title']  # Use title as fallback

            # Analyze sentiment
            sentiment = self.nlp_processor.from_news_data(
                news_df.to_dict('records'),
                df.index
            )

            if not sentiment.empty:
                latest_sentiment = sentiment.iloc[-1]
                compound = latest_sentiment.get('sent_compound', 0.0)
                signal = np.sign(compound)
                confidence = min(abs(compound), 1.0)
                return {'signal': signal, 'confidence': confidence}
            else:
                return self._mock_sentiment_from_price_action(df)

        except Exception as e:
            print(f"   Sentiment analysis failed: {e}")
            return self._mock_sentiment_from_price_action(df)

    def _mock_sentiment_from_price_action(self, df: pd.DataFrame) -> Dict[str, float]:
            """Generate mock sentiment signal based on price action when news is unavailable"""
            if df.empty or len(df) < 5:
                return {'signal': 0.0, 'confidence': 0.0}

            # Calculate recent momentum
            recent_returns = df['close'].pct_change(5).iloc[-5:].mean()
            volatility = df['close'].pct_change().std()

            # Generate signal based on momentum
            if abs(recent_returns) > volatility * 2:  # Strong momentum
                signal = np.sign(recent_returns)
                confidence = min(abs(recent_returns) * 5, 0.8)  # Scale to reasonable confidence
            elif abs(recent_returns) > volatility:  # Moderate momentum
                signal = np.sign(recent_returns) * 0.5
                confidence = 0.3
            else:  # Weak or no momentum
                signal = 0.0
                confidence = 0.1

            print(f"   📊 Mock sentiment from price action: signal={signal}, confidence={confidence}")
            return {'signal': signal, 'confidence': confidence}

    def _combine_signals(self, signals: Dict[str, Dict]) -> Dict[str, Any]:
        """Combine multiple signals into final decision"""
        if not signals:
            return {'action': 'HOLD', 'confidence': 0.0, 'position': 0.0}

        weights = {
            'technical': 0.3,
            'lstm': 0.3,
            'meta': 0.3,
            'sentiment': 0.1
        }

        total_signal = 0.0
        total_confidence = 0.0
        weight_sum = 0.0

        for signal_type, signal_data in signals.items():
            weight = weights.get(signal_type, 0.1)
            total_signal += signal_data['signal'] * weight
            total_confidence += signal_data['confidence'] * weight
            weight_sum += weight

        # Normalize
        if weight_sum > 0:
            total_signal /= weight_sum
            total_confidence /= weight_sum

        # Determine action
        if total_signal > 0.1:
            action = 'BUY'
        elif total_signal < -0.1:
            action = 'SELL'
        else:
            action = 'HOLD'

        return {
            'action': action,
            'signal_strength': total_signal,
            'confidence': total_confidence,
            'position': total_signal * total_confidence
        }

    # In pipeline.py - fix the portfolio backtest method
    def run_portfolio_backtest(self) -> Dict:
        """Run portfolio-level backtest with all symbols"""
        logger.info("Starting portfolio backtest...")

        # Train models first if not already trained
        if self.meta_model is None and self.cfg.USE_META:
            self.train_models()

        portfolio_results = {}
        all_equity_curves = []

        for symbol in self.cfg.SYMBOLS:
            try:
                logger.info(f"Backtesting {symbol}...")
                df = self.load_and_preprocess_data(symbol)

                if df is None or len(df) < 100:
                    logger.warning(f"Insufficient data for {symbol}")
                    continue

                # Generate signals
                signals = self._generate_signals_for_backtest(df, symbol)

                # Run backtest for this symbol
                result = self.backtester.backtest(
                    prices=df,
                    signals=signals,
                    stop_loss=self.cfg.STOP_LOSS,
                    take_profit=self.cfg.TAKE_PROFIT,
                    risk_per_trade=self.cfg.RISK_PER_TRADE,
                    fee_bps=self.cfg.FEE_BPS,
                    slippage_bps=self.cfg.SLIPPAGE_BPS,
                    trailing_stop=self.cfg.TRAILING_STOP
                )

                portfolio_results[symbol] = result
                if 'results_df' in result and 'equity_net' in result['results_df'].columns:
                    all_equity_curves.append(result['results_df']['equity_net'])

                logger.info(
                    f"Backtest completed for {symbol}: Sharpe={result.get('metrics', {}).get('sharpe_ratio', 0):.2f}")

            except Exception as e:
                logger.error(f"Backtest failed for {symbol}: {e}")
                import traceback
                logger.error(traceback.format_exc())

        return portfolio_results

    def _generate_signals_for_backtest(self, df: pd.DataFrame, symbol: str) -> pd.Series:
        """Generate signals for backtesting (historical data)"""
        signals = pd.Series(0.0, index=df.index)

        for i in range(len(df)):
            if i < max(self.cfg.LSTM_LOOKBACK, 50):  # Minimum data required
                signals.iloc[i] = 0.0
                continue

            current_df = df.iloc[:i + 1]
            try:
                signal = self.generate_signal(current_df, symbol)
                # Convert action to numeric signal
                if signal['action'] == 'BUY':
                    signals.iloc[i] = 1.0
                elif signal['action'] == 'SELL':
                    signals.iloc[i] = -1.0
                else:
                    signals.iloc[i] = 0.0
            except Exception as e:
                logger.warning(f"Signal generation failed at index {i}: {e}")
                signals.iloc[i] = 0.0

        return signals

    def generate_trading_report(self, results: Dict):
        """Generate comprehensive trading report"""
        logger.info("Generating trading report...")

        report_data = []
        total_sharpe = 0.0
        count = 0

        for symbol, result in results.items():
            sharpe = result.get('sharpe_ratio', 0)
            total_sharpe += sharpe
            count += 1

            report_data.append({
                'Symbol': symbol,
                'Sharpe Ratio': f"{sharpe:.2f}",
                'Total Return': f"{result.get('total_return', 0) * 100:.1f}%",
                'Max Drawdown': f"{result.get('max_drawdown', 0) * 100:.1f}%",
                'Win Rate': f"{result.get('win_rate', 0) * 100:.1f}%",
                'Trades': result.get('total_trades', 0),
                'Optimized Weight': f"{result.get('optimized_weight', 0) * 100:.1f}%" if 'optimized_weight' in result else 'N/A'
            })

        # Create summary
        avg_sharpe = total_sharpe / count if count > 0 else 0
        summary = {
            'Average Sharpe Ratio': f"{avg_sharpe:.2f}",
            'Total Symbols': count,
            'Report Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        # Save report
        report_df = pd.DataFrame(report_data)
        report_path = os.path.join(self.outdir, 'trading_report.csv')
        report_df.to_csv(report_path, index=False)

        # Save summary
        summary_path = os.path.join(self.outdir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write("TRADING SYSTEM SUMMARY\n")
            f.write("=====================\n")
            for key, value in summary.items():
                f.write(f"{key}: {value}\n")

        logger.info(f"Trading report saved to {report_path}")
        logger.info(f"Summary saved to {summary_path}")

    # In pipeline.py - fix the export_results_to_csv method
    def export_results_to_csv(self, results: Dict):
        """Export detailed results to CSV files"""
        for symbol, result in results.items():
            try:
                # Check if we have equity curve data
                if 'results_df' in result and 'equity_net' in result['results_df'].columns:
                    equity_curve = result['results_df']['equity_net']

                    # Export equity curve
                    equity_df = pd.DataFrame({
                        'date': equity_curve.index,
                        'equity': equity_curve.values
                    })
                    equity_path = os.path.join(self.outdir, f'{symbol}_equity.csv')
                    equity_df.to_csv(equity_path, index=False)
                    logger.info(f"Exported equity curve for {symbol} to {equity_path}")

                # Export trades if available
                trades_df = result.get('trades_df', pd.DataFrame())
                if not trades_df.empty:
                    trades_path = os.path.join(self.outdir, f'{symbol}_trades.csv')
                    trades_df.to_csv(trades_path, index=False)
                    logger.info(f"Exported trades for {symbol} to {trades_path}")

            except Exception as e:
                logger.warning(f"Failed to export results for {symbol}: {e}")