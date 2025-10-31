# app.py - COMPLETE WITH ALL 10 ENHANCEMENTS
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import threading
import json
import time
import threading
from datetime import datetime, timedelta
import os
import sys
import logging
import psutil
import GPUtil
import requests
import webbrowser
from typing import Dict, List, Any, Optional
import warnings

warnings.filterwarnings('ignore')

# Add the current directory to the path to import your modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import your trading system components
try:
    from config import Config
    from integrate import EnhancedTradingSystem
    from pipeline import EnhancedTradingPipeline
    from data import DataLoader
    from backtest import EnhancedBacktester
    from models import MetaModel, train_lstm, lstm_next_return
    from nlp import EnhancedNewsSentiment
    from features import FeatureEngineer
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.info("Please make sure all required modules are in the same directory as app.py")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="AEGIS",
    page_icon="rabbit_icon_red_eyes.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
    }
    .positive-return {
        color: green;
        font-weight: bold;
    }
    .negative-return {
        color: red;
        font-weight: bold;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #222833;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: bold;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
    .settings-section {
        background-color: #f9f9f9;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 15px;
        border-left: 4px solid #1f77b4;
    }
    .news-item {
        background-color: #f9f9f9;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        border-left: 4px solid #1f77b4;
    }
    .strategy-comparison {
        background-color: #f0f8ff;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


class PortfolioTracker:
    """Track portfolio performance and positions"""

    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions = {}
        self.history = pd.DataFrame(columns=['timestamp', 'value', 'cash', 'positions_value'])
        self.trade_log = []

    def update_portfolio(self, signals, prices, commission=0.001):
        """Update portfolio based on signals and current prices"""
        total_portfolio_value = self.cash

        for symbol, signal in signals.items():
            if symbol in prices and 'action' in signal and 'confidence' in signal:
                action = signal['action']
                confidence = signal['confidence']
                current_price = prices[symbol]

                if action == 'BUY' and self.cash > 0:
                    # Calculate position size based on confidence and risk management
                    position_value = min(self.cash * confidence * 0.1, self.cash * 0.2)  # Max 20% per position
                    shares = int(position_value / current_price)
                    cost = shares * current_price * (1 + commission)

                    if cost <= self.cash and shares > 0:
                        self.positions[symbol] = self.positions.get(symbol, 0) + shares
                        self.cash -= cost

                        # Log the trade
                        self.trade_log.append({
                            'timestamp': datetime.now(),
                            'symbol': symbol,
                            'action': 'BUY',
                            'shares': shares,
                            'price': current_price,
                            'value': cost
                        })

                elif action == 'SELL' and symbol in self.positions and self.positions[symbol] > 0:
                    # Sell entire position
                    shares = self.positions[symbol]
                    proceeds = shares * current_price * (1 - commission)
                    self.cash += proceeds
                    self.positions[symbol] = 0

                    # Log the trade
                    self.trade_log.append({
                        'timestamp': datetime.now(),
                        'symbol': symbol,
                        'action': 'SELL',
                        'shares': shares,
                        'price': current_price,
                        'value': proceeds
                    })

        # Calculate current portfolio value
        positions_value = 0
        for symbol, shares in self.positions.items():
            if symbol in prices and shares > 0:
                positions_value += shares * prices[symbol]

        total_portfolio_value = self.cash + positions_value

        # Record history
        self.history.loc[len(self.history)] = {
            'timestamp': datetime.now(),
            'value': total_portfolio_value,
            'cash': self.cash,
            'positions_value': positions_value
        }

        return total_portfolio_value

    def get_current_value(self, prices):
        """Get current portfolio value"""
        positions_value = 0
        for symbol, shares in self.positions.items():
            if symbol in prices and shares > 0:
                positions_value += shares * prices[symbol]

        return self.cash + positions_value

    def get_performance(self):
        """Calculate portfolio performance metrics"""
        if len(self.history) == 0:
            return {}

        current_value = self.history['value'].iloc[-1]
        initial_value = self.initial_capital
        total_return = (current_value - initial_value) / initial_value

        # Calculate daily returns
        daily_returns = self.history['value'].pct_change().dropna()

        if len(daily_returns) > 0:
            sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0

            # Calculate drawdown
            running_max = self.history['value'].expanding().max()
            drawdown = (self.history['value'] - running_max) / running_max
            max_drawdown = drawdown.min()
        else:
            sharpe_ratio = 0
            max_drawdown = 0

        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'current_value': current_value,
            'cash': self.cash,
            'positions_value': current_value - self.cash
        }


class TradingApp:
    def handle_exception(exc_type, exc_value, exc_traceback):
        """Global exception handler"""
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
        st.error(f"Uncaught exception: {e}")
        st.code(f"Exception type: {exc_type.__name__}")

    # Set the exception hook
    sys.excepthook = handle_exception

    def __init__(self):
        # Initialize all instance attributes
        self.system = None
        self.config = None
        self.backtest_results = {}  # Initialize empty dict
        self.live_data = {}
        self.is_running = False
        self.thread = None
        self.portfolio_tracker = PortfolioTracker()
        self.news_data = []
        self.strategy_comparison_results = {}

        # Initialize session state
        if 'initialized' not in st.session_state:
            st.session_state.initialized = False
        if 'backtest_run' not in st.session_state:
            st.session_state.backtest_run = False
        if 'live_mode' not in st.session_state:
            st.session_state.live_mode = False
        if 'selected_symbols' not in st.session_state:
            st.session_state.selected_symbols = ["AAPL", "MSFT"]
        if 'period' not in st.session_state:
            st.session_state.period = "1y"
        if 'settings' not in st.session_state:
            st.session_state.settings = self._get_default_settings()

        # Persist objects in session state
        if 'trading_system' not in st.session_state:
            st.session_state.trading_system = None
        if 'trading_config' not in st.session_state:
            st.session_state.trading_config = None
        if 'backtest_results' not in st.session_state:
            st.session_state.backtest_results = {}

        # Load from session state if available
        self.system = st.session_state.trading_system
        self.config = st.session_state.trading_config
        self.backtest_results = st.session_state.backtest_results

    def _get_default_settings(self) -> Dict[str, Any]:
        """Get default settings for the application"""
        return {
            "use_ta": True,
            "use_nlp": True,
            "use_lstm": True,
            "use_meta": True,
            "stop_loss": 5.0,
            "take_profit": 10.0,
            "position_size": 10.0,
            "risk_per_trade": 2.0,
            "fee_bps": 3.0,
            "slippage_bps": 5.0,
            "trailing_stop": 5.0
        }

    def initialize_system(self):
        """Initialize the trading system"""
        try:
            # Create config first
            self.config = Config()

            # Now create the trading system
            self.system = EnhancedTradingSystem(self.config)

            # Persist to session state
            st.session_state.trading_system = self.system
            st.session_state.trading_config = self.config
            st.session_state.initialized = True

            st.success("GK initialized the system successfully😁😁!!")
            return True

        except Exception as e:
            st.error(f" GK Failed to initialize the system: 😢{e}")
            import traceback
            st.error(traceback.format_exc())
            return False

    def run_backtest(self, symbols, period):
        """Run backtest for selected symbols"""
        try:
            # Debug: check current state
            st.write(f"run_backtest - self.system: {self.system}")
            st.write(f"run_backtest - self.system type: {type(self.system)}")
            st.write(f"run_backtest - initialized: {st.session_state.initialized}")

            # Initialize system if not already
            if not st.session_state.initialized:
                st.write("System not initialized, initializing now...😤")
                if not self.initialize_system():
                    st.error("Failed to initialize system💔")
                    return False
            else:
                st.write("System already initialized😊")

            # Check if system is available - use the instance variable directly
            if self.system is None:
                st.error("Trading system is None - cannot run backtest")
                # Try to reinitialize
                st.write("Attempting to reinitialize system...")
                if self.initialize_system():
                    st.write("Reinitialization successful")
                else:
                    st.error("Reinitialization failed")
                    return False

            # Double check system is available
            if self.system is None:
                st.error("Trading system is still None after reinitialization")
                return False

            # Update config
            if self.config is not None:
                self.config.SYMBOLS = symbols
                self.config.PERIOD = period
                # Apply settings from UI
                self._apply_settings_to_config()
                st.success(f"Config updated with {len(symbols)} symbols")
            else:
                st.error("Configuration is None")
                return False

            # Run backtest
            with st.spinner("GK is Running backtest😇... This may take a few minutes.😩"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                # Train models (20% of time)
                status_text.text("Training models...✌️")
                self.system.pipeline.train_models()
                progress_bar.progress(20)

                # Run backtest for each symbol (60% of time)
                results = {}
                for i, symbol in enumerate(symbols):
                    status_text.text(f"Backtesting {symbol}...")
                    df = self.system.pipeline.load_and_preprocess_data(symbol)
                    if df is not None and len(df) > 100:
                        signals = self.system.pipeline._generate_signals_for_backtest(df, symbol)
                        result = self.system.pipeline.backtester.backtest(
                            prices=df,
                            signals=signals,
                            stop_loss=self.config.STOP_LOSS,
                            take_profit=self.config.TAKE_PROFIT,
                            risk_per_trade=self.config.RISK_PER_TRADE,
                            fee_bps=self.config.FEE_BPS,
                            slippage_bps=self.config.SLIPPAGE_BPS
                        )

                        # Validate the result before storing
                        if result and 'results_df' in result:
                            # Clean the dataframe
                            result['results_df'] = self._clean_backtest_data(result['results_df'])

                        results[symbol] = result
                    progress_bar.progress(20 + int(60 * (i + 1) / len(symbols)))

                # Generate report (20% of time)
                status_text.text("Generating reports...")
                self.backtest_results = results
                st.session_state.backtest_results = results  # Store in session state
                progress_bar.progress(100)
                status_text.text("Backtest completed!")

                st.session_state.backtest_run = True
                return True

        except Exception as e:
            st.error(f"Backtest failed: {e}")
            import traceback
            st.error(traceback.format_exc())
            return False

    def _apply_settings_to_config(self):
        """Apply UI settings to config"""
        if self.config is None:
            return

        settings = st.session_state.settings

        # Apply risk management settings
        self.config.STOP_LOSS = settings["stop_loss"] / 100  # Convert from percentage to decimal
        self.config.TAKE_PROFIT = settings["take_profit"] / 100
        self.config.MAX_POSITION_SIZE = settings["position_size"] / 100
        self.config.RISK_PER_TRADE = settings["risk_per_trade"] / 100
        self.config.FEE_BPS = settings["fee_bps"]
        self.config.SLIPPAGE_BPS = settings["slippage_bps"]
        self.config.TRAILING_STOP = settings["trailing_stop"] / 100

        # Apply model settings
        self.config.USE_TA = settings["use_ta"]
        self.config.USE_NLP = settings["use_nlp"]
        self.config.USE_LSTM = settings["use_lstm"]
        self.config.USE_META = settings["use_meta"]

    def _clean_backtest_data(self, df):
        """Clean backtest data to prevent errors"""
        try:
            # Make a copy
            df = df.copy()

            # Handle infinite values
            df = df.replace([np.inf, -np.inf], np.nan)

            # Fill NaN values
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df[col] = df[col].fillna(df[col].mean() if not df[col].isnull().all() else 0)

            # Ensure index is proper datetime
            if not isinstance(df.index, pd.DatetimeIndex):
                try:
                    df.index = pd.to_datetime(df.index)
                except:
                    # Create a simple index if conversion fails
                    df.index = pd.date_range('2023-01-01', periods=len(df), freq='D')

            return df
        except Exception as e:
            st.error(f"Error cleaning data: {e}")
            return df  # Return original if cleaning fails

    def start_live_trading(self):
        """Start live trading mode"""
        if not st.session_state.initialized:
            if not self.initialize_system():
                return False

        st.session_state.live_mode = True
        self.is_running = True

        # Start a thread for live data updates
        self.thread = threading.Thread(target=self._live_data_worker)
        self.thread.daemon = True
        self.thread.start()

        return True

    def stop_live_trading(self):
        """Stop live trading mode"""
        self.is_running = False
        st.session_state.live_mode = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5.0)

    def _live_data_worker(self):
        """Worker thread for live data updates"""
        data_loader = DataLoader(period="1d", interval="1m")

        while self.is_running:
            try:
                # Get real-time market data
                real_time_data = self._get_real_time_market_data(st.session_state.selected_symbols)

                for symbol in st.session_state.selected_symbols:
                    # Get live data
                    df = data_loader.load_prices(symbol, live=True)
                    if df is not None and not df.empty:
                        # Generate signal
                        signal = self.system.pipeline.generate_signal(df, symbol)

                        # Update live data
                        self.live_data[symbol] = {
                            'price': df['close'].iloc[-1],
                            'signal': signal,
                            'time': datetime.now(),
                            'data': df.tail(20),  # Last 20 data points
                            'real_time': real_time_data.get(symbol, {})
                        }

                # Update portfolio
                current_prices = {symbol: data['price'] for symbol, data in self.live_data.items()}
                signals = {symbol: data['signal'] for symbol, data in self.live_data.items()}
                self.portfolio_tracker.update_portfolio(signals, current_prices)

                # Fetch news periodically
                if datetime.now().minute % 15 == 0:  # Every 15 minutes
                    self.news_data = self._fetch_financial_news()

                # Sleep for a bit before next update
                time.sleep(30)  # Update every 30 seconds

            except Exception as e:
                logger.error(f"Error in live data worker: {e}")
                time.sleep(60)  # Wait longer if error occurs

    def _get_real_time_market_data(self, symbols):
        """Get real-time market data from Alpha Vantage API"""
        real_time_data = {}

        for symbol in symbols:
            try:
                # Using Alpha Vantage demo API (replace with your own API key)
                url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=demo"
                response = requests.get(url, timeout=10)

                if response.status_code == 200:
                    data = response.json()
                    if 'Global Quote' in data:
                        quote = data['Global Quote']
                        real_time_data[symbol] = {
                            'price': float(quote.get('05. price', 0)),
                            'change': float(quote.get('09. change', 0)),
                            'change_percent': quote.get('10. change percent', '0%'),
                            'volume': quote.get('06. volume', '0'),
                            'last_trade': quote.get('07. latest trading day', '')
                        }
            except Exception as e:
                logger.warning(f"Failed to get real-time data for {symbol}: {e}")
                # Fallback to empty data
                real_time_data[symbol] = {}

        return real_time_data

    def _fetch_financial_news(self):
        """Fetch financial news from News API"""
        try:
            # This is a placeholder - in a real implementation, you would use a news API
            # For demonstration, we'll create mock news data
            news_items = []
            symbols = st.session_state.selected_symbols

            for symbol in symbols:
                news_items.append({
                    'title': f"{symbol} Shows Strong Earnings Growth",
                    'summary': f"{symbol} reported better-than-expected earnings, with revenue growth of 15% year-over-year.",
                    'source': 'Market News',
                    'publishedAt': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'url': '#',
                    'symbol': symbol
                })

                news_items.append({
                    'title': f"Analysts Upgrade {symbol} to Buy Rating",
                    'summary': f"Several analysts have upgraded {symbol} from Hold to Buy, citing strong fundamentals.",
                    'source': 'Financial Times',
                    'publishedAt': (datetime.now() - timedelta(hours=2)).strftime('%Y-%m-%d %H:%M:%S'),
                    'url': '#',
                    'symbol': symbol
                })

            return news_items
        except Exception as e:
            logger.warning(f"Failed to fetch news: {e}")
            return []

    def render_sidebar(self):
        """Render the sidebar controls"""
        st.sidebar.title("AEGIS System Controls")

        # Symbol selection
        st.sidebar.subheader("Symbol Selection")
        symbol_input = st.sidebar.text_input(
            "Enter symbols (comma-separated):",
            value=", ".join(st.session_state.selected_symbols),
            help="Enter stock symbols separated by commas (e.g., AAPL, MSFT, GOOGL)"
        )

        # Parse symbols
        if symbol_input:
            symbols = [s.strip().upper() for s in symbol_input.split(",") if s.strip()]
            st.session_state.selected_symbols = symbols

        # Time period selection with more options
        st.sidebar.subheader("Time Period")
        period_options = {
            "1 Week": "1wk",
            "1 Month": "1mo",
            "3 Months": "3mo",
            "6 Months": "6mo",
            "1 Year": "1y",
            "2 Years": "2y",
            "5 Years": "5y",
            "Max": "max"
        }

        period_display = st.sidebar.selectbox(
            "Select period:",
            options=list(period_options.keys()),
            index=4  # Default to 1 year
        )
        st.session_state.period = period_options[period_display]

        # Backtest button
        if st.sidebar.button("Run Backtest", type="primary", use_container_width=True):
            self.run_backtest(st.session_state.selected_symbols, st.session_state.period)

        # Strategy comparison button
        if st.sidebar.button("Compare Strategies", use_container_width=True):
            self.run_strategy_comparison()

        # Live trading toggle
        st.sidebar.subheader("Live Trading")
        if st.session_state.live_mode:
            if st.sidebar.button("Stop Live Trading", type="secondary", use_container_width=True):
                self.stop_live_trading()
        else:
            if st.sidebar.button("Start Live Trading", type="primary", use_container_width=True):
                self.start_live_trading()

        # Settings button
        if st.sidebar.button("Open Settings", use_container_width=True):
            st.session_state.show_settings = not st.session_state.get('show_settings', False)

        # Educational resources
        with st.sidebar.expander("Learning Resources"):
            st.write("""
            **Trading Concepts:**
            - [Technical Analysis Guide](https://www.investopedia.com/technical-analysis-4689657)
            - [Risk Management Principles](https://www.investopedia.com/articles/trading/09/risk-management.asp)
            - [Algorithmic Trading Basics](https://www.investopedia.com/terms/a/algorithmictrading.asp)
            """)

    def render_settings(self):
        """Render settings panel"""
        st.header("System Settings")

        # Create tabs for different setting categories
        tab1, tab2, tab3 = st.tabs(["Model Configuration", "Risk Management", "Trading Parameters"])

        with tab1:
            st.markdown('<div class="settings-section">', unsafe_allow_html=True)
            st.subheader("Model Configuration")
            st.session_state.settings["use_ta"] = st.checkbox("Use Technical Analysis",
                                                              value=st.session_state.settings["use_ta"])
            st.session_state.settings["use_nlp"] = st.checkbox("Use NLP Sentiment",
                                                               value=st.session_state.settings["use_nlp"])
            st.session_state.settings["use_lstm"] = st.checkbox("Use LSTM Models",
                                                                value=st.session_state.settings["use_lstm"])
            st.session_state.settings["use_meta"] = st.checkbox("Use Meta Models",
                                                                value=st.session_state.settings["use_meta"])
            st.markdown('</div>', unsafe_allow_html=True)

        with tab2:
            st.markdown('<div class="settings-section">', unsafe_allow_html=True)
            st.subheader("Risk Management")
            st.session_state.settings["stop_loss"] = st.slider("Stop Loss (%)", 1.0, 20.0,
                                                               st.session_state.settings["stop_loss"], 0.5)
            st.session_state.settings["take_profit"] = st.slider("Take Profit (%)", 1.0, 30.0,
                                                                 st.session_state.settings["take_profit"], 0.5)
            st.session_state.settings["position_size"] = st.slider("Max Position Size (%)", 1.0, 50.0,
                                                                   st.session_state.settings["position_size"], 0.5)
            st.session_state.settings["risk_per_trade"] = st.slider("Risk Per Trade (%)", 0.1, 10.0,
                                                                    st.session_state.settings["risk_per_trade"], 0.1)
            st.markdown('</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown('<div class="settings-section">', unsafe_allow_html=True)
            st.subheader("Trading Parameters")
            st.session_state.settings["fee_bps"] = st.slider("Fee (bps)", 0.0, 10.0,
                                                             st.session_state.settings["fee_bps"], 0.1)
            st.session_state.settings["slippage_bps"] = st.slider("Slippage (bps)", 0.0, 20.0,
                                                                  st.session_state.settings["slippage_bps"], 0.1)
            st.session_state.settings["trailing_stop"] = st.slider("Trailing Stop (%)", 1.0, 15.0,
                                                                   st.session_state.settings["trailing_stop"], 0.5)
            st.markdown('</div>', unsafe_allow_html=True)

        # Save settings button
        if st.button("Save Settings"):
            st.success("Settings saved successfully!😊✌️")
            time.sleep(1)
            st.session_state.show_settings = False
            st.rerun()

    def render_backtest_results(self):
        """Render backtest results"""
        st.header("Backtest Results")

        # Safety check
        if not hasattr(self, 'backtest_results'):
            st.error("backtest_results attribute not found!")
            return

        # Check if we have results in session state (for persistence)
        if not self.backtest_results and 'backtest_results' in st.session_state and st.session_state.backtest_results:
            self.backtest_results = st.session_state.backtest_results

        if not self.backtest_results:
            st.info("Run a backtest to see results here.")
            return

        # Overall performance metrics - FIXED: Best performer calculation
        total_return = 0
        total_sharpe = 0
        count = 0
        best_symbol = "None"
        best_return = -float('inf')  # Initialize with very low value

        for symbol, result in self.backtest_results.items():
            if 'metrics' in result:
                metrics = result['metrics']
                symbol_return = metrics.get('total_return', 0)
                total_return += symbol_return
                total_sharpe += metrics.get('sharpe_ratio', 0)
                count += 1

                # Find best performer
                if symbol_return > best_return:
                    best_return = symbol_return
                    best_symbol = symbol

        if count > 0:
            avg_return = total_return / count
            avg_sharpe = total_sharpe / count

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average Return", f"{avg_return * 100:.2f}%")
            col2.metric("Average Sharpe Ratio", f"{avg_sharpe:.2f}")
            col3.metric("Symbols Tested", count)
            col4.metric("Best Performer", best_symbol, f"{best_return * 100:.2f}%")

        # Tabs for different views
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Performance Charts", "Symbol Details", "Advanced Analysis", "Strategy Comparison", "Download Results"])

        with tab1:
            self._render_performance_charts()

        with tab2:
            self._render_symbol_details()

        with tab3:
            self._render_advanced_analysis()

        with tab4:
            self._render_strategy_comparison()

        with tab5:
            self._render_download_section()

    def _render_performance_charts(self):
        """Render performance charts"""
        # Equity curve comparison
        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=("Equity Curves", "Drawdowns",
                                            "Daily Returns", "Position Sizing"))

        for symbol, result in self.backtest_results.items():
            if 'results_df' in result and 'equity_net' in result['results_df']:
                equity = result['results_df']['equity_net']
                returns = equity.pct_change().fillna(0)

                # Equity curve
                fig.add_trace(
                    go.Scatter(x=equity.index, y=equity, name=symbol),
                    row=1, col=1
                )

                # Drawdown
                rolling_max = equity.expanding().max()
                drawdown = (equity - rolling_max) / rolling_max
                fig.add_trace(
                    go.Scatter(x=drawdown.index, y=drawdown, name=symbol, showlegend=False),
                    row=1, col=2
                )

                # Daily returns
                fig.add_trace(
                    go.Histogram(x=returns, name=symbol, opacity=0.5, showlegend=False),
                    row=2, col=1
                )

        fig.update_layout(height=600, title_text="Portfolio Performance")
        st.plotly_chart(fig, use_container_width=True)

    def _render_advanced_analysis(self):
        """Render advanced analysis charts for all symbols"""
        st.subheader("Advanced Technical Analysis")

        if not self.backtest_results:
            st.info("Run a backtest first to see technical analysis")
            return

        # Create tabs for each symbol
        symbols = list(self.backtest_results.keys())
        tabs = st.tabs([f" {symbol} " for symbol in symbols])

        for i, symbol in enumerate(symbols):
            with tabs[i]:
                result = self.backtest_results[symbol]

                if 'results_df' in result:
                    df = result['results_df']

                    # Ensure we have the required price data
                    if 'close' not in df.columns:
                        st.warning(f"No price data available for {symbol}")
                        continue

                    fig = self._create_advanced_charts(df, symbol)
                    st.plotly_chart(fig, use_container_width=True)

                    # Show additional statistics
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        if 'close' in df.columns:
                            price_change = ((df['close'].iloc[-1] - df['close'].iloc[0]) / df['close'].iloc[0] * 100)
                            st.metric("Total Price Change", f"{price_change:.2f}%")

                    with col2:
                        if 'volatility' in df.columns:
                            avg_volatility = df['volatility'].mean() * 100
                            st.metric("Avg Volatility", f"{avg_volatility:.2f}%")

                    with col3:
                        if 'rsi_14' in df.columns:
                            current_rsi = df['rsi_14'].iloc[-1] if not df.empty else 0
                            st.metric("Current RSI", f"{current_rsi:.1f}")
                else:
                    st.warning(f"No results data available for {symbol}")

    def _create_advanced_charts(self, df, symbol):
        """Create advanced technical analysis charts with proper column mapping - FIXED VERSION"""
        # Add technical indicators if they're missing
        df = self._add_technical_indicators(df)

        # Debug what columns we have
        available_tech = self._debug_data_columns(df, symbol)

        # Create subplots - adjusted layout for better visualization
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(f'{symbol} Price and Indicators', 'RSI', 'MACD'),
            row_heights=[0.5, 0.25, 0.25],
            vertical_spacing=0.05
        )

        # PRICE CHART with indicators
        # Use close price for the main chart
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['close'],
            name='Close Price',
            line=dict(color='blue', width=2)
        ), row=1, col=1)

        # Add moving averages if available
        for ma in ['sma_20', 'sma_50']:
            if ma in df.columns and not df[ma].isnull().all():
                fig.add_trace(go.Scatter(
                    x=df.index,
                    y=df[ma],
                    name=ma.upper(),
                    line=dict(dash='dash')
                ), row=1, col=1)

        # RSI - FIXED: Use the actual RSI column we have
        if 'rsi_14' in df.columns and not df['rsi_14'].isnull().all():
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['rsi_14'],
                name='RSI',
                line=dict(color='purple', width=1)
            ), row=2, col=1)

            # Add RSI reference lines
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
            fig.add_hline(y=50, line_dash="dot", line_color="gray", row=2, col=1)
        else:
            fig.add_annotation(
                x=0.5, y=0.5, xref="paper", yref="paper",
                text="No RSI data available",
                showarrow=False, row=2, col=1
            )

        # MACD - FIXED: Use the exact column names we have
        macd_available = all(col in df.columns for col in ['macd', 'macd_signal'])

        if macd_available and not df['macd'].isnull().all():
            # MACD line
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['macd'],
                name='MACD',
                line=dict(color='blue', width=1)
            ), row=3, col=1)

            # Signal line
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['macd_signal'],
                name='Signal',
                line=dict(color='red', width=1)
            ), row=3, col=1)

            # Histogram if available
            if 'macd_histogram' in df.columns and not df['macd_histogram'].isnull().all():
                colors = ['green' if val >= 0 else 'red' for val in df['macd_histogram']]
                fig.add_trace(go.Bar(
                    x=df.index,
                    y=df['macd_histogram'],
                    name='Histogram',
                    marker_color=colors,
                    opacity=0.6
                ), row=3, col=1)
            else:
                # Calculate histogram from MACD and Signal
                histogram = df['macd'] - df['macd_signal']
                colors = ['green' if val >= 0 else 'red' for val in histogram]
                fig.add_trace(go.Bar(
                    x=df.index,
                    y=histogram,
                    name='Histogram',
                    marker_color=colors,
                    opacity=0.6
                ), row=3, col=1)
        else:
            # FIXED: Better error message showing what's actually available
            missing_macd = [col for col in ['macd', 'macd_signal'] if col not in df.columns]
            error_text = f"No MACD data available. Missing: {missing_macd}" if missing_macd else "MACD data is empty"
            fig.add_annotation(
                x=0.5, y=0.5, xref="paper", yref="paper",
                text=error_text,
                showarrow=False, row=3, col=1
            )

        # Update layout for better readability
        fig.update_layout(
            height=800,
            showlegend=True,
            title_text=f"Advanced Technical Analysis - {symbol}",
            xaxis_rangeslider_visible=False
        )

        # Update axis labels
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="RSI", row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)
        fig.update_xaxes(title_text="Date", row=3, col=1)

        return fig

    def _add_technical_indicators(self, df):
        """Add technical indicators to DataFrame with proper column naming"""
        if df.empty:
            return df

        df = df.copy()

        # Ensure we have close prices
        if 'close' not in df.columns:
            return df

        # Calculate basic technical indicators if they're missing
        try:
            import pandas_ta as ta

            # Calculate RSI if missing
            if not any('rsi' in col.lower() for col in df.columns):
                df['rsi_14'] = ta.rsi(df['close'], length=14)

            # Calculate MACD if missing - use consistent naming
            if not any('macd' in col.lower() for col in df.columns):
                macd = ta.macd(df['close'])
                if macd is not None:
                    # Rename columns to consistent format
                    macd_columns = {}
                    for col in macd.columns:
                        if 'MACD' in col:
                            if 'MACDs' in col:
                                macd_columns[col] = 'macd_signal'
                            elif 'MACDh' in col:
                                macd_columns[col] = 'macd_histogram'
                            else:
                                macd_columns[col] = 'macd'

                    macd = macd.rename(columns=macd_columns)
                    df = pd.concat([df, macd], axis=1)

            # Calculate moving averages if missing
            if 'sma_20' not in df.columns:
                df['sma_20'] = ta.sma(df['close'], length=20)
            if 'sma_50' not in df.columns:
                df['sma_50'] = ta.sma(df['close'], length=50)

            # Add volume if missing but expected
            if 'volume' not in df.columns:
                # Try to find volume-like columns
                volume_cols = [col for col in df.columns if 'volume' in col.lower()]
                if volume_cols:
                    df['volume'] = df[volume_cols[0]]
                else:
                    # Create mock volume data based on price movements
                    price_changes = df['close'].diff().abs()
                    df['volume'] = price_changes.rolling(5).mean() * 1000000

        except ImportError:
            print("pandas_ta not available for technical indicator calculation")
        except Exception as e:
            print(f"Error calculating technical indicators: {e}")

        return df

    def _debug_data_columns(self, df, symbol):
        """Enhanced debug method to check what columns are available"""
        # Log to console/file instead of displaying in UI
        logger.debug(f"Available columns for {symbol}: {df.columns.tolist()}")
        logger.debug(f"DataFrame shape: {df.shape}")

        if not df.empty:
            logger.debug(f"Date range: {df.index.min()} to {df.index.max()}")
            logger.debug(f"Sample of MACD data:")
            if 'macd' in df.columns:
                logger.debug(f"   MACD: {df['macd'].head(3).tolist()}")
            # Continue with other debug info...

        # Return the technical indicators info without displaying
        technical_indicators = {
            'Price Data': ['open', 'high', 'low', 'close'],
            'Volume': ['volume'],
            'RSI': [col for col in df.columns if 'rsi' in col.lower()],
            'MACD': [col for col in df.columns if 'macd' in col.lower()],
            'Moving Averages': [col for col in df.columns if 'sma' in col.lower() or 'ema' in col.lower()],
            'Bollinger Bands': [col for col in df.columns if 'bb' in col.lower() or 'bollinger' in col.lower()]
        }

        return technical_indicators

    def _render_strategy_comparison(self):
        """Render strategy comparison section"""
        st.subheader("Strategy Comparison")

        if not self.strategy_comparison_results:
            st.info("Run strategy comparison to see results here.")
            if st.button("Run Strategy Comparison"):
                self.run_strategy_comparison()
            return

        st.markdown('<div class="strategy-comparison">', unsafe_allow_html=True)

        # Create comparison table
        comparison_data = []
        for strategy_name, results in self.strategy_comparison_results.items():
            for symbol, result in results.items():
                if 'metrics' in result:
                    metrics = result['metrics']
                    comparison_data.append({
                        'Strategy': strategy_name,
                        'Symbol': symbol,
                        'Return': f"{metrics.get('total_return', 0) * 100:.2f}%",
                        'Sharpe': f"{metrics.get('sharpe_ratio', 0):.2f}",
                        'Max Drawdown': f"{metrics.get('max_drawdown', 0) * 100:.2f}%"
                    })

        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df)

            # Create comparison chart
            fig = go.Figure()
            strategies = comparison_df['Strategy'].unique()

            for strategy in strategies:
                strategy_data = comparison_df[comparison_df['Strategy'] == strategy]
                # Extract numeric values from percentage strings
                returns = [float(r.strip('%')) for r in strategy_data['Return']]
                fig.add_trace(go.Box(
                    y=returns,
                    name=strategy,
                    boxpoints='all',
                    jitter=0.3,
                    pointpos=-1.8
                ))

            fig.update_layout(
                title='Strategy Comparison by Return Distribution',
                yaxis_title='Return (%)',
                showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    def run_strategy_comparison(self):
        """Compare different trading strategies"""
        with st.spinner("Running strategy comparison..."):
            strategies = {
                "Base Strategy": self.backtest_results,
                "Long Only": self._generate_long_only_strategy(),
                "Mean Reversion": self._generate_mean_reversion_strategy()
            }

            self.strategy_comparison_results = strategies
            st.success("Strategy comparison completed!")

    def _generate_long_only_strategy(self):
        """Generate long-only strategy results"""
        long_only_results = {}

        for symbol, result in self.backtest_results.items():
            if 'results_df' in result:
                df = result['results_df'].copy()
                # Create long-only signals (always 1)
                df['long_only_signal'] = 1.0

                # Run backtest with long-only signals
                long_result = self.system.pipeline.backtester.backtest(
                    prices=df,
                    signals=df['long_only_signal'],
                    stop_loss=self.config.STOP_LOSS,
                    take_profit=self.config.TAKE_PROFIT,
                    risk_per_trade=self.config.RISK_PER_TRADE
                )
                long_only_results[symbol] = long_result

        return long_only_results

    def _generate_mean_reversion_strategy(self):
        """Generate mean reversion strategy results"""
        mean_reversion_results = {}

        for symbol, result in self.backtest_results.items():
            if 'results_df' in result and 'close' in result['results_df'].columns:
                df = result['results_df'].copy()

                # Simple mean reversion strategy based on RSI
                if 'rsi_14' not in df.columns:
                    df = self._add_technical_indicators(df)

                if 'rsi_14' in df.columns:
                    # Buy when RSI < 30 (oversold), sell when RSI > 70 (overbought)
                    df['mean_reversion_signal'] = 0
                    df.loc[df['rsi_14'] < 30, 'mean_reversion_signal'] = 1  # Buy
                    df.loc[df['rsi_14'] > 70, 'mean_reversion_signal'] = -1  # Sell

                    # Run backtest with mean reversion signals
                    mr_result = self.system.pipeline.backtester.backtest(
                        prices=df,
                        signals=df['mean_reversion_signal'],
                        stop_loss=self.config.STOP_LOSS,
                        take_profit=self.config.TAKE_PROFIT,
                        risk_per_trade=self.config.RISK_PER_TRADE
                    )
                    mean_reversion_results[symbol] = mr_result

        return mean_reversion_results

    def _render_symbol_details(self):
        """Render detailed results for each symbol"""
        try:
            # Check if we have backtest results
            if not hasattr(self, 'backtest_results') or not self.backtest_results:
                st.warning("No backtest results available")
                return

            # Get symbols from results
            symbols = list(self.backtest_results.keys())

            # Create a selectbox for symbol selection
            selected_symbol = st.selectbox(
                "Select symbol to view details:",
                options=symbols,
                key="symbol_selector"
            )

            if selected_symbol not in self.backtest_results:
                st.error(f"Symbol {selected_symbol} not found in results")
                return

            result = self.backtest_results[selected_symbol]

            # Render metrics with error handling
            try:
                if 'metrics' in result:
                    metrics = result['metrics']

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total Return", f"{metrics.get('total_return', 0) * 100:.2f}%")
                    col2.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}")
                    col3.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0) * 100:.2f}%")
                    col4.metric("Win Rate", f"{metrics.get('win_rate', 0) * 100:.2f}%")
                else:
                    st.warning("No metrics found in results")
            except Exception as metrics_error:
                st.error(f"Error displaying metrics: {metrics_error}")

            # Render charts with error handling
            try:
                if 'results_df' in result:
                    df = result['results_df']

                    # Check if dataframe has the required columns
                    if 'close' in df.columns and 'equity_net' in df.columns:
                        # Price and equity chart
                        fig = make_subplots(specs=[[{"secondary_y": True}]])
                        fig.add_trace(
                            go.Scatter(x=df.index, y=df['close'], name="Price"),
                            secondary_y=False,
                        )
                        fig.add_trace(
                            go.Scatter(x=df.index, y=df['equity_net'], name="Equity"),
                            secondary_y=True,
                        )
                        fig.update_layout(title=f"{selected_symbol} - Price vs Equity")
                        fig.update_yaxes(title_text="Price", secondary_y=False)
                        fig.update_yaxes(title_text="Equity", secondary_y=True)
                        st.plotly_chart(fig, use_container_width=True)

                    # Show raw data
                    with st.expander("View Raw Data"):
                        try:
                            st.dataframe(df)
                        except Exception as e:
                            st.error(f"Error displaying data: {e}")
            except Exception as chart_error:
                st.error(f"Error rendering charts: {chart_error}")

        except Exception as e:
            st.error(f"Unexpected error in symbol details: {e}")

    def _render_download_section(self):
        """Render download section for results"""
        st.subheader("Download Results")

        # Convert results to JSON
        results_json = json.dumps(self.backtest_results, default=str, indent=2)

        st.download_button(
            label="Download JSON Results",
            data=results_json,
            file_name="backtest_results.json",
            mime="application/json"
        )

        # Also offer CSV export for each symbol
        for symbol, result in self.backtest_results.items():
            if 'results_df' in result:
                csv = result['results_df'].to_csv(index=True)
                st.download_button(
                    label=f"Download {symbol} CSV",
                    data=csv,
                    file_name=f"{symbol}_backtest.csv",
                    mime="text/csv"
                )



    def render_live_trading(self):
        """Render live trading dashboard"""
        st.header("Live Trading Dashboard")

        if not st.session_state.live_mode:
            st.info("Start live trading to see real-time data here.")
            return

        # Display current market data
        st.subheader("Real-Time Market Data")

        if not self.live_data:
            st.warning("Waiting for live data...")
            return

        # Create columns for each symbol
        cols = st.columns(len(self.live_data))

        for i, (symbol, data) in enumerate(self.live_data.items()):
            with cols[i]:
                st.subheader(symbol)

                # Current price and signal
                price = data['price']
                signal = data['signal']

                # Real-time data if available
                real_time = data.get('real_time', {})
                change_percent = real_time.get('change_percent', '0%')
                change_color = "green" if change_percent.startswith('+') else "red" if change_percent.startswith(
                    '-') else "gray"

                col1, col2 = st.columns(2)
                col1.metric("Current Price", f"${price:.2f}")
                col2.metric("Change", change_percent, delta_color=change_color)

                # Display signal with color coding
                action = signal.get('action', 'HOLD')
                if action == 'BUY':
                    st.markdown(f"<div class='metric-card positive-return'>Signal: {action}</div>",
                                unsafe_allow_html=True)
                elif action == 'SELL':
                    st.markdown(f"<div class='metric-card negative-return'>Signal: {action}</div>",
                                unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='metric-card'>Signal: {action}</div>",
                                unsafe_allow_html=True)

                # Confidence level
                confidence = signal.get('confidence', 0)
                st.progress(confidence, text=f"Confidence: {confidence:.0%}")

                # Mini price chart
                if 'data' in data and not data['data'].empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=data['data'].index,
                        y=data['data']['close'],
                        line=dict(color='royalblue', width=2)
                    ))
                    fig.update_layout(
                        height=150,
                        margin=dict(l=10, r=10, t=10, b=10),
                        xaxis_title=None,
                        yaxis_title=None,
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Portfolio performance
        st.subheader("Portfolio Performance")
        performance = self.portfolio_tracker.get_performance()

        if performance:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Value", f"${performance['current_value']:,.2f}")
            col2.metric("Total Return", f"{performance['total_return'] * 100:.2f}%")
            col3.metric("Sharpe Ratio", f"{performance['sharpe_ratio']:.2f}")
            col4.metric("Max Drawdown", f"{performance['max_drawdown'] * 100:.2f}%")

            # Portfolio allocation
            st.subheader("Portfolio Allocation")
            allocation_data = {
                'Cash': performance['cash'],
                'Positions': performance['positions_value']
            }
            fig = go.Figure(go.Pie(
                labels=list(allocation_data.keys()),
                values=list(allocation_data.values()),
                hole=0.4
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        # Recent trades/log
        st.subheader("Trading Log")
        if self.portfolio_tracker.trade_log:
            trade_df = pd.DataFrame(self.portfolio_tracker.trade_log)
            st.dataframe(trade_df.tail(10))
        else:
            st.info("No trades executed yet.")

    def render_news_sentiment(self):
        """Render news and sentiment dashboard"""
        st.header("Market News & Sentiment")

        if not self.news_data:
            st.info("No news available. News is updated every 15 minutes in live mode.")
            return

        for news_item in self.news_data[:10]:  # Show latest 10 news items
            with st.container():
                st.markdown(f'<div class="news-item">', unsafe_allow_html=True)
                st.subheader(news_item['title'])
                st.write(f"**Source:** {news_item['source']} | **Published:** {news_item['publishedAt']}")
                st.write(news_item['summary'])

                # Analyze sentiment
                try:
                    sentiment = self.system.pipeline.nlp_processor.analyze_sentiment(news_item['summary'])
                    sentiment_color = "green" if sentiment['compound'] > 0.1 else "red" if sentiment[
                                                                                               'compound'] < -0.1 else "gray"
                    st.markdown(f"**Sentiment Score:** :{sentiment_color}[{sentiment['compound']:.2f}]")
                except:
                    pass

                st.markdown('</div>', unsafe_allow_html=True)

    def render_main_content(self):
        """Render the main content area"""
        st.title("GK Is a Trading Assistant Now😊!!")

        # Check if we should show settings
        if st.session_state.get('show_settings', False):
            self.render_settings()
            return

        debug_mode = st.sidebar.checkbox("Debug Mode", value=False)

        if debug_mode:
            st.sidebar.info("Debug mode enabled🤖")
            self._render_debug_info()

        st.markdown("<div class='main-header'> Professional Trading Platform</div>",
                    unsafe_allow_html=True)

        # Tab interface for different sections
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Dashboard", "Backtest", "Live Trading", "News & Sentiment", "System Status"])

        with tab1:
            self.render_dashboard()

        with tab2:
            self.render_backtest_results()

        with tab3:
            self.render_live_trading()

        with tab4:
            self.render_news_sentiment()

        with tab5:
            self.render_system_status()

    def render_dashboard(self):
        """Render the main dashboard with accurate statistics"""
        st.header("System Overview")

        col1, col2, col3, col4 = st.columns(4)

        # Accurate initialization status
        col1.metric("System Status", "Ready" if st.session_state.initialized else "Not Ready")

        # Accurate backtest status
        backtest_status = "Completed" if self.backtest_results else "Not Run"
        col2.metric("Backtest Status", backtest_status)

        # Live trading status
        live_status = "Active" if st.session_state.live_mode else "Inactive"
        col3.metric("Live Trading", live_status)

        # Symbol count
        symbol_count = len(st.session_state.selected_symbols)
        col4.metric("Symbols Configured", symbol_count)

        # Real performance snapshot if backtest was run
        if self.backtest_results:
            st.subheader("Performance Summary")

            # Calculate real statistics from backtest results
            total_return = 0
            total_sharpe = 0
            max_drawdown = 0
            symbol_count = len(self.backtest_results)

            for symbol, result in self.backtest_results.items():
                if 'metrics' in result:
                    metrics = result['metrics']
                    total_return += metrics.get('total_return', 0)
                    total_sharpe += metrics.get('sharpe_ratio', 0)
                    max_drawdown = min(max_drawdown, metrics.get('max_drawdown', 0))

            if symbol_count > 0:
                perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)

                avg_return = (total_return / symbol_count) * 100
                perf_col1.metric("Avg Return", f"{avg_return:.2f}%")

                avg_sharpe = total_sharpe / symbol_count
                perf_col2.metric("Avg Sharpe", f"{avg_sharpe:.2f}")

                perf_col3.metric("Worst Drawdown", f"{max_drawdown * 100:.2f}%")
                perf_col4.metric("Symbols Tested", symbol_count)

    def render_system_status(self):
        """Render system status information with real metrics"""
        st.header("System Status")

        # Model status
        st.subheader("Model Status")

        if st.session_state.initialized and self.system:
            status_data = {
                "Model": ["Meta Model", "LSTM Models", "Feature Engine", "NLP Processor"],
                "Status": ["Trained" if self.system.pipeline.meta_model else "Not Trained",
                           f"{len(self.system.pipeline.lstm_models)} Trained",
                           "Ready", "Ready"],
                "Last Updated": [datetime.now().strftime("%Y-%m-%d %H:%M")] * 4
            }

            st.table(pd.DataFrame(status_data))
        else:
            st.warning("System not initialized. Please initialize the system first.🥺")

        # Real system resource usage
        st.subheader("Resource Usage")

        # Get real system metrics
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent()

            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_used = memory.used / (1024 ** 3)  # GB
            memory_total = memory.total / (1024 ** 3)  # GB

            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent
            disk_used = disk.used / (1024 ** 3)  # GB
            disk_total = disk.total / (1024 ** 3)  # GB

            # GPU usage if available
            try:
                gpus = GPUtil.getGPUs()
                gpu_percent = gpus[0].load * 100 if gpus else 0
                gpu_memory = f"{gpus[0].memoryUsed:.1f}/{gpus[0].memoryTotal:.1f} GB" if gpus else "N/A"
            except:
                gpu_percent = 0
                gpu_memory = "N/A"

            # Create resource data table
            resource_data = {
                "Resource": ["CPU", "Memory", "Disk", "GPU"],
                "Usage": [f"{cpu_percent:.1f}%",
                          f"{memory_percent:.1f}% ({memory_used:.1f}/{memory_total:.1f} GB)",
                          f"{disk_percent:.1f}% ({disk_used:.1f}/{disk_total:.1f} GB)",
                          f"{gpu_percent:.1f}% ({gpu_memory})"],
                "Status": ["Normal" if cpu_percent < 80 else "High",
                           "Normal" if memory_percent < 80 else "High",
                           "Normal" if disk_percent < 80 else "High",
                           "Normal" if gpu_percent < 80 else "High"]
            }

            st.table(pd.DataFrame(resource_data))

        except Exception as e:
            st.error(f"Error retrieving system metrics: {e}")

            # Fallback to mock data if real metrics fail
            resource_data = {
                "Resource": ["CPU", "Memory", "Disk", "Network"],
                "Usage": ["25%", "45%", "60%", "Low"],
                "Status": ["Normal", "Normal", "Warning", "Normal"]
            }
            st.table(pd.DataFrame(resource_data))

        # Process information
        st.subheader("Process Information")
        try:
            process = psutil.Process()
            process_info = {
                "PID": process.pid,
                "CPU %": f"{process.cpu_percent():.1f}%",
                "Memory %": f"{process.memory_percent():.2f}%",
                "Threads": process.num_threads(),
                "Status": process.status()
            }
            st.table(pd.DataFrame([process_info]))
        except:
            st.info("Process information not available")

        # Configuration details
        with st.expander("View Configuration"):
            if self.config:
                config_dict = self.config.to_dict()
                st.json(config_dict)
            else:
                st.info("No configuration loaded.")

    def _render_debug_info(self):
        """Render debug information"""
        st.sidebar.subheader("Debug Information")
        st.sidebar.write(f"Session state keys: {list(st.session_state.keys())}")

        if self.system:
            st.sidebar.write(f"System initialized: {st.session_state.initialized}")
            st.sidebar.write(f"Backtest results: {len(self.backtest_results) if self.backtest_results else 0} symbols")

        if st.sidebar.button("Clear Session State"):
            for key in list(st.session_state.keys()):
                if key not in ['settings', 'selected_symbols', 'period']:
                    del st.session_state[key]
            st.sidebar.success("Session state cleared!")
            st.rerun()

    def run(self):
        """Main application runner"""
        try:
            # Initialize if not already
            if not st.session_state.initialized:
                with st.spinner("Initializing trading system now...😤"):
                    if not self.initialize_system():
                        st.error("Failed to initialize trading system")
                        return

            # Render sidebar
            self.render_sidebar()

            # Render main content
            self.render_main_content()

        except Exception as e:
            st.error(f"Application error: {e}")
            import traceback
            st.error("Full traceback:")
            st.code(traceback.format_exc())


# Main application entry point
if __name__ == "__main__":
    app = TradingApp()
    app.run()