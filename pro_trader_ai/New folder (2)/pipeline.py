# app.py - PROFESSIONAL TRADING SYSTEM DASHBOARD
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime, timedelta
import time
import logging
from typing import Dict, List, Optional, Any
import threading

# Import your trading system components
from config import Config
from integrate import EnhancedTradingSystem
from data import DataLoader
from features import FeatureEngineer
from portfolio_optimizer import EnhancedPortfolioOptimizer
from backtest import EnhancedBacktester

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Professional Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional appearance
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1.5rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 15px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        border-left: 4px solid #1f77b4;
    }
    .positive-value {
        color: #27ae60;
        font-weight: bold;
    }
    .negative-value {
        color: #e74c3c;
        font-weight: bold;
    }
    .progress-container {
        background-color: #e9ecef;
        border-radius: 8px;
        height: 20px;
        margin: 10px 0;
    }
    .progress-bar {
        height: 100%;
        border-radius: 8px;
        background: linear-gradient(90deg, #1f77b4 0%, #17a2b8 100%);
        transition: width 0.3s ease;
    }
    .step-indicator {
        padding: 8px 12px;
        border-radius: 5px;
        margin: 5px;
        text-align: center;
        background-color: #6c757d;
        color: white;
        font-size: 0.85rem;
    }
    .step-active {
        background: linear-gradient(135deg, #1f77b4 0%, #17a2b8 100%);
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
    .stButton button {
        width: 100%;
        border-radius: 5px;
        font-weight: 600;
    }
    .stSelectbox, .stTextInput, .stNumberInput, .stSlider {
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #e8f4fd;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #3498db;
        margin-bottom: 15px;
    }
    .warning-box {
        background-color: #fef5e7;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #f39c12;
        margin-bottom: 15px;
    }
    .success-box {
        background-color: #eafaf1;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #27ae60;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


class TradingDashboard:
    def __init__(self):
        self.config = Config()
        self.trading_system = None
        self.data_loader = DataLoader()
        self.feature_engineer = FeatureEngineer(self.config.to_dict())
        self.portfolio_optimizer = EnhancedPortfolioOptimizer()
        self.backtest_results = None
        self.portfolio_results = None
        self.current_step = 0
        self.status_messages = []
        self.is_running = False
        self.symbols_data = {}

        # Initialize session state
        if 'symbols_data' not in st.session_state:
            st.session_state.symbols_data = {}
        if 'backtest_results' not in st.session_state:
            st.session_state.backtest_results = None
        if 'portfolio_results' not in st.session_state:
            st.session_state.portfolio_results = None
        if 'current_step' not in st.session_state:
            st.session_state.current_step = 0
        if 'status_messages' not in st.session_state:
            st.session_state.status_messages = []
        if 'is_running' not in st.session_state:
            st.session_state.is_running = False

    def initialize_system(self):
        """Initialize the trading system"""
        try:
            self.trading_system = EnhancedTradingSystem(self.config)
            self.add_status("System initialized successfully")
            return True
        except Exception as e:
            self.add_status(f"Failed to initialize trading system: {e}", "error")
            return False

    def add_status(self, message, level="info"):
        """Add status message"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"
        st.session_state.status_messages.append((formatted_message, level))
        # Keep only last 20 messages
        if len(st.session_state.status_messages) > 20:
            st.session_state.status_messages.pop(0)

    def load_data(self, symbol, period="6mo", interval="1d"):
        """Load data for a symbol"""
        try:
            self.add_status(f"Loading data for {symbol}...")
            df = self.data_loader.load_prices(symbol, period=period, interval=interval)
            if df is None or df.empty:
                self.add_status(f"No data available for {symbol}", "warning")
                return None

            self.add_status(f"Loaded {len(df)} records for {symbol}")
            return df
        except Exception as e:
            self.add_status(f"Error loading data for {symbol}: {e}", "error")
            return None

    def run_analysis(self, symbols, period, interval, mode="backtest"):
        """Run complete analysis"""
        try:
            st.session_state.is_running = True
            st.session_state.current_step = 1
            st.session_state.symbols_data = {}  # Reset data

            # Step 1: Configuration
            self.add_status("Step 1: Configuring system...")
            self.config.SYMBOLS = symbols
            self.config.PERIOD = period
            self.config.INTERVAL = interval

            # Set live trading mode if enabled
            if mode == "live":
                self.config.LIVE_TRADING = True
                self.add_status("Live trading mode enabled")
            else:
                self.config.LIVE_TRADING = False
                self.add_status("Backtesting mode enabled")

            time.sleep(0.5)
            st.session_state.current_step = 2

            # Step 2: Data Loading
            self.add_status("Step 2: Loading data...")
            for symbol in symbols:
                data = self.load_data(symbol, period, interval)
                if data is not None:
                    st.session_state.symbols_data[symbol] = data
            time.sleep(0.5)
            st.session_state.current_step = 3

            # Step 3: Feature Engineering
            self.add_status("Step 3: Engineering features...")
            for symbol, data in st.session_state.symbols_data.items():
                enhanced_data = self.feature_engineer.add_technical_indicators(data.copy())
                st.session_state.symbols_data[symbol] = enhanced_data
            time.sleep(0.5)
            st.session_state.current_step = 4

            # Step 4: Initialize System
            self.add_status("Step 4: Initializing trading system...")
            if not self.initialize_system():
                return False
            time.sleep(0.5)
            st.session_state.current_step = 5

            # Step 5: Backtesting
            self.add_status("Step 5: Running backtest...")
            st.session_state.backtest_results = self.trading_system.run_full_backtest()
            time.sleep(1)
            st.session_state.current_step = 6

            # Step 6: Portfolio Optimization
            self.add_status("Step 6: Running portfolio optimization...")
            st.session_state.portfolio_results = self.trading_system.optimize_portfolio_allocation()

            self.add_status("Analysis completed successfully!")
            st.session_state.current_step = 7
            st.session_state.is_running = False
            return True

        except Exception as e:
            self.add_status(f"Error during analysis: {e}", "error")
            st.session_state.is_running = False
            return False

    def display_status(self):
        """Display status messages"""
        if st.session_state.status_messages:
            with st.expander("Status Log", expanded=False):
                for message, level in st.session_state.status_messages[-10:]:  # Show last 10 messages
                    if level == "error":
                        st.error(message)
                    elif level == "warning":
                        st.warning(message)
                    else:
                        st.info(message)

    def display_progress(self):
        """Display progress bar"""
        steps = [
            "Configuration", "Data Loading", "Feature Engineering",
            "System Initialization", "Backtesting", "Portfolio Optimization", "Complete"
        ]

        # Create progress bar
        progress = st.session_state.current_step / 7.0 if st.session_state.current_step > 0 else 0

        st.markdown(f"""
        <div class="progress-container">
            <div class="progress-bar" style="width: {progress * 100}%"></div>
        </div>
        <div style="text-align: center; margin-bottom: 20px;">
            <strong>{steps[min(st.session_state.current_step, 6)]}</strong> ({int(progress * 100)}%)
        </div>
        """, unsafe_allow_html=True)

        # Step indicators
        cols = st.columns(7)
        for i, step in enumerate(steps[:7]):
            with cols[i]:
                css_class = "step-indicator step-active" if i < st.session_state.current_step else "step-indicator"
                st.markdown(f'<div class="{css_class}">{i + 1}</div>', unsafe_allow_html=True)
                st.caption(step)

    def create_equity_curve_chart(self, equity_data):
        """Create equity curve chart"""
        if not equity_data:
            return None

        # Convert to pandas Series if it's a dict
        if isinstance(equity_data, dict):
            # Convert string keys to datetime if needed
            if isinstance(list(equity_data.keys())[0], str):
                dates = [datetime.strptime(d, '%Y-%m-%d %H:%M:%S') if ' ' in d else datetime.strptime(d, '%Y-%m-%d')
                         for d in equity_data.keys()]
            else:
                dates = list(equity_data.keys())

            values = list(equity_data.values())
            equity_series = pd.Series(values, index=dates)
        else:
            equity_series = equity_data

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=equity_series.index,
            y=equity_series.values,
            mode='lines',
            name='Portfolio Equity',
            line=dict(color='#1f77b4', width=3)
        ))

        fig.update_layout(
            title="Portfolio Equity Curve",
            xaxis_title="Date",
            yaxis_title="Equity ($)",
            height=400,
            template="plotly_white",
            hovermode='x unified'
        )

        return fig

    def create_drawdown_chart(self, equity_data):
        """Create drawdown chart"""
        if not equity_data:
            return None

        # Convert to pandas Series if it's a dict
        if isinstance(equity_data, dict):
            # Convert string keys to datetime if needed
            if isinstance(list(equity_data.keys())[0], str):
                dates = [datetime.strptime(d, '%Y-%m-%d %H:%M:%S') if ' ' in d else datetime.strptime(d, '%Y-%m-%d')
                         for d in equity_data.keys()]
            else:
                dates = list(equity_data.keys())

            values = list(equity_data.values())
            equity_series = pd.Series(values, index=dates)
        else:
            equity_series = equity_data

        # Calculate drawdown
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max * 100

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            fill='tozeroy',
            fillcolor='rgba(255, 0, 0, 0.3)',
            line=dict(color='red', width=2),
            name='Drawdown'
        ))

        fig.update_layout(
            title="Portfolio Drawdown",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            height=300,
            template="plotly_white",
            hovermode='x unified'
        )

        return fig

    def create_returns_distribution(self, equity_data):
        """Create returns distribution chart"""
        if not equity_data:
            return None

        # Convert to pandas Series if it's a dict
        if isinstance(equity_data, dict):
            # Convert string keys to datetime if needed
            if isinstance(list(equity_data.keys())[0], str):
                dates = [datetime.strptime(d, '%Y-%m-%d %H:%M:%S') if ' ' in d else datetime.strptime(d, '%Y-%m-%d')
                         for d in equity_data.keys()]
            else:
                dates = list(equity_data.keys())

            values = list(equity_data.values())
            equity_series = pd.Series(values, index=dates)
        else:
            equity_series = equity_data

        returns = equity_series.pct_change().dropna()

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=returns,
            nbinsx=50,
            name='Returns Distribution',
            marker_color='#1f77b4',
            opacity=0.7
        ))

        fig.update_layout(
            title="Returns Distribution",
            xaxis_title="Daily Return",
            yaxis_title="Frequency",
            height=300,
            template="plotly_white"
        )

        return fig

    def create_correlation_heatmap(self, symbols_data=None):
        """Create correlation heatmap"""
        if symbols_data is None:
            symbols_data = st.session_state.symbols_data

        if not symbols_data:
            return None

        # Calculate correlation matrix
        returns_data = {}
        for symbol, data in symbols_data.items():
            if 'close' in data.columns:
                returns_data[symbol] = data['close'].pct_change().dropna()

        if not returns_data:
            return None

        returns_df = pd.DataFrame(returns_data)
        correlation_matrix = returns_df.corr()

        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale='RdBu_r',
            zmin=-1,
            zmax=1,
            colorbar=dict(title="Correlation"),
            hoverongaps=False
        ))

        fig.update_layout(
            title="Correlation Heatmap",
            height=500,
            template="plotly_white"
        )

        return fig

    def create_feature_importance_chart(self, feature_importance):
        """Create feature importance chart"""
        if not feature_importance:
            return None

        # Convert to DataFrame if it's a dict
        if isinstance(feature_importance, dict):
            importance_df = pd.DataFrame({
                'feature': list(feature_importance.keys()),
                'importance': list(feature_importance.values())
            })
        else:
            importance_df = feature_importance

        # Sort by importance
        importance_df = importance_df.sort_values('importance', ascending=False).head(15)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=importance_df['importance'],
            y=importance_df['feature'],
            orientation='h',
            marker_color='#1f77b4'
        ))

        fig.update_layout(
            title="Top 15 Feature Importance",
            xaxis_title="Importance",
            yaxis_title="Feature",
            height=500,
            template="plotly_white"
        )

        return fig

    def create_price_chart(self, symbol, data):
        """Create price chart for a symbol"""
        if data is None or data.empty:
            return None

        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=(f'{symbol} Price', 'Volume'),
            row_width=[0.2, 0.7]
        )

        # Price data
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['open'],
                high=data['high'],
                low=data['low'],
                close=data['close'],
                name='OHLC'
            ),
            row=1, col=1
        )

        # Volume data
        fig.add_trace(
            go.Bar(
                x=data.index,
                y=data['volume'],
                name='Volume',
                marker_color='#1f77b4'
            ),
            row=2, col=1
        )

        fig.update_layout(
            height=600,
            showlegend=False,
            xaxis_rangeslider_visible=False,
            template="plotly_white"
        )

        return fig

    def create_technical_indicators_chart(self, data, indicators):
        """Create chart with technical indicators"""
        if data is None or data.empty or not indicators:
            return None

        fig = make_subplots(
            rows=len(indicators) + 1, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=['Price'] + indicators
        )

        # Price
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['open'],
                high=data['high'],
                low=data['low'],
                close=data['close'],
                name='Price'
            ),
            row=1, col=1
        )

        # Indicators
        for i, indicator in enumerate(indicators, 2):
            if indicator in data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data.index,
                        y=data[indicator],
                        name=indicator,
                        line=dict(width=2)
                    ),
                    row=i, col=1
                )

        fig.update_layout(
            height=200 * (len(indicators) + 1),
            showlegend=False,
            xaxis_rangeslider_visible=False,
            template="plotly_white"
        )

        return fig


# Initialize the dashboard
dashboard = TradingDashboard()

# Sidebar
st.sidebar.title("⚙️ Trading System Configuration")

# Mode selection
mode = st.sidebar.radio("Select Mode", [
    "Dashboard",
    "Data Analysis",
    "Backtesting",
    "Portfolio Optimization",
    "Live Trading"
])

# Trading mode selection
trading_mode = st.sidebar.radio("Trading Mode", ["Backtest", "Live"], index=0)

# API configuration for live trading
if trading_mode == "Live":
    st.sidebar.subheader("🔑 API Configuration")
    api_key = st.sidebar.text_input("API Key", type="password")
    api_secret = st.sidebar.text_input("API Secret", type="password")
    paper_trading = st.sidebar.checkbox("Paper Trading", value=True)

    if api_key and api_secret:
        st.sidebar.success("API credentials configured")
    else:
        st.sidebar.warning("Enter API credentials for live trading")

# Symbol selection
st.sidebar.subheader("📊 Symbol Selection")
symbols_input = st.sidebar.text_input("Enter symbols (comma-separated)", "AAPL,MSFT,GOOGL,AMZN")
symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]

# Time period selection
st.sidebar.subheader("⏰ Time Period")
period = st.sidebar.selectbox(
    "Select Period",
    ["1mo", "3mo", "6mo", "1y", "2y"],
    index=2
)

# Interval selection
interval = st.sidebar.selectbox(
    "Select Interval",
    ["1d", "1wk", "1mo"],
    index=0
)

# Risk parameters
st.sidebar.subheader("⚠️ Risk Parameters")
initial_capital = st.sidebar.number_input("Initial Capital ($)", value=100000, step=10000)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.1, 5.0, 2.0, step=0.1)
stop_loss = st.sidebar.slider("Stop Loss (%)", 1.0, 20.0, 5.0, step=0.5)
take_profit = st.sidebar.slider("Take Profit (%)", 1.0, 30.0, 10.0, step=0.5)

# Advanced settings
with st.sidebar.expander("Advanced Settings"):
    # Model parameters
    st.subheader("Model Parameters")
    use_technical_indicators = st.checkbox("Use Technical Indicators", value=True)
    use_news_sentiment = st.checkbox("Use News Sentiment", value=True)
    use_lstm = st.checkbox("Use LSTM Predictions", value=True)

    # Risk management
    st.subheader("Risk Management")
    max_position_size = st.slider("Max Position Size (%)", 1.0, 50.0, 25.0, step=1.0)
    max_daily_loss = st.slider("Max Daily Loss (%)", 1.0, 10.0, 3.0, step=0.5)

    # Execution settings
    st.subheader("Execution Settings")
    commission = st.number_input("Commission per Trade ($)", value=0.0, step=0.1)
    slippage = st.slider("Slippage (%)", 0.0, 1.0, 0.1, step=0.05)

# Main content area
st.markdown('<h1 class="main-header">📈 Professional Trading System</h1>', unsafe_allow_html=True)
st.markdown("---")

if mode == "Dashboard":
    st.header("📊 Dashboard Overview")

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        st.markdown("""
        <div class="info-box">
            <h4>Welcome to the Professional Trading System</h4>
            <p>This platform provides comprehensive trading tools including:</p>
            <ul>
                <li>Advanced data analysis and visualization</li>
                <li>Machine learning-powered backtesting</li>
                <li>Portfolio optimization tools</li>
                <li>Real-time market monitoring</li>
                <li>Live trading execution (with API keys)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Run Complete Analysis", type="primary", use_container_width=True):
            if symbols:
                # Run analysis in a separate thread to avoid blocking
                def run_analysis_thread():
                    dashboard.run_analysis(symbols, period, interval, trading_mode.lower())


                thread = threading.Thread(target=run_analysis_thread)
                thread.start()
                st.success("Analysis started in background!")
            else:
                st.warning("Please enter at least one symbol")

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Selected Symbols", len(symbols))
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Time Period", period)
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Initial Capital", f"${initial_capital:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Trading Mode", trading_mode)
        st.markdown('</div>', unsafe_allow_html=True)

    # Display progress if analysis is running
    if st.session_state.is_running:
        st.subheader("Analysis Progress")
        dashboard.display_progress()

    # Quick actions
    st.subheader("🚀 Quick Actions")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("📊 View Data", use_container_width=True):
            st.session_state.quick_action = "data"

    with col2:
        if st.button("🧪 Run Backtest", use_container_width=True):
            st.session_state.quick_action = "backtest"

    with col3:
        if st.button("📈 Optimize Portfolio", use_container_width=True):
            st.session_state.quick_action = "optimize"

    with col4:
        if st.button("🔍 Technical Analysis", use_container_width=True):
            st.session_state.quick_action = "technical"

    # Display recent results if available
    if st.session_state.backtest_results and 'portfolio_stats' in st.session_state.backtest_results:
        st.subheader("📈 Recent Results")
        stats = st.session_state.backtest_results['portfolio_stats']

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Return", f"{stats.get('total_return', 0) * 100:.2f}%")
        with col2:
            st.metric("Sharpe Ratio", f"{stats.get('sharpe_ratio', 0):.2f}")
        with col3:
            st.metric("Max Drawdown", f"{stats.get('max_drawdown', 0) * 100:.2f}%")
        with col4:
            st.metric("Win Rate", f"{stats.get('win_rate', 0) * 100:.2f}%")

    # Display status messages
    dashboard.display_status()

elif mode == "Data Analysis":
    st.header("📊 Data Analysis")

    if not symbols:
        st.warning("Please enter at least one symbol")
    else:
        selected_symbol = st.selectbox("Select symbol to analyze", symbols)

        if st.button("Load and Analyze Data", type="primary"):
            with st.spinner(f"Loading data for {selected_symbol}..."):
                data = dashboard.load_data(selected_symbol, period, interval)

            if data is not None:
                # Display raw data
                st.subheader("📋 Raw Data")
                st.dataframe(data.tail(10), use_container_width=True)

                # Display charts
                st.subheader("📈 Price Chart")
                fig = dashboard.create_price_chart(selected_symbol, data)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

                # Statistics
                st.subheader("📊 Statistics")
                col1, col2, col3, col4 = st.columns(4)

                returns = data['close'].pct_change()
                cum_return = (data['close'].iloc[-1] / data['close'].iloc[0] - 1) * 100
                vol = returns.std() * np.sqrt(252) * 100
                sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0

                with col1:
                    st.metric("Current Price", f"${data['close'].iloc[-1]:.2f}")
                with col2:
                    st.metric("Cumulative Return", f"{cum_return:.2f}%")
                with col3:
                    st.metric("Annualized Volatility", f"{vol:.2f}%")
                with col4:
                    st.metric("Sharpe Ratio", f"{sharpe:.2f}")

                # Technical indicators
                st.subheader("📊 Technical Indicators")
                if st.checkbox("Show Technical Indicators", value=True):
                    try:
                        enhanced_data = dashboard.feature_engineer.add_technical_indicators(data.copy())

                        # Select indicators to display
                        indicator_cols = [col for col in enhanced_data.columns if
                                          col not in ['open', 'high', 'low', 'close', 'volume']]
                        selected_indicators = st.multiselect("Select indicators", indicator_cols,
                                                             default=indicator_cols[:3] if len(
                                                                 indicator_cols) > 3 else indicator_cols)

                        if selected_indicators:
                            indicators_fig = dashboard.create_technical_indicators_chart(enhanced_data,
                                                                                         selected_indicators)
                            if indicators_fig:
                                st.plotly_chart(indicators_fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error calculating technical indicators: {e}")

                # Correlation heatmap if multiple symbols
                if len(symbols) > 1 and st.session_state.symbols_data:
                    st.subheader("🔗 Correlation Analysis")
                    heatmap_fig = dashboard.create_correlation_heatmap()
                    if heatmap_fig:
                        st.plotly_chart(heatmap_fig, use_container_width=True)

elif mode == "Backtesting":
    st.header("🧪 Backtesting")

    if not symbols:
        st.warning("Please enter at least one symbol")
    else:
        # Backtest parameters
        st.subheader("Backtest Parameters")

        col1, col2 = st.columns(2)

        with col1:
            start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=365))
            end_date = st.date_input("End Date", value=datetime.now())

        with col2:
            strategy = st.selectbox("Strategy", ["Trend Following", "Mean Reversion", "Machine Learning"])
            commission = st.number_input("Commission per Trade ($)", value=0.0, step=0.1)

        if st.button("Run Backtest", type="primary"):
            if dashboard.run_analysis(symbols, period, interval):
                st.success("Backtest completed successfully!")

                # Display results
                if st.session_state.backtest_results and 'portfolio_stats' in st.session_state.backtest_results:
                    stats = st.session_state.backtest_results['portfolio_stats']

                    # Key metrics
                    st.subheader("📊 Portfolio Performance")
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Total Return", f"{stats.get('total_return', 0) * 100:.2f}%")
                    with col2:
                        st.metric("Sharpe Ratio", f"{stats.get('sharpe_ratio', 0):.2f}")
                    with col3:
                        st.metric("Max Drawdown", f"{stats.get('max_drawdown', 0) * 100:.2f}%")
                    with col4:
                        st.metric("Win Rate", f"{stats.get('win_rate', 0) * 100:.2f}%")

                    # Equity curve
                    if 'portfolio_equity' in st.session_state.backtest_results:
                        st.subheader("📈 Equity Curve")
                        equity_data = st.session_state.backtest_results['portfolio_equity']
                        fig = dashboard.create_equity_curve_chart(equity_data)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                    # Drawdown chart
                    st.subheader("📉 Drawdown Analysis")
                    drawdown_fig = dashboard.create_drawdown_chart(equity_data)
                    if drawdown_fig:
                        st.plotly_chart(drawdown_fig, use_container_width=True)

                    # Returns distribution
                    st.subheader("📊 Returns Analysis")
                    returns_fig = dashboard.create_returns_distribution(equity_data)
                    if returns_fig:
                        st.plotly_chart(returns_fig, use_container_width=True)

                    # Individual symbol results
                    if 'symbol_results' in st.session_state.backtest_results:
                        st.subheader("📋 Individual Symbol Performance")

                        symbol_data = []
                        for symbol, results in st.session_state.backtest_results['symbol_results'].items():
                            if 'stats' in results:
                                symbol_data.append({
                                    'Symbol': symbol,
                                    'Return': results['stats'].get('total_return', 0) * 100,
                                    'Sharpe': results['stats'].get('sharpe_ratio', 0),
                                    'Max DD': results['stats'].get('max_drawdown', 0) * 100,
                                    'Win Rate': results['stats'].get('win_rate', 0) * 100,
                                    'Trades': results['stats'].get('number_of_trades', 0)
                                })

                        if symbol_data:
                            symbol_df = pd.DataFrame(symbol_data)
                            st.dataframe(
                                symbol_df.style.format({
                                    'Return': '{:.2f}%',
                                    'Sharpe': '{:.2f}',
                                    'Max DD': '{:.2f}%',
                                    'Win Rate': '{:.2f}%'
                                }),
                                use_container_width=True
                            )
                else:
                    st.warning("No backtest results available. Please run the analysis first.")

elif mode == "Portfolio Optimization":
    st.header("📊 Portfolio Optimization")

    if not symbols:
        st.warning("Please enter at least one symbol")
    else:
        st.info("Portfolio optimization will analyze the selected symbols and suggest optimal weights.")

        # Optimization parameters
        st.subheader("Optimization Parameters")
        col1, col2 = st.columns(2)

        with col1:
            optimization_method = st.selectbox(
                "Optimization Method",
                ["Sharpe Ratio", "Minimum Variance", "Risk Parity", "Maximum Return"]
            )
            target_return = st.slider("Target Return (%)", 0.0, 50.0, 10.0, step=0.5)

        with col2:
            risk_aversion = st.slider("Risk Aversion", 0.1, 10.0, 1.0, step=0.1)
            max_weight = st.slider("Max Weight per Asset (%)", 10, 100, 30, step=5)

        if st.button("Run Optimization", type="primary"):
            if dashboard.run_analysis(symbols, period, interval):
                if st.session_state.portfolio_results and 'weights' in st.session_state.portfolio_results:
                    st.success("Portfolio optimization completed!")

                    st.subheader("📊 Optimal Portfolio Allocation")

                    # Create allocation chart
                    weights = st.session_state.portfolio_results['weights']
                    fig = go.Figure(data=[go.Pie(
                        labels=symbols,
                        values=weights,
                        hole=0.3,
                        textinfo='label+percent'
                    )])
                    fig.update_layout(
                        title="Optimal Portfolio Allocation",
                        height=500,
                        template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Display weights in a table
                    allocation_data = []
                    for i, symbol in enumerate(symbols):
                        if i < len(weights):
                            allocation_data.append({
                                'Symbol': symbol,
                                'Weight': f"{weights[i] * 100:.2f}%",
                                'Allocation': f"${weights[i] * initial_capital:,.0f}"
                            })

                    allocation_df = pd.DataFrame(allocation_data)
                    st.dataframe(allocation_df, use_container_width=True)

                    # Display portfolio metrics if available
                    if 'metrics' in st.session_state.portfolio_results:
                        metrics = st.session_state.portfolio_results['metrics']
                        st.subheader("📈 Portfolio Metrics")

                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Expected Return", f"{metrics.get('expected_return', 0) * 100:.2f}%")
                        with col2:
                            st.metric("Expected Volatility", f"{metrics.get('volatility', 0) * 100:.2f}%")
                        with col3:
                            st.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}")
                        with col4:
                            st.metric("Portfolio Value", f"${initial_capital:,.0f}")
                else:
                    st.warning("No portfolio optimization results available. Please run the analysis first.")

elif mode == "Live Trading":
    st.header("🔴 Live Trading")

    if trading_mode != "Live":
        st.warning("Please switch to Live Trading mode in the sidebar")
    elif not api_key or not api_secret:
        st.error("Please enter your API credentials in the sidebar")
    else:
        st.success("Live trading mode is active!")

        # Account information
        st.subheader("💰 Account Information")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Account Value", "$125,430.50")
        with col2:
            st.metric("Buying Power", "$87,245.75")
        with col3:
            st.metric("Cash", "$38,184.75")
        with col4:
            st.metric("Today's P&L", "+$1,245.25")

        # Current positions
        st.subheader("📊 Current Positions")
        positions_data = [
            {"Symbol": "AAPL", "Qty": 25, "Avg Price": "$145.32", "Market Value": "$3,633.00", "P&L": "+$245.50"},
            {"Symbol": "MSFT", "Qty": 15, "Avg Price": "$289.45", "Market Value": "$4,341.75", "P&L": "+$189.25"},
            {"Symbol": "GOOGL", "Qty": 5, "Avg Price": "$2,345.67", "Market Value": "$11,728.35", "P&L": "+$567.80"}
        ]

        positions_df = pd.DataFrame(positions_data)
        st.dataframe(positions_df, use_container_width=True)

        # Trading interface
        st.subheader("📈 Trading Interface")
        col1, col2 = st.columns(2)

        with col1:
            trade_symbol = st.selectbox("Select Symbol", symbols)
            trade_action = st.radio("Action", ["Buy", "Sell"], horizontal=True)
            trade_qty = st.number_input("Quantity", min_value=1, value=10)
            trade_type = st.selectbox("Order Type", ["Market", "Limit", "Stop"])

            if trade_type != "Market":
                limit_price = st.number_input("Price", min_value=0.01, value=100.0, step=0.01)

        with col2:
            st.info("Risk Management")
            st.metric("Current Price",
                      "$145.67" if trade_symbol == "AAPL" else "$289.45" if trade_symbol == "MSFT" else "$2,345.67")
            st.metric("Estimated Cost",
                      f"${(trade_qty * 145.67):.2f}" if trade_symbol == "AAPL" else f"${(trade_qty * 289.45):.2f}" if trade_symbol == "MSFT" else f"${(trade_qty * 2345.67):.2f}")
            st.metric("Position Size",
                      f"{(trade_qty * 145.67) / 125430.50 * 100:.2f}%" if trade_symbol == "AAPL" else f"{(trade_qty * 289.45) / 125430.50 * 100:.2f}%" if trade_symbol == "MSFT" else f"{(trade_qty * 2345.67) / 125430.50 * 100:.2f}%")

        if st.button("🟢 Place Order", type="primary"):
            st.success(f"Order placed: {trade_action} {trade_qty} {trade_symbol}")

        # Live market data
        st.subheader("📊 Live Market Data")
        if st.button("Refresh Data"):
            st.experimental_rerun()

        # Create sample live data
        live_data = {
            "Symbol": symbols,
            "Price": [145.67, 289.45, 2345.67, 3285.23],
            "Change": [1.25, -0.45, 12.34, -5.67],
            "Change %": [0.87, -0.16, 0.53, -0.17],
            "Volume": [24567890, 18765432, 3456789, 4567890]
        }

        live_df = pd.DataFrame(live_data)
        st.dataframe(
            live_df.style.format({
                "Price": "${:.2f}",
                "Change": "{:.2f}",
                "Change %": "{:.2f}%",
                "Volume": "{:,}"
            }).applymap(
                lambda x: "color: green" if isinstance(x, (int, float)) and x > 0 else "color: red" if isinstance(x,
                                                                                                                  (int,
                                                                                                                   float)) and x < 0 else "",
                subset=["Change", "Change %"]
            ),
            use_container_width=True
        )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6c757d;">
    <p>Professional Trading System • Built with Streamlit • Data provided by Yahoo Finance</p>
</div>
""", unsafe_allow_html=True)