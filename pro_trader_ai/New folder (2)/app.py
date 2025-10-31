# app.py - ENHANCED STREAMLIT TRADING DASHBOARD (FIXED VERSION)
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
import threading
from typing import Dict, List, Optional, Any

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
    page_title="Enhanced Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .positive-value {
        color: green;
        font-weight: bold;
    }
    .negative-value {
        color: red;
        font-weight: bold;
    }
    .progress-container {
        background-color: #e0e0e0;
        border-radius: 10px;
        height: 20px;
        margin: 10px 0;
    }
    .progress-bar {
        height: 100%;
        border-radius: 10px;
        background-color: #1f77b4;
        transition: width 0.3s ease;
    }
    .step-indicator {
        padding: 10px;
        border-radius: 5px;
        margin: 5px;
        text-align: center;
        background-color: #2c3e50;
        color: white;
    }
    .step-active {
        background-color: #18bc9c;
        box-shadow: 0 0 10px #18bc9c;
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
        self.symbols_data = {}  # Store data for each symbol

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
        self.status_messages.append((formatted_message, level))
        # Keep only last 20 messages
        if len(self.status_messages) > 20:
            self.status_messages.pop(0)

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

    def run_analysis(self, symbols, period, interval):
        """Run complete analysis"""
        try:
            self.is_running = True
            self.current_step = 1
            self.symbols_data = {}  # Reset data

            # Step 1: Configuration
            self.add_status("Step 1: Configuring system...")
            self.config.SYMBOLS = symbols
            self.config.PERIOD = period
            self.config.INTERVAL = interval
            time.sleep(0.5)
            self.current_step = 2

            # Step 2: Data Loading
            self.add_status("Step 2: Loading data...")
            for symbol in symbols:
                data = self.load_data(symbol, period, interval)
                if data is not None:
                    self.symbols_data[symbol] = data
            time.sleep(0.5)
            self.current_step = 3

            # Step 3: Feature Engineering
            self.add_status("Step 3: Engineering features...")
            for symbol, data in self.symbols_data.items():
                enhanced_data = self.feature_engineer.add_technical_indicators(data.copy())
                self.symbols_data[symbol] = enhanced_data
            time.sleep(0.5)
            self.current_step = 4

            # Step 4: Initialize System
            self.add_status("Step 4: Initializing trading system...")
            if not self.initialize_system():
                return False
            time.sleep(0.5)
            self.current_step = 5

            # Step 5: Backtesting
            self.add_status("Step 5: Running backtest...")
            self.backtest_results = self.trading_system.run_full_backtest()
            time.sleep(1)
            self.current_step = 6

            # Step 6: Portfolio Optimization
            self.add_status("Step 6: Running portfolio optimization...")
            self.portfolio_results = self.trading_system.optimize_portfolio_allocation()

            self.add_status("Analysis completed successfully!")
            self.current_step = 7
            self.is_running = False
            return True

        except Exception as e:
            self.add_status(f"Error during analysis: {e}", "error")
            self.is_running = False
            return False

    def display_status(self):
        """Display status messages"""
        if self.status_messages:
            with st.expander("Status Log", expanded=False):
                for message, level in self.status_messages[-10:]:  # Show last 10 messages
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
        progress = self.current_step / 7.0 if self.current_step > 0 else 0

        st.markdown(f"""
        <div class="progress-container">
            <div class="progress-bar" style="width: {progress * 100}%"></div>
        </div>
        <div style="text-align: center; margin-bottom: 20px;">
            <strong>{steps[min(self.current_step, 6)]}</strong> ({int(progress * 100)}%)
        </div>
        """, unsafe_allow_html=True)

        # Step indicators
        cols = st.columns(7)
        for i, step in enumerate(steps[:7]):
            with cols[i]:
                css_class = "step-indicator step-active" if i < self.current_step else "step-indicator"
                st.markdown(f'<div class="{css_class}">{i + 1}</div>', unsafe_allow_html=True)
                st.caption(step)

    def create_equity_curve_chart(self, equity_data):
        """Create equity curve chart"""
        if not equity_data:
            return None

        # Convert string keys to datetime if needed
        if isinstance(list(equity_data.keys())[0], str):
            dates = [datetime.strptime(d, '%Y-%m-%d %H:%M:%S') if ' ' in d else datetime.strptime(d, '%Y-%m-%d')
                     for d in equity_data.keys()]
        else:
            dates = list(equity_data.keys())

        values = list(equity_data.values())

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=values,
            mode='lines',
            name='Portfolio Equity',
            line=dict(color='#1f77b4', width=3)
        ))

        fig.update_layout(
            title="Portfolio Equity Curve",
            xaxis_title="Date",
            yaxis_title="Equity ($)",
            height=500,
            template="plotly_white"
        )

        return fig

    def create_drawdown_chart(self, equity_data):
        """Create drawdown chart"""
        if not equity_data:
            return None

        # Convert to pandas Series
        if isinstance(equity_data, dict):
            equity_series = pd.Series(equity_data)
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
            height=400,
            template="plotly_white"
        )

        return fig

    def create_returns_distribution(self, equity_data):
        """Create returns distribution chart"""
        if not equity_data:
            return None

        # Convert to pandas Series
        if isinstance(equity_data, dict):
            equity_series = pd.Series(equity_data)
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
            height=400,
            template="plotly_white"
        )

        return fig

    def create_correlation_heatmap(self, symbols_data=None):
        """Create correlation heatmap"""
        if symbols_data is None:
            symbols_data = self.symbols_data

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
            colorbar=dict(title="Correlation")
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


# Initialize the dashboard
dashboard = TradingDashboard()

# Sidebar
st.sidebar.title("📊 Trading System Configuration")

# Mode selection
mode = st.sidebar.radio("Select Mode", [
    "Dashboard",
    "Data Analysis",
    "Backtesting",
    "Portfolio Optimization",
    "Live Monitoring"
])

# Symbol selection
st.sidebar.subheader("Symbol Selection")
symbols_input = st.sidebar.text_input("Enter symbols (comma-separated)", "AAPL,MSFT,GOOGL,AMZN")
symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]

# Time period selection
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
st.sidebar.subheader("Risk Parameters")
initial_capital = st.sidebar.number_input("Initial Capital ($)", value=100000, step=10000)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.1, 5.0, 2.0, step=0.1)
stop_loss = st.sidebar.slider("Stop Loss (%)", 1.0, 20.0, 5.0, step=0.5)
take_profit = st.sidebar.slider("Take Profit (%)", 1.0, 30.0, 10.0, step=0.5)

# Main content area
st.markdown('<h1 class="main-header">📈 Enhanced Trading System</h1>', unsafe_allow_html=True)
st.markdown("---")

if mode == "Dashboard":
    st.header("Dashboard Overview")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.info("""
        Welcome to the Enhanced Trading System Dashboard. This platform provides:
        - Comprehensive data analysis and visualization
        - Advanced backtesting capabilities
        - Portfolio optimization tools
        - Real-time market monitoring
        - Machine learning-powered signals
        """)

        if st.button("🚀 Run Complete Analysis", type="primary", use_container_width=True):
            if symbols:
                # Run analysis in a separate thread to avoid blocking
                def run_analysis_thread():
                    dashboard.run_analysis(symbols, period, interval)


                thread = threading.Thread(target=run_analysis_thread)
                thread.start()
                st.success("Analysis started in background!")
            else:
                st.warning("Please enter at least one symbol")

    with col2:
        st.metric("Selected Symbols", len(symbols))
        st.metric("Time Period", period)
        st.metric("Initial Capital", f"${initial_capital:,.0f}")

    # Display progress if analysis is running
    if dashboard.is_running:
        st.subheader("Analysis Progress")
        dashboard.display_progress()

    # Display status messages
    dashboard.display_status()

    # Quick actions
    st.subheader("Quick Actions")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📊 View Data", use_container_width=True):
            st.session_state.quick_action = "data"

    with col2:
        if st.button("🧪 Run Backtest", use_container_width=True):
            st.session_state.quick_action = "backtest"

    with col3:
        if st.button("📈 Optimize Portfolio", use_container_width=True):
            st.session_state.quick_action = "optimize"

elif mode == "Data Analysis":
    st.header("Data Analysis")

    if not symbols:
        st.warning("Please enter at least one symbol")
    else:
        selected_symbol = st.selectbox("Select symbol to analyze", symbols)

        if st.button("Load and Analyze Data"):
            with st.spinner(f"Loading data for {selected_symbol}..."):
                data = dashboard.load_data(selected_symbol, period, interval)

            if data is not None:
                # Display raw data
                st.subheader("Raw Data")
                st.dataframe(data.tail(10), use_container_width=True)

                # Display charts
                st.subheader("Price Chart")
                fig = make_subplots(
                    rows=2, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.1,
                    subplot_titles=('Price', 'Volume'),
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

                st.plotly_chart(fig, use_container_width=True)

                # Technical indicators
                st.subheader("Technical Indicators")
                if st.checkbox("Show Technical Indicators"):
                    try:
                        enhanced_data = dashboard.feature_engineer.add_technical_indicators(data.copy())

                        # Select indicators to display
                        indicator_cols = [col for col in enhanced_data.columns if
                                          col not in ['open', 'high', 'low', 'close', 'volume']]
                        selected_indicators = st.multiselect("Select indicators", indicator_cols,
                                                             default=indicator_cols[:3])

                        if selected_indicators:
                            fig_indicators = make_subplots(
                                rows=len(selected_indicators) + 1, cols=1,
                                shared_xaxes=True,
                                vertical_spacing=0.05,
                                subplot_titles=['Price'] + selected_indicators
                            )

                            # Price
                            fig_indicators.add_trace(
                                go.Candlestick(
                                    x=enhanced_data.index,
                                    open=enhanced_data['open'],
                                    high=enhanced_data['high'],
                                    low=enhanced_data['low'],
                                    close=enhanced_data['close'],
                                    name='Price'
                                ),
                                row=1, col=1
                            )

                            # Indicators
                            for i, indicator in enumerate(selected_indicators, 2):
                                fig_indicators.add_trace(
                                    go.Scatter(
                                        x=enhanced_data.index,
                                        y=enhanced_data[indicator],
                                        name=indicator,
                                        line=dict(width=2)
                                    ),
                                    row=i, col=1
                                )

                            fig_indicators.update_layout(
                                height=200 * (len(selected_indicators) + 1),
                                showlegend=False,
                                xaxis_rangeslider_visible=False,
                                template="plotly_white"
                            )

                            st.plotly_chart(fig_indicators, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error calculating technical indicators: {e}")

                # Statistics
                st.subheader("Statistics")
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

                # Correlation heatmap if multiple symbols
                if len(symbols) > 1:
                    st.subheader("Correlation Analysis")
                    heatmap_fig = dashboard.create_correlation_heatmap()
                    if heatmap_fig:
                        st.plotly_chart(heatmap_fig, use_container_width=True)

elif mode == "Backtesting":
    st.header("Backtesting")

    if not symbols:
        st.warning("Please enter at least one symbol")
    else:
        # Backtest parameters
        st.subheader("Backtest Parameters")

        if st.button("Run Backtest", type="primary"):
            if dashboard.run_analysis(symbols, period, interval):
                st.success("Backtest completed successfully!")

                # Display results
                if dashboard.backtest_results and 'portfolio_stats' in dashboard.backtest_results:
                    stats = dashboard.backtest_results['portfolio_stats']

                    # Key metrics
                    st.subheader("Portfolio Performance")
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
                    if 'portfolio_equity' in dashboard.backtest_results:
                        st.subheader("Equity Curve")
                        equity_data = dashboard.backtest_results['portfolio_equity']
                        fig = dashboard.create_equity_curve_chart(equity_data)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                    # Drawdown chart
                    st.subheader("Drawdown Analysis")
                    drawdown_fig = dashboard.create_drawdown_chart(equity_data)
                    if drawdown_fig:
                        st.plotly_chart(drawdown_fig, use_container_width=True)

                    # Returns distribution
                    st.subheader("Returns Analysis")
                    returns_fig = dashboard.create_returns_distribution(equity_data)
                    if returns_fig:
                        st.plotly_chart(returns_fig, use_container_width=True)

                    # Individual symbol results
                    if 'symbol_results' in dashboard.backtest_results:
                        st.subheader("Individual Symbol Performance")

                        symbol_data = []
                        for symbol, results in dashboard.backtest_results['symbol_results'].items():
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
    st.header("Portfolio Optimization")

    if not symbols:
        st.warning("Please enter at least one symbol")
    else:
        st.info("Portfolio optimization will analyze the selected symbols and suggest optimal weights.")

        if st.button("Run Optimization", type="primary"):
            if dashboard.run_analysis(symbols, period, interval):
                if dashboard.portfolio_results and 'weights' in dashboard.portfolio_results:
                    st.success("Portfolio optimization completed!")

                    st.subheader("Optimal Portfolio Allocation")

                    # Create allocation chart
                    weights = dashboard.portfolio_results['weights']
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
                    if 'metrics' in dashboard.portfolio_results:
                        metrics = dashboard.portfolio_results['metrics']
                        st.subheader("Portfolio Metrics")

                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            st.metric("Expected Return", f"{metrics.get('expected_return', 0) * 100:.2f}%")
                        with col2:
                            st.metric("Volatility", f"{metrics.get('volatility', 0) * 100:.2f}%")
                        with col3:
                            st.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}")
                        with col4:
                            st.metric("Diversification Ratio", f"{metrics.get('diversification_ratio', 0):.2f}")
                else:
                    st.warning("No portfolio optimization results available. Please run the analysis first.")

elif mode == "Live Monitoring":
    st.header("Live Market Monitoring")

    st.warning("""
    **Important:** Live trading is currently disabled in the configuration for safety reasons.
    Enable it only after thorough testing and when you have valid API keys.
    """)

    # Real-time data display
    if symbols:
        selected_symbol = st.selectbox("Select symbol to monitor", symbols)

        if st.button("Refresh Market Data"):
            with st.spinner(f"Loading market data for {selected_symbol}..."):
                data = dashboard.load_data(selected_symbol, "1d", "1d")

                if data is not None and not data.empty:
                    latest = data.iloc[-1]

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Price", f"${latest['close']:.2f}")
                    with col2:
                        change = latest['close'] - data['close'].iloc[-2] if len(data) > 1 else 0
                        pct_change = (change / data['close'].iloc[-2]) * 100 if len(data) > 1 else 0
                        st.metric("Change", f"{change:.2f}", f"{pct_change:.2f}%")
                    with col3:
                        st.metric("High", f"${latest['high']:.2f}")
                    with col4:
                        st.metric("Low", f"${latest['low']:.2f}")

                    # Mini chart
                    st.subheader("Recent Price Action")
                    fig = go.Figure()
                    fig.add_trace(go.Candlestick(
                        x=data.index[-20:],  # Last 20 periods
                        open=data['open'].tail(20),
                        high=data['high'].tail(20),
                        low=data['low'].tail(20),
                        close=data['close'].tail(20),
                        name=selected_symbol
                    ))
                    fig.update_layout(
                        height=300,
                        xaxis_rangeslider_visible=False,
                        template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Enhanced Trading System • Built with Streamlit • Professional Algorithmic Trading Platform</p>
</div>
""", unsafe_allow_html=True)

# Display status in all modes
dashboard.display_status()