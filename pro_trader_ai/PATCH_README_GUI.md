
Pro Trader AI - GUI readiness patch
----------------------------------
What I changed:
- pipeline.py: use initial_equity when constructing EnhancedBacktester to match updated constructor name.
- features.py: added _shift_indicators and shift feature columns by 1 to avoid lookahead bias.
- monitor.py: added TradingDashboard class (Streamlit-compatible) for basic monitoring and metrics display.
- safe_broker.py: if absent, added a MockBroker with simple idempotent order_store persistence.
- data.py: added cache helpers and timezone normalization for dataframes to avoid tz-related bugs.
- launch_dashboard.py: simple launcher for the TradingDashboard.

Next steps locally:
1. Install dependencies: pip install -r requirements.txt (ensure streamlit, pandas, plotly installed for dashboard)
2. Run backtest: python run.py --mode backtest --symbols AAPL --period 6mo
3. Launch dashboard (if streamlit is installed): streamlit run launch_dashboard.py

Notes:
- I made non-destructive patches; keep a copy of your project before replacing files.
- This is a first pass: further improvements (parallel backtesting, advanced caching, robust model retraining) are recommended.
