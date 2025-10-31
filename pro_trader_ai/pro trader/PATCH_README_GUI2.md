GUI + Full Feature Patch Notes
----------------------------------

Files added:
- ui_app.py: Streamlit GUI app (controls for backtest + mock live)
- model_training.py: safe training utilities (TimeSeriesSplit, EarlyStopper, checkpoint)
- backtester_parallel.py: run symbol backtests in parallel
- tests/test_integration.py: simple pytest integration tests

How to run locally:
1. Create venv and install requirements (ensure streamlit, pytest installed):
   pip install -r requirements.txt
   pip install streamlit pytest

2. Run tests:
   pytest -q tests/test_integration.py

3. Run UI (requires streamlit):
   streamlit run ui_app.py

4. Run parallel backtests:
   python -c "from backtester_parallel import run_parallel; run_parallel(['AAPL','MSFT'], '6mo')"

Notes:
- I could not run external network installs here; you must install the required packages locally.
- I added model training safety primitives; integrate them into your training pipeline as needed.
- The Streamlit UI launches your existing run.py backtest in background; logs are written to ui_backtest.log.
