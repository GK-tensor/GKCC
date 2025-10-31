# ui_app.py - Streamlit GUI for Pro Trader AI
import os, time, json, threading
try:
    import streamlit as st
    import pandas as pd
    import plotly.express as px
except Exception:
    st = None

from monitor import TradingDashboard

def run_backtest(symbols, period, benchmark):
    # Launch the CLI backtest in a thread to avoid blocking Streamlit
    import subprocess, sys, shlex, os
    cmd = f"{sys.executable} run.py --mode backtest --symbols {','.join(symbols)} --period {period}"
    # run in background - write logs to file
    logf = os.path.join(os.getcwd(), "ui_backtest.log")
    with open(logf, "a", encoding="utf-8") as fh:
        fh.write(f"Running: {cmd}\n")
    subprocess.Popen(shlex.split(cmd), stdout=open(logf, "a"), stderr=open(logf, "a"), cwd=os.getcwd())

def main():
    if st is None:
        print("Streamlit not installed. Run UI via: streamlit run ui_app.py after installing requirements.")
        return

    st.set_page_config(page_title="Pro Trader AI - GUI", layout="wide")
    st.title("Pro Trader AI — GUI")
    col1, col2 = st.columns([1,3])

    with col1:
        st.header("Controls")
        symbols = st.text_input("Symbols (comma separated)", value="AAPL,MSFT")
        period = st.selectbox("Backtest period", ["1mo","3mo","6mo","1y","2y"], index=2)
        benchmark = st.text_input("Benchmark", value="SPY")
        if st.button("Run Backtest"):
            syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
            st.info(f"Starting backtest for: {', '.join(syms)}")
            run_backtest(syms, period, benchmark)
            st.success("Backtest started in background. Check logs in project folder.")

        st.markdown("---")
        st.header("Live (Mock)")
        if "live_running" not in st.session_state:
            st.session_state.live_running = False
        if st.button("Start Live (Mock)"):
            st.session_state.live_running = True
            st.success("Mock live started (no real orders will be sent unless you disable paper mode).")
        if st.button("Stop Live (Mock)"):
            st.session_state.live_running = False
            st.info("Mock live stopped.")

        st.markdown("---")
        st.header("Monitoring")
        if st.button("Open Monitoring Dashboard"):
            st.experimental_rerun()

    with col2:
        st.header("Latest Metrics")
        dash = TradingDashboard()
        metrics = dash.get_metrics()
        if metrics:
            dfm = pd.DataFrame(metrics[-200:])[["ts","name","value"]] if len(metrics)>0 else pd.DataFrame()
            st.dataframe(dfm.tail(200))
        else:
            st.write("No metrics written yet.")

        st.header("Alerts")
        alerts = dash.get_alerts()
        if alerts:
            dfa = pd.DataFrame(alerts[-200:])
            st.dataframe(dfa.tail(200))
        else:
            st.write("No alerts yet.")

        st.header("Equity Preview")
        # try to show last equity entries from metrics
        eq_vals = [m.get("value") for m in metrics if m.get("name") in ("equity","portfolio_equity","net_equity")]
        if eq_vals:
            st.line_chart(pd.Series(eq_vals))
        else:
            st.write("No equity metrics available yet.")

if __name__ == "__main__":
    main()
