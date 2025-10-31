# app.py
import json
import pathlib
import time

import numpy as np
import pandas as pd
import streamlit as st

from backtest_realistic import RealisticBacktester, BacktestConfig

st.set_page_config(page_title="Pro Trader AI", layout="wide")

OUTDIR = pathlib.Path("out_pro_trader")
OUTDIR.mkdir(parents=True, exist_ok=True)

st.title("📈 Pro Trader AI — Dashboard")

tabs = st.tabs(["Backtest", "Signals", "Live (paper)", "Settings"])

with tabs[3]:
    st.subheader("Settings")
    colA, colB, colC, colD = st.columns(4)
    with colA:
        initial_equity = st.number_input("Initial Equity", 10_000, 10_000_000, 100_000, step=10_000)
    with colB:
        fee_bps = st.number_input("Fee (bps)", 0.0, 50.0, 3.0, step=0.5)
        slippage_bps = st.number_input("Slippage (bps)", 0.0, 50.0, 1.0, step=0.5)
    with colC:
        pos_max = st.slider("Max Position", 0.05, 1.0, 0.25, 0.05)
        leverage = st.slider("Max Leverage", 0.5, 5.0, 1.0, 0.5)
    with colD:
        delay_exec = st.checkbox("Delay Execution (next bar)", value=True)
        use_sl = st.checkbox("Use Stop-Loss (close-based)", value=False)
        stop_loss = st.slider("Stop-Loss %", 0.01, 0.2, 0.05, 0.01, disabled=not use_sl)
        use_tp = st.checkbox("Use Take-Profit (close-based)", value=False)
        take_profit = st.slider("Take-Profit %", 0.02, 0.5, 0.10, 0.02, disabled=not use_tp)

    cfg = BacktestConfig(
        initial_equity=initial_equity,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        pos_max=pos_max,
        leverage=leverage,
        delay_execution=delay_exec,
        use_stop_loss=use_sl,
        stop_loss=stop_loss,
        use_take_profit=use_tp,
        take_profit=take_profit,
    )
    st.success("Settings loaded.")

with tabs[0]:
    st.subheader("Backtest")
    col1, col2, col3 = st.columns([2,1,1])
    with col1:
        symbol = st.text_input("Symbol", "AAPL")
        data_path = st.text_input("Prices CSV (optional)", "")
        sig_path = st.text_input("Signals CSV (optional)", "")
    with col2:
        run_btn = st.button("Run Backtest", type="primary")
    with col3:
        st.caption("Tip: If you leave CSVs blank, this page expects that your pipeline wrote files into `out_pro_trader/`.")

    if run_btn:
        # Load from pipeline outputs if paths not provided
        if data_path.strip():
            prices = pd.read_csv(data_path, parse_dates=True, index_col=0)
        else:
            # Expect a file like out_pro_trader/AAPL_prices.csv
            pfile = OUTDIR / f"{symbol}_prices.csv"
            if not pfile.exists():
                st.error(f"Missing {pfile}. Point me to your prices CSV or export it before backtest.")
                st.stop()
            prices = pd.read_csv(pfile, parse_dates=True, index_col=0)

        if sig_path.strip():
            signals = pd.read_csv(sig_path, parse_dates=True, index_col=0)
        else:
            sfile = OUTDIR / f"{symbol}_signals.csv"
            if not sfile.exists():
                st.error(f"Missing {sfile}. Point me to your signals CSV or export it before backtest.")
                st.stop()
            signals = pd.read_csv(sfile, parse_dates=True, index_col=0)

        bt = RealisticBacktester(cfg)
        res = bt.run(prices, signals, symbol=symbol)

        st.success("Backtest complete.")

        colA, colB, colC = st.columns(3)
        with colA:
            st.metric("Total Return", f"{res['results']['total_return']*100:,.2f}%")
            st.metric("Max Drawdown", f"{res['results']['max_drawdown']*100:,.2f}%")
        with colB:
            st.metric("Ann. Return", f"{res['results']['annualized_return']*100:,.2f}%")
            st.metric("Volatility", f"{res['results']['volatility']*100:,.2f}%")
        with colC:
            st.metric("Sharpe", f"{res['results']['sharpe_ratio']:.2f}")
            st.metric("Sortino", f"{res['results']['sortino_ratio']:.2f}")

        eq = res["series"]["equity"].rename("equity").to_frame()
        dd = (res["series"]["drawdown"] * 100.0).rename("drawdown_%").to_frame()
        pos = res["series"]["position"].rename("position").to_frame()

        st.line_chart(eq)
        st.line_chart(dd)
        st.area_chart(pos)

        # Save outputs
        eq_out = OUTDIR / f"{symbol}_equity.csv"
        dd_out = OUTDIR / f"{symbol}_drawdown.csv"
        pos_out = OUTDIR / f"{symbol}_positions.csv"
        eq.to_csv(eq_out)
        dd.to_csv(dd_out)
        pos.to_csv(pos_out)
        st.caption(f"Saved: {eq_out.name}, {dd_out.name}, {pos_out.name}")

with tabs[1]:
    st.subheader("Signals")
    st.caption("If your pipeline saves signals to out_pro_trader/<SYMBOL>_signals.csv, they’ll show here.")
    sym = st.text_input("Symbol (view signals)", "AAPL", key="sig_sym")
    sfile = OUTDIR / f"{sym}_signals.csv"
    if sfile.exists():
        sigs = pd.read_csv(sfile, parse_dates=True, index_col=0)
        st.dataframe(sigs.tail(200))
    else:
        st.info(f"No signals file found at {sfile}")

with tabs[2]:
    st.subheader("Live (paper)")
    st.caption("Stub controls. Wire these to your broker execution module.")
    c1, c2 = st.columns(2)
    start = c1.button("▶️ Start Paper Trading")
    stop = c2.button("⏹ Stop")
    status_placeholder = st.empty()

    if start:
        status_placeholder.success("Paper trading loop would start here (connect to your live executor).")
    if stop:
        status_placeholder.warning("Paper trading stopped.")
