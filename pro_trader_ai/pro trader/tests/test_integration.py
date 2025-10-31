# tests/test_integration.py - simple tests for core modules
import os, sys, pytest
from data import DataLoader
from backtest import EnhancedBacktester

def test_synthetic_data_loader():
    loader = DataLoader(period='1y', interval='1d')
    df = loader.get_history('TEST')
    assert df is not None and len(df) > 10
    assert 'close' in df.columns

def test_backtester_runs_synthetic():
    loader = DataLoader(period='1y', interval='1d')
    df = loader.get_history('TEST')
    # create simple signals: buy (1) for entire period
    s = df['close'].copy().pct_change().fillna(0.0)
    signals = s.apply(lambda x: 1 if True else 0)
    bt = EnhancedBacktester(initial_equity=100000)
    res = bt.backtest(df[['close']].rename(columns={'close':'close'}), signals=signals)
    assert 'metrics' in res and 'results_df' in res
