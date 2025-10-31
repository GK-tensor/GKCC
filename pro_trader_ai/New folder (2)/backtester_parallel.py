# backtester_parallel.py - utility to run backtests for multiple symbols in parallel
import multiprocessing as mp, os, traceback, json
from typing import List
def _run_one(args):
    symbol, period = args
    try:
        cmd = f"{os.sys.executable} run.py --mode backtest --symbols {symbol} --period {period}"
        os.system(cmd)
        return {"symbol": symbol, "status": "ok"}
    except Exception as e:
        return {"symbol": symbol, "status": "error", "error": str(e), "traceback": traceback.format_exc()}

def run_parallel(symbols: List[str], period: str = "6mo", workers: int = None):
    workers = workers or max(1, min(len(symbols), mp.cpu_count()-1))
    with mp.Pool(workers) as pool:
        args = [(s, period) for s in symbols]
        res = pool.map(_run_one, args)
    return res
