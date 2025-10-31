import yfinance as yf
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_yfinance():
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN"]

    for symbol in symbols:
        try:
            print(f"Testing {symbol}...")
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="6mo", interval="1d")

            if df.empty:
                print(f"❌ No data for {symbol}")
            else:
                print(f"✅ {symbol}: {len(df)} rows from {df.index.min()} to {df.index.max()}")
                print(f"   Columns: {df.columns.tolist()}")
                print(f"   Sample data:\n{df.tail(2)}")

        except Exception as e:
            print(f"❌ Error loading {symbol}: {e}")


if __name__ == "__main__":
    test_yfinance()