# run.py - FIXED VERSION with better error handling
import logging
from typing import List
import pandas as pd
import numpy as np
from datetime import datetime
import argparse
import warnings
import json
import os
import traceback

# Import enhanced modules
from config import Config
from integrate import EnhancedTradingSystem

warnings.filterwarnings('ignore')

# Configure more detailed logging
logging.basicConfig(
    level=logging.DEBUG,  # Changed to DEBUG for more details
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_trading_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Add this to your run.py after the imports
def debug_data_loading():
    """Debug data loading for symbols"""
    from data import DataLoader

    symbols = ["AAPL", "MSFT", "AMD", "NVDA"]
    loader = DataLoader(period="1y", interval="1d")

    for symbol in symbols:
        try:
            df = loader.load_prices(symbol)
            if df is None or df.empty:
                print(f"❌ No data for {symbol}")
            else:
                print(f"✅ {symbol}: {len(df)} rows from {df.index.min()} to {df.index.max()}")
                print(f"   Columns: {df.columns.tolist()}")
        except Exception as e:
            print(f"❌ Error loading {symbol}: {e}")


# Call this in your main function before running backtest
#debug_data_loading()

def run_backtest(config_path: str = None, symbols: List[str] = None, period: str = None):
    """SYNCHRONOUS backtest"""
    logger.info("Starting enhanced backtest...")

    try:
        # Load configuration
        config = Config()
        if config_path and os.path.exists(config_path):
            config = Config.load(config_path)
            logger.info(f"Loaded config from {config_path}")

        if symbols:
            config.SYMBOLS = symbols
            logger.info(f"Set symbols to: {symbols}")

        if period:
            config.PERIOD = period
            logger.info(f"Set period to: {period}")

        # Initialize integrated trading system
        logger.info("Initializing EnhancedTradingSystem...")
        trading_system = EnhancedTradingSystem(config)

        # Run backtest - SYNC call
        logger.info("Starting backtest...")
        results = trading_system.run_full_backtest()
        logger.info("Backtest completed successfully")

        # Print summary to console
        print("\n" + "=" * 50)
        print("BACKTEST RESULTS SUMMARY")
        print("=" * 50)

        if results and isinstance(results, dict):
            for symbol, result in results.items():
                if 'metrics' in result:
                    metrics = result['metrics']
                    print(f"\n{symbol}:")
                    print(f"  Total Return: {metrics.get('total_return', 0) * 100:.2f}%")
                    print(f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
                    print(f"  Max Drawdown: {metrics.get('max_drawdown', 0) * 100:.2f}%")
                    print(f"  Win Rate: {metrics.get('win_rate', 0) * 100:.2f}%")

        # Also save to JSON file
        if results:
            with open('backtest_results.json', 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nDetailed results saved to backtest_results.json")

        return results

    except Exception as e:
        logger.error(f"Error in run_backtest: {e}")
        logger.error(traceback.format_exc())
        raise


def run_live_trading(config_path: str = None):
    """SYNCHRONOUS live trading - DISABLED"""
    logger.info("Live trading is currently disabled. Enable it in config when you have API keys.")
    return {}


def optimize_portfolio(config_path: str = None):
    """SYNCHRONOUS portfolio optimization"""
    logger.info("Running portfolio optimization...")

    try:
        config = Config()
        if config_path and os.path.exists(config_path):
            config = Config.load(config_path)

        trading_system = EnhancedTradingSystem(config)
        result = trading_system.optimize_portfolio_allocation()

        if result and 'weights' in result:
            logger.info("=== PORTFOLIO OPTIMIZATION RESULTS ===")
            for i, symbol in enumerate(config.SYMBOLS):
                if i < len(result['weights']):
                    weight = result['weights'][i]
                    logger.info(f"{symbol}: {weight * 100:.2f}%")
        return result

    except Exception as e:
        logger.error(f"Error in optimize_portfolio: {e}")
        logger.error(traceback.format_exc())
        raise


def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="Enhanced Trading System")
    parser.add_argument('--mode', type=str, default='backtest',
                        choices=['backtest', 'live', 'optimize'],
                        help='Operation mode')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--symbols', type=str, nargs='+',
                        help='Symbols to process')
    parser.add_argument('--period', type=str, default=None,
                        help='Override period')
    parser.add_argument('--env', type=str, default='development',
                        choices=['development', 'staging', 'production'],
                        help='Environment mode')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode')

    args = parser.parse_args()

    # Set debug level if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug mode enabled")

    try:
        if args.mode == 'backtest':
            logger.info(f"Starting backtest with symbols: {args.symbols}, period: {args.period}")
            results = run_backtest(args.config, args.symbols, args.period)
            if results and 'portfolio_stats' in results:
                # Convert all numpy types to native Python types for JSON serialization
                portfolio_stats = {}
                for key, value in results['portfolio_stats'].items():
                    if hasattr(value, 'item'):  # numpy types
                        portfolio_stats[key] = value.item()
                    else:
                        portfolio_stats[key] = value

                # Convert equity curve to dict with STRING keys (not Timestamp objects)
                equity_series = results.get('portfolio_equity', pd.Series())
                equity_dict = {}
                for timestamp, value in equity_series.items():
                    # Convert Timestamp to string
                    timestamp_str = str(timestamp)
                    equity_dict[timestamp_str] = float(value)

                # Prepare data for dashboard
                dashboard_data = {
                    'portfolio_stats': portfolio_stats,
                    'portfolio_equity': equity_dict,
                    'symbol_results': {}
                }

                # Add symbol results if available
                if 'symbol_results' in results:
                    for symbol, symbol_data in results['symbol_results'].items():
                        if 'stats' in symbol_data and 'equity_curve' in symbol_data:
                            # Convert symbol stats
                            symbol_stats = {}
                            for key, value in symbol_data['stats'].items():
                                if hasattr(value, 'item'):
                                    symbol_stats[key] = value.item()
                                else:
                                    symbol_stats[key] = value

                            # Convert symbol equity curve with string keys
                            symbol_equity = {}
                            for timestamp, value in symbol_data['equity_curve'].items():
                                timestamp_str = str(timestamp)
                                symbol_equity[timestamp_str] = float(value)

                            dashboard_data['symbol_results'][symbol] = {
                                'stats': symbol_stats,
                                'equity_curve': symbol_equity
                            }

                # Save to JSON
                with open('backtest_results.json', 'w') as f:
                    json.dump(dashboard_data, f, indent=2)

                logger.info(f"Results saved to backtest_results.json")
        elif args.mode == 'live':
            logger.info("Starting live trading (disabled)")
            run_live_trading(args.config)
        elif args.mode == 'optimize':
            logger.info("Starting portfolio optimization")
            optimize_portfolio(args.config)
        else:
            logger.error(f"Unknown mode: {args.mode}")

    except Exception as e:
        logger.error(f"Error in {args.mode} mode: {e}")
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()