# setup_env.py - ENVIRONMENT SETUP SCRIPT
import os
import sys
import subprocess
from pathlib import Path


def setup_environment():
    """Set up the trading system environment"""
    print("Setting up Enhanced Trading System environment...")

    # Create necessary directories
    directories = [
        "out_pro_trader",
        "cache",
        "model_registry",
        "data",
        "logs"
    ]

    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"Created directory: {directory}")

    # Create .env file if it doesn't exist
    env_file = Path(".env")
    if not env_file.exists():
        with open(env_file, "w") as f:
            f.write("# Trading System Environment Variables\n")
            f.write("# ALPACA_API_KEY=your_alpaca_api_key_here\n")
            f.write("# ALPACA_SECRET_KEY=your_alpaca_secret_key_here\n")
            f.write("# ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key_here\n")
            f.write("# FINNHUB_API_KEY=your_finnhub_key_here\n")
            f.write("# POLYGON_API_KEY=your_polygon_key_here\n")
        print("Created .env template file. Please update with your API keys.")

    # Install requirements
    print("Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    # Download NLTK data
    try:
        import nltk
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("Downloaded NLTK data files")
    except Exception as e:
        print(f"Error downloading NLTK data: {e}")

    print("Environment setup completed successfully!")
    print("Next steps:")
    print("1. Update the .env file with your API keys")
    print("2. Run: python run.py --mode=backtest --env=development")


if __name__ == "__main__":
    setup_environment()