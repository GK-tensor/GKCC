# setup.py - NEW FILE FOR PACKAGE MANAGEMENT
from setuptools import setup, find_packages

setup(
    name="enhanced_trading_system",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "yfinance>=0.1.70",
        "scikit-learn>=1.0.0",
        "xgboost>=1.5.0",
        "lightgbm>=3.3.0",
        "catboost>=1.0.0",
        "torch>=1.10.0",
        "transformers>=4.15.0",
        "pandas-ta>=0.3.14",
        "pandas-market-calendars>=3.2",
        "alpha-vantage>=2.3.1",
        "mlflow>=1.24.0",
        "cachetools>=5.0.0",
        "aiohttp>=3.8.0",
        "python-dotenv>=0.19.0",
        "nltk>=3.6.0",
        "textblob>=0.17.1"
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.18.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.930"
        ],
        "dashboard": [
            "dash>=2.0.0",
            "plotly>=5.0.0",
            "dash-bootstrap-components>=1.0.0"
        ]
    },
    python_requires=">=3.8",
)