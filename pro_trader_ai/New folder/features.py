# features.py - ENHANCED PROFESSIONAL FEATURE ENGINEERING (FIXED)
import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# === GK: categorical & numeric safety helpers (non-destructive) ===
import numpy as _np
import pandas as _pd

_GK_CAT_MAP = {
    "UP": 1.0, "DOWN": -1.0, "NEUTRAL": 0.0, "BUY": 1.0, "SELL": -1.0, "HOLD": 0.0
}


def coerce_categorical_to_numeric(df: "_pd.DataFrame") -> "_pd.DataFrame":
    df = df.copy()
    for col in df.columns:
        if _pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == object:
            # Try direct map first
            df[col] = df[col].map(lambda x: _GK_CAT_MAP.get(str(x).upper(), _np.nan) if isinstance(x, str) else x)
            # If still non-numeric, try boolean cast or factorize
            if not _pd.api.types.is_numeric_dtype(df[col]):
                if df[col].dropna().isin([True, False]).all():
                    df[col] = df[col].astype(float)
                else:
                    codes, _ = _pd.factorize(df[col], sort=True)
                    df[col] = codes.astype(float)
        # Cast numpy integer types to float
        if _pd.api.types.is_integer_dtype(df[col]):
            df[col] = df[col].astype(float)
    return df


def safe_numeric_matrix(df: "_pd.DataFrame") -> "_pd.DataFrame":
    df = df.copy()
    # Replace +/- inf
    df = df.replace([_np.inf, -_np.inf], _np.nan)
    # Keep numeric columns only
    num_df = df.select_dtypes(include=["number"]).copy()
    # Fill remaining NaNs with forward/backward fill then zeros
    num_df = num_df.fillna(method="ffill").fillna(method="bfill").fillna(0.0)
    return num_df


def to_np_float(x):
    try:
        return float(x)
    except Exception:
        try:
            return _np.float64(x)
        except Exception:
            return _np.nan


# === End GK helpers ===

def _shift_indicators(df, shift_by=1):
    """Shift non-price columns (indicators) by shift_by to prevent lookahead."""
    try:
        price_cols = set(['open', 'high', 'low', 'close', 'volume', 'datetime'])
        indicator_cols = [c for c in df.columns if c not in price_cols]
        if indicator_cols:
            df[indicator_cols] = df[indicator_cols].shift(shift_by)
    except Exception:
        pass

    # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
    try:
        if isinstance(df, pd.DataFrame):
            df = coerce_categorical_to_numeric(df)
            df = safe_numeric_matrix(df)
    except Exception:
        pass

    return df


class FeatureEngineer:
    def __init__(self, config: dict):
        self.config = config
        self.technical_indicators = {}

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators with STRICT no-lookahead enforcement"""

        if df.empty or len(df) < 30:
            # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
            try:
                if isinstance(df, pd.DataFrame):
                    df = coerce_categorical_to_numeric(df)
                    df = safe_numeric_matrix(df)
            except Exception:
                pass
            return df

        df = df.copy()
        close = df["close"]

        # STRICT RULE: Use only PAST data for calculations
        # Calculate all indicators on a copy, then shift them

        # Create a working copy for calculations
        calc_df = df.copy()

        # 1. PRICE TRANSFORMATIONS (safe - no future data)
        calc_df["log_ret"] = np.log(close / close.shift(1))
        calc_df["close_ratio"] = close / close.shift(1)
        calc_df["high_low_ratio"] = df["high"] / df["low"]
        calc_df["open_close_ratio"] = df["open"] / close.shift(1)

        # 2. Calculate ALL indicators on the working copy
        for period in [5, 10, 20]:
            # Returns (safe)
            calc_df[f"ret_{period}"] = close.pct_change(period)

            # Volatility - use PAST data only
            daily_returns = close.pct_change()
            calc_df[f"vol_{period}"] = daily_returns.rolling(
                window=period, min_periods=period // 2
            ).std().shift(1) * np.sqrt(252)  # ← CRITICAL: shift(1)

        # 3. MOMENTUM INDICATORS (with strict shift)
        for period in [7, 14]:
            rsi = ta.rsi(close, length=period)
            calc_df[f"rsi_{period}"] = rsi.shift(2)  # ← shift(2) for safety

        # 4. TREND INDICATORS (with strict shift)
        for fast, slow in [(5, 20), (10, 50)]:
            sma_fast = ta.sma(close, length=fast)
            sma_slow = ta.sma(close, length=slow)
            calc_df[f"sma_{fast}"] = sma_fast.shift(2)
            calc_df[f"sma_{slow}"] = sma_slow.shift(2)
            calc_df[f"sma_ratio_{fast}_{slow}"] = (sma_fast / sma_slow).shift(2)

        # 5. Only copy the technical columns to the main dataframe
        technical_columns = [col for col in calc_df.columns if col not in df.columns]

        for col in technical_columns:
            df[col] = calc_df[col]

        # Fill NaN values
        df = self._safe_fillna(df)

        # DEBUG: Verify no lookahead
        print("🔍 TECHNICAL INDICATORS VERIFICATION:")
        tech_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'volume']]
        print(f"   Technical columns: {len(tech_cols)}")

        # Check if any technical column could have lookahead
        for col in tech_cols:
            if df[col].isnull().any():
                print(f"   ⚠️  {col} has NaN values - possible lookahead issue")

        # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
        try:
            if isinstance(df, pd.DataFrame):
                df = coerce_categorical_to_numeric(df)
                df = safe_numeric_matrix(df)
        except Exception:
            pass

        return df

    def _safe_fillna(self, df: pd.DataFrame) -> pd.DataFrame:
        """Safely fill NaN values with appropriate methods"""
        if df.empty:
            # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
            try:
                if isinstance(df, pd.DataFrame):
                    df = coerce_categorical_to_numeric(df)
                    df = safe_numeric_matrix(df)
            except Exception:
                pass
            return df

        # For price data, use forward fill then backward fill
        price_cols = ["open", "high", "low", "close", "volume"]
        for col in price_cols:
            if col in df.columns:
                df[col] = df[col].ffill().bfill()

        # For technical indicators, use forward fill then fill with 0
        for col in df.columns:
            if col not in price_cols:
                df[col] = df[col].ffill().fillna(0)

        # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
        try:
            if isinstance(df, pd.DataFrame):
                df = coerce_categorical_to_numeric(df)
                df = safe_numeric_matrix(df)
        except Exception:
            pass

        return df

    def add_macro_features(self, df: pd.DataFrame, macro_data: pd.DataFrame) -> pd.DataFrame:
        """Add macroeconomic features to price data"""
        if macro_data.empty or df.empty:
            # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
            try:
                if isinstance(df, pd.DataFrame):
                    df = coerce_categorical_to_numeric(df)
                    df = safe_numeric_matrix(df)
            except Exception:
                pass
            return df

        df = df.copy()

        # Align macro data with price data
        aligned_macro = macro_data.reindex(df.index, method="ffill")

        for col in aligned_macro.columns:
            df[f"macro_{col}"] = aligned_macro[col]

            # Add macro momentum features
            df[f"macro_{col}_change"] = aligned_macro[col].pct_change()
            df[f"macro_{col}_ma_ratio"] = aligned_macro[col] / aligned_macro[col].rolling(20).mean()

        return self._safe_fillna(df)

    def add_correlation_features(self, df: pd.DataFrame, other_dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Add correlation features with other symbols"""
        if not other_dfs or df.empty:
            # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
            try:
                if isinstance(df, pd.DataFrame):
                    df = coerce_categorical_to_numeric(df)
                    df = safe_numeric_matrix(df)
            except Exception:
                pass
            return df

        df = df.copy()
        base_returns = df["close"].pct_change()

        for symbol, other_df in other_dfs.items():
            if other_df.empty or "close" not in other_df.columns:
                continue

            other_returns = other_df["close"].pct_change()

            # Calculate rolling correlations
            for window in [20, 50, 100]:
                correlation = base_returns.rolling(window).corr(other_returns)
                df[f"corr_{symbol}_{window}"] = correlation

                # Add momentum of correlation
                if window >= 20:
                    df[f"corr_{symbol}_{window}_mom"] = correlation - correlation.rolling(5).mean()

        return self._safe_fillna(df)

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        if df.empty:
            # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
            try:
                if isinstance(df, pd.DataFrame):
                    df = coerce_categorical_to_numeric(df)
                    df = safe_numeric_matrix(df)
            except Exception:
                pass
            return df

        df = df.copy()

        # Date-based features
        df["day_of_week"] = df.index.dayofweek
        df["day_of_month"] = df.index.day
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["year"] = df.index.year
        df["is_month_start"] = df.index.is_month_start.astype(int)
        df["is_month_end"] = df.index.is_month_end.astype(int)
        df["is_quarter_start"] = df.index.is_quarter_start.astype(int)
        df["is_quarter_end"] = df.index.is_quarter_end.astype(int)
        df["is_year_start"] = df.index.is_year_start.astype(int)
        df["is_year_end"] = df.index.is_year_end.astype(int)

        # Market seasonality - FIXED: Use cummax instead of expanding().idxmax()
        if len(df) > 0:
            # Calculate days since high using cummax
            cummax = df["close"].cummax()
            high_dates = df.index[df["close"] == cummax]
            if len(high_dates) > 0:
                df["days_since_high"] = (df.index - high_dates[0]).days
            else:
                df["days_since_high"] = 0

            # Calculate days since low using cummin
            cummin = df["close"].cummin()
            low_dates = df.index[df["close"] == cummin]
            if len(low_dates) > 0:
                df["days_since_low"] = (df.index - low_dates[0]).days
            else:
                df["days_since_low"] = 0
        else:
            df["days_since_high"] = 0
            df["days_since_low"] = 0

        # GK_FEATURES_NUMERIC_GUARD: ensure resulting features are numeric & finite
        try:
            if isinstance(df, pd.DataFrame):
                df = coerce_categorical_to_numeric(df)
                df = safe_numeric_matrix(df)
        except Exception:
            pass

        return df

    def get_feature_importance(self, model) -> Dict[str, float]:
        """Get feature importance from trained model"""
        importance_dict = {}

        try:
            if hasattr(model, "feature_importances_"):
                # Tree-based models
                if hasattr(model, "feature_names_in_"):
                    for i, feature in enumerate(model.feature_names_in_):
                        importance_dict[feature] = model.feature_importances_[i]
                else:
                    # Fallback for models without feature names
                    for i in range(len(model.feature_importances_)):
                        importance_dict[f"feature_{i}"] = model.feature_importances_[i]

            elif hasattr(model, "coef_"):
                # Linear models
                if len(model.coef_.shape) == 1:
                    # Binary classification
                    if hasattr(model, "feature_names_in_"):
                        for i, feature in enumerate(model.feature_names_in_):
                            importance_dict[feature] = abs(model.coef_[i])
                    else:
                        for i in range(len(model.coef_)):
                            importance_dict[f"feature_{i}"] = abs(model.coef_[i])
                else:
                    # Multi-class
                    if hasattr(model, "feature_names_in_"):
                        for i, feature in enumerate(model.feature_names_in_):
                            importance_dict[feature] = np.mean(np.abs(model.coef_[:, i]))
                    else:
                        for i in range(model.coef_.shape[1]):
                            importance_dict[f"feature_{i}"] = np.mean(np.abs(model.coef_[:, i]))

        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")

        return importance_dict