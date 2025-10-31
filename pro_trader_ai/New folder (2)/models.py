# models.py - ENHANCED PROFESSIONAL MODELS
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, GridSearchCV
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import joblib
import warnings

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class LSTMModel(nn.Module):
    """Enhanced LSTM model for time series forecasting"""

    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        # LSTM layer
        lstm_out, (hn, cn) = self.lstm(x)

        # Attention mechanism
        attention_weights = self.attention(lstm_out)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)

        # Fully connected layer
        out = self.fc(context_vector)
        return out


class PriceDataset(Dataset):
    """Enhanced PyTorch Dataset for price sequences with multiple features"""

    def __init__(self, sequences, targets, sequence_length):
        self.sequences = sequences
        self.targets = targets
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.sequences) - self.sequence_length

    def __getitem__(self, idx):
        seq = self.sequences[idx:idx + self.sequence_length]
        target = self.targets[idx + self.sequence_length]
        return torch.FloatTensor(seq), torch.FloatTensor([target])


@dataclass
class MetaModel:
    """Enhanced Meta Model with ensemble capabilities and advanced features"""
    n_splits: int = 5
    model_type: str = "ensemble"  # xgb, lgbm, catboost, rf, logistic, svm, mlp, ensemble
    param_grid: Optional[Dict] = None
    use_early_stopping: bool = True
    calibration_method: str = "isotonic"  # isotonic, platt, none

    def __post_init__(self):
        self.scaler = RobustScaler()
        self.models = self._init_models()
        self.feature_importances_ = {}
        self.cv_scores_ = {}
        self.best_params_ = {}
        self.calibrator = None


    def _init_models(self):
        """Initialize the appropriate model(s) based on type"""
        if self.model_type == "ensemble":
            return self._create_ensemble()
        elif self.model_type == "xgb":
            return xgb.XGBClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                eval_metric="logloss",

                n_jobs=-1
            )
        elif self.model_type == "lgbm":
            return lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "catboost":
            return CatBoostClassifier(
                iterations=300,
                depth=7,
                learning_rate=0.03,
                random_state=42,
                verbose=0,
                thread_count=-1
            )
        elif self.model_type == "rf":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "logistic":
            return LogisticRegression(
                penalty='elasticnet',
                C=1.0,
                solver='saga',
                l1_ratio=0.5,
                random_state=42,
                max_iter=1000,
                n_jobs=-1
            )
        elif self.model_type == "svm":
            return SVC(
                kernel='rbf',
                C=1.0,
                probability=True,
                random_state=42,
                class_weight='balanced'
            )
        elif self.model_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                learning_rate_init=0.001,
                alpha=0.01,
                random_state=42,
                max_iter=1000,
                early_stopping=True
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _create_ensemble(self):
        """Create ensemble of models"""
        estimators = [
            ('xgb', xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                random_state=42, n_jobs=-1
            )),
            ('lgbm', lgb.LGBMClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                random_state=42, n_jobs=-1
            )),
            ('rf', RandomForestClassifier(
                n_estimators=100, max_depth=6, random_state=42, n_jobs=-1
            ))
        ]

        return VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )

    def prepare_x(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for prediction (mirrors prepare_xy but without target creation)"""
        if df.empty:
            return pd.DataFrame()

        # Prepare features - exclude price columns and low-variance features
        exclude_cols = ["open", "high", "low", "close", "volume", "target"]
        X = df.drop(columns=[c for c in exclude_cols if c in df.columns], errors="ignore")

        # Also remove any string/object columns that might have been created
        string_cols = X.select_dtypes(include=['object', 'string']).columns
        X = X.drop(columns=string_cols, errors="ignore")

        # Remove constant and low-variance features
        X = self._remove_low_variance_features(X)

        # Handle infinite values and NaNs
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())

        return X

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data"""
        if self.models is None:
            raise ValueError("Model not trained yet")

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Make prediction
        if self.calibrator:
            return self.calibrator.predict(X_scaled)
        else:
            return self.models.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Make probability predictions on new data"""
        if self.models is None:
            raise ValueError("Model not trained yet")

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Make prediction
        if self.calibrator:
            return self.calibrator.predict_proba(X_scaled)
        else:
            return self.models.predict_proba(X_scaled)

    def prepare_xy(self, feats: pd.DataFrame, horizon: int = 1, target_type: str = "binary"):
        """Enhanced feature and target preparation"""
        if target_type == "binary":
            # Binary classification with momentum filtering
            future_price = feats["close"].shift(-horizon)
            current_price = feats["close"]
            y = ((future_price > current_price * 1.005) &
                 (future_price > current_price.rolling(5).mean())).astype(int)

        elif target_type == "regression":
            # Regression with volatility-adjusted returns
            returns = feats["close"].pct_change(horizon).shift(-horizon)
            volatility = feats["close"].pct_change().rolling(horizon).std()
            y = returns / (volatility + 1e-6)  # Risk-adjusted returns

        elif target_type == "multi_class":
            # Multi-class: strong up, weak up, neutral, weak down, strong down
            returns = feats["close"].pct_change(horizon).shift(-horizon)
            y = pd.cut(returns, bins=[-np.inf, -0.03, -0.01, 0.01, 0.03, np.inf],
                       labels=[0, 1, 2, 3, 4])
            y = y.astype(int)

        else:
            raise ValueError(f"Unknown target type: {target_type}")

        # Prepare features - exclude price columns and low-variance features
        exclude_cols = ["open", "high", "low", "close", "volume"]
        X = feats.drop(columns=[c for c in exclude_cols if c in feats.columns], errors="ignore")

        # Remove constant and low-variance features
        X = self._remove_low_variance_features(X)

        # Handle infinite values and NaNs
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())

        # Align X and y
        valid_indices = y.notna()
        X = X[valid_indices]
        y = y[valid_indices]

        return X, y

    def _remove_low_variance_features(self, X: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
        """Remove low variance features"""
        variances = X.var()
        low_variance = variances[variances < threshold].index
        if len(low_variance) > 0:
            logger.info(f"Removing {len(low_variance)} low-variance features")
            X = X.drop(columns=low_variance)
        return X

    def fit_walkforward(self, X: pd.DataFrame, y: pd.Series, tune_hyperparams: bool = False):
        """Enhanced walk-forward training with cross-validation and hyperparameter tuning"""
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        scores = []
        feature_importances = []

        for fold, (tr_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            # Scale features
            X_tr_scaled = self.scaler.fit_transform(X_tr)
            X_val_scaled = self.scaler.transform(X_val)

            if tune_hyperparams and fold == 0:
                self._tune_hyperparameters(X_tr_scaled, y_tr, X_val_scaled, y_val)

            # Train model with early stopping if supported
            if hasattr(self.models, 'fit'):
                if self.use_early_stopping and hasattr(self.models, 'set_params'):
                    try:
                        self.models.set_params(early_stopping_rounds=20, eval_set=[(X_val_scaled, y_val)])
                    except:
                        pass

                self.models.fit(X_tr_scaled, y_tr)

            # Validate and store scores
            val_score = self.models.score(X_val_scaled, y_val)
            scores.append(val_score)

            # Calculate feature importance
            self._update_feature_importance(X_tr.columns, fold)

            logger.info(f"Fold {fold + 1}/{self.n_splits} - Score: {val_score:.4f}")

        self.cv_scores_ = {
            "mean_score": np.mean(scores),
            "std_score": np.std(scores),
            "fold_scores": scores,
            "best_score": np.max(scores)
        }

        # Final training on all data
        X_scaled = self.scaler.fit_transform(X)
        self.models.fit(X_scaled, y)

        # Calibrate probabilities if requested
        if self.calibration_method != "none":
            self._calibrate_model(X_scaled, y)

        logger.info(f"Training completed. Mean CV score: {np.mean(scores):.4f}")

    def _tune_hyperparameters(self, X_tr, y_tr, X_val, y_val):
        """Comprehensive hyperparameter tuning"""
        if self.model_type == "xgb":
            param_grid = {
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'reg_alpha': [0, 0.1, 1.0],
                'reg_lambda': [0.1, 1.0, 10.0]
            }

            grid_search = GridSearchCV(
                xgb.XGBClassifier(n_estimators=100, random_state=42),
                param_grid,
                cv=3,
                scoring='accuracy',
                n_jobs=-1
            )

            grid_search.fit(X_tr, y_tr)
            self.best_params_ = grid_search.best_params_
            logger.info(f"Best parameters: {grid_search.best_params_}, Score: {grid_search.best_score_:.4f}")

    def _calibrate_model(self, X, y):
        """Calibrate model probabilities"""
        from sklearn.calibration import CalibratedClassifierCV

        if self.calibration_method == "isotonic":
            self.calibrator = CalibratedClassifierCV(
                self.models, method='isotonic', cv='prefit'
            )
        elif self.calibration_method == "platt":
            self.calibrator = CalibratedClassifierCV(
                self.models, method='sigmoid', cv='prefit'
            )

        if self.calibrator:
            # Use a subset for calibration to avoid overfitting
            cal_size = min(1000, len(X))
            cal_indices = np.random.choice(len(X), cal_size, replace=False)
            self.calibrator.fit(X[cal_indices], y.iloc[cal_indices])

    def _update_feature_importance(self, feature_names, fold):
        """Update feature importance tracking with fold information"""
        try:
            if hasattr(self.models, "feature_importances_"):
                importances = self.models.feature_importances_
                for i, feature in enumerate(feature_names):
                    if feature not in self.feature_importances_:
                        self.feature_importances_[feature] = []
                    self.feature_importances_[feature].append(importances[i])

        except Exception as e:
            logger.debug(f"Could not update feature importance for fold {fold}: {e}")

    def predict_proba_series(self, X: pd.DataFrame) -> pd.Series:
        """Enhanced probability prediction with calibration"""
        Xp = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        Xp_scaled = self.scaler.transform(Xp)

        if self.calibrator:
            proba = self.calibrator.predict_proba(Xp_scaled)[:, 1]
        else:
            proba = self.models.predict_proba(Xp_scaled)[:, 1]

        return pd.Series(proba, index=X.index)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Comprehensive model evaluation with multiple metrics"""
        X_scaled = self.scaler.transform(X)

        if self.calibrator:
            y_pred = self.calibrator.predict(X_scaled)
            y_proba = self.calibrator.predict_proba(X_scaled)[:, 1]
        else:
            y_pred = self.models.predict(X_scaled)
            y_proba = self.models.predict_proba(X_scaled)[:, 1] if hasattr(self.models, "predict_proba") else None

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1": f1_score(y, y_pred, zero_division=0),
        }

        if y_proba is not None:
            metrics["roc_auc"] = roc_auc_score(y, y_proba)

        return metrics

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance as DataFrame"""
        if not self.feature_importances_:
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            'feature': list(self.feature_importances_.keys()),
            'importance_mean': [np.mean(imps) for imps in self.feature_importances_.values()],
            'importance_std': [np.std(imps) for imps in self.feature_importances_.values()],
            'importance_max': [np.max(imps) for imps in self.feature_importances_.values()]
        })

        return importance_df.sort_values('importance_mean', ascending=False)


# LSTM training and prediction functions
def train_lstm(price_series: pd.Series, lookback: int = 60, epochs: int = 50,
               lr: float = 0.001, batch_size: int = 32, hidden_size: int = 64,
               num_layers: int = 2, dropout: float = 0.2, device: str = "auto") -> LSTMModel:
    """Train LSTM model on price data"""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    # Prepare data
    prices = price_series.values.reshape(-1, 1)
    returns = np.log(price_series / price_series.shift(1)).fillna(0).values

    # Normalize
    price_mean, price_std = prices.mean(), prices.std()
    prices_normalized = (prices - price_mean) / price_std

    # Create sequences
    sequences = []
    targets = []

    for i in range(lookback, len(prices_normalized)):
        sequences.append(prices_normalized[i - lookback:i])
        targets.append(returns[i])  # Predict next return

    sequences = np.array(sequences)
    targets = np.array(targets)

    # Split data
    split_idx = int(0.8 * len(sequences))
    X_train, X_test = sequences[:split_idx], sequences[split_idx:]
    y_train, y_test = targets[:split_idx], targets[split_idx:]

    # Create datasets
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )

    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.FloatTensor(y_test)
    )

    # Create model
    model = LSTMModel(
        input_size=1,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)

    # Training
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)

        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}, Loss: {avg_loss:.6f}")

    return model


def lstm_next_return(model: LSTMModel, price_series: pd.Series, lookback: int = 60) -> float:
    """Predict next return using trained LSTM model"""
    device = next(model.parameters()).device

    # Prepare latest sequence
    recent_prices = price_series[-lookback:].values.reshape(-1, 1)

    # Normalize (should use same normalization as training)
    price_mean, price_std = recent_prices.mean(), recent_prices.std()
    recent_normalized = (recent_prices - price_mean) / price_std

    # Predict
    model.eval()
    with torch.no_grad():
        input_tensor = torch.FloatTensor(recent_normalized).unsqueeze(0).to(device)
        prediction = model(input_tensor).cpu().numpy()[0][0]

    return prediction