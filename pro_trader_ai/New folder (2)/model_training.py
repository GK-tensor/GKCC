# model_training.py - utilities for safe training of models (LSTM, meta-models)
import os, json, time, logging
import numpy as np, pandas as pd
from sklearn.model_selection import TimeSeriesSplit
logger = logging.getLogger(__name__)

def time_series_cv(X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for train_idx, test_idx in tscv.split(X):
        splits.append((train_idx, test_idx))
    return splits

class EarlyStopper:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.wait = 0
        self.stopped = False

    def step(self, metric):
        if self.best is None or metric > self.best + self.min_delta:
            self.best = metric
            self.wait = 0
            return False
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
                return True
            return False

def save_model_checkpoint(model_obj, path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # expect model_obj to implement save(path) or be picklable
        if hasattr(model_obj, "save"):
            model_obj.save(path)
        else:
            import pickle
            with open(path, "wb") as fh:
                pickle.dump(model_obj, fh)
        return True
    except Exception as e:
        logger.warning(f"save_model_checkpoint error: {e}")
        return False
