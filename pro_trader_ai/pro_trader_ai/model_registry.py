# model_registry.py - NEW FILE FOR MODEL MANAGEMENT
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any
import joblib
from dataclasses import dataclass, asdict
import hashlib


@dataclass
class ModelVersion:
    model_id: str
    version: int
    model_type: str
    training_date: datetime
    performance_metrics: Dict[str, float]
    feature_importance: Dict[str, float]
    training_parameters: Dict[str, Any]
    model_path: str
    is_production: bool = False


class ModelRegistry:
    """Model registry for versioning and deployment management"""

    def __init__(self, registry_path: str = "model_registry"):
        self.registry_path = registry_path
        os.makedirs(registry_path, exist_ok=True)
        self.registry_file = os.path.join(registry_path, "registry.json")
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict[str, List[ModelVersion]]:
        """Load the model registry from disk"""
        if os.path.exists(self.registry_file):
            with open(self.registry_file, 'r') as f:
                data = json.load(f)
            # Convert back to ModelVersion objects
            registry = {}
            for model_id, versions in data.items():
                registry[model_id] = [ModelVersion(**v) for v in versions]
            return registry
        return {}

    def _save_registry(self):
        """Save the model registry to disk"""
        # Convert ModelVersion objects to dictionaries
        save_data = {}
        for model_id, versions in self.registry.items():
            save_data[model_id] = [asdict(v) for v in versions]

        with open(self.registry_file, 'w') as f:
            json.dump(save_data, f, indent=2, default=str)

    def register_model(self, model, model_id: str, model_type: str,
                       performance_metrics: Dict[str, float],
                       feature_importance: Dict[str, float],
                       training_parameters: Dict[str, Any]) -> ModelVersion:
        """Register a new model version"""
        # Generate unique version number
        if model_id in self.registry:
            version = len(self.registry[model_id]) + 1
        else:
            version = 1
            self.registry[model_id] = []

        # Create model directory
        model_dir = os.path.join(self.registry_path, model_id, f"v{version}")
        os.makedirs(model_dir, exist_ok=True)

        # Save model
        model_path = os.path.join(model_dir, "model.joblib")
        joblib.dump(model, model_path)

        # Create model version
        model_version = ModelVersion(
            model_id=model_id,
            version=version,
            model_type=model_type,
            training_date=datetime.now(),
            performance_metrics=performance_metrics,
            feature_importance=feature_importance,
            training_parameters=training_parameters,
            model_path=model_path
        )

        # Add to registry
        self.registry[model_id].append(model_version)
        self._save_registry()

        return model_version

    def get_production_model(self, model_id: str) -> Optional[ModelVersion]:
        """Get the current production model for a given ID"""
        if model_id not in self.registry:
            return None

        for version in reversed(self.registry[model_id]):
            if version.is_production:
                return version
        return None

    def promote_to_production(self, model_id: str, version: int) -> bool:
        """Promote a specific model version to production"""
        if model_id not in self.registry:
            return False

        # Demote current production model
        for v in self.registry[model_id]:
            if v.is_production:
                v.is_production = False

        # Promote specified version
        for v in self.registry[model_id]:
            if v.version == version:
                v.is_production = True
                self._save_registry()
                return True

        return False

    def compare_models(self, model_id: str) -> pd.DataFrame:
        """Compare performance of all versions of a model"""
        if model_id not in self.registry:
            return pd.DataFrame()

        rows = []
        for version in self.registry[model_id]:
            row = {
                'version': version.version,
                'training_date': version.training_date,
                'is_production': version.is_production
            }
            row.update(version.performance_metrics)
            rows.append(row)

        return pd.DataFrame(rows)