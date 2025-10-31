# model_monitor.py - MODEL PERFORMANCE MONITORING
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import warnings
from scipy import stats
import json
import os

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class ModelMonitor:
    """Enhanced model performance monitoring with automatic retraining capability"""

    def __init__(self, drift_threshold: float = 0.15,
                 performance_threshold: float = 0.2,
                 min_samples: int = 100,
                 retrain_interval: int = 30,
                 registry_path: str = "model_registry"):
        self.drift_threshold = drift_threshold
        self.performance_threshold = performance_threshold
        self.min_samples = min_samples
        self.retrain_interval = retrain_interval
        self.registry_path = registry_path
        self.performance_history = {}
        self.feature_distributions = {}
        self.last_retrain_date = {}

        os.makedirs(registry_path, exist_ok=True)

    def check_and_retrain(self, model_id: str, pipeline,
                          retrain_function: callable) -> bool:
        """Check if model needs retraining and execute retraining if needed"""
        current_date = datetime.now()

        # Check if enough time has passed since last retraining
        if model_id in self.last_retrain_date:
            days_since_retrain = (current_date - self.last_retrain_date[model_id]).days
            if days_since_retrain < self.retrain_interval:
                return False

        # Check performance degradation
        if model_id in self.performance_history and len(self.performance_history[model_id]) > self.min_samples:
            latest_report = self.generate_monitoring_report(model_id)

            if self.should_retrain(latest_report):
                logger.info(f"Model {model_id} requires retraining due to performance issues")
                try:
                    # Execute retraining
                    success = retrain_function(pipeline, model_id)
                    if success:
                        self.last_retrain_date[model_id] = current_date
                        logger.info(f"Successfully retrained model {model_id}")
                        return True
                    else:
                        logger.error(f"Failed to retrain model {model_id}")
                except Exception as e:
                    logger.error(f"Error during retraining of {model_id}: {e}")

        return False

    def monitor_performance(self, model_id: str, current_metrics: Dict[str, float],
                            timestamp: datetime) -> Dict[str, Any]:
        """Monitor model performance for degradation"""
        if model_id not in self.performance_history:
            self.performance_history[model_id] = []

        # Add current performance to history
        current_record = {
            'timestamp': timestamp,
            'metrics': current_metrics.copy()
        }
        self.performance_history[model_id].append(current_record)

        # Check for performance degradation
        degradation_report = self._check_performance_degradation(model_id, current_metrics)

        # Check for data drift
        drift_report = self._check_data_drift(model_id)

        return {
            'performance_degradation': degradation_report,
            'data_drift': drift_report,
            'current_metrics': current_metrics
        }

    def _check_performance_degradation(self, model_id: str,
                                       current_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Check if model performance has degraded significantly"""
        history = self.performance_history.get(model_id, [])
        if len(history) < self.min_samples:
            return {'detected': False, 'reason': 'insufficient_history'}

        # Get baseline performance (first half of history)
        baseline_idx = len(history) // 2
        baseline_metrics = history[baseline_idx]['metrics']

        degradation_detected = False
        degraded_metrics = {}

        for metric_name, current_value in current_metrics.items():
            if metric_name in baseline_metrics:
                baseline_value = baseline_metrics[metric_name]
                # Calculate performance change
                if baseline_value != 0:
                    change = (current_value - baseline_value) / abs(baseline_value)
                    if abs(change) > self.performance_threshold:
                        degradation_detected = True
                        degraded_metrics[metric_name] = {
                            'current': current_value,
                            'baseline': baseline_value,
                            'change_pct': change * 100
                        }

        return {
            'detected': degradation_detected,
            'degraded_metrics': degraded_metrics,
            'threshold': self.performance_threshold * 100
        }

    def _check_data_drift(self, model_id: str) -> Dict[str, Any]:
        """Check for data drift using statistical tests"""
        # This would be implemented based on stored feature distributions
        # For now, return a stub response
        return {
            'detected': False,
            'drift_metrics': {},
            'threshold': self.drift_threshold * 100
        }

    def should_retrain(self, monitor_report: Dict[str, Any]) -> bool:
        """Determine if model should be retrained based on monitoring results"""
        performance_issues = monitor_report['performance_degradation']['detected']
        data_drift = monitor_report['data_drift']['detected']

        return performance_issues or data_drift

    def get_performance_trend(self, model_id: str, metric_name: str) -> Dict[str, Any]:
        """Get performance trend for a specific metric"""
        history = self.performance_history.get(model_id, [])
        if not history:
            return {}

        # Extract metric values over time
        timestamps = [record['timestamp'] for record in history]
        values = [record['metrics'].get(metric_name, 0) for record in history]

        # Calculate trend
        if len(values) > 1:
            x = np.arange(len(values))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)
            trend = 'improving' if slope > 0 else 'declining' if slope < 0 else 'stable'
        else:
            slope = intercept = r_value = p_value = std_err = 0
            trend = 'unknown'

        return {
            'timestamps': timestamps,
            'values': values,
            'trend': trend,
            'slope': slope,
            'r_squared': r_value ** 2,
            'p_value': p_value
        }

    def generate_monitoring_report(self, model_id: str) -> Dict[str, Any]:
        """Generate comprehensive monitoring report"""
        history = self.performance_history.get(model_id, [])
        if not history:
            return {'status': 'no_history'}

        current_metrics = history[-1]['metrics']
        monitor_report = self.monitor_performance(model_id, current_metrics, datetime.now())

        # Calculate overall model health score
        health_score = self._calculate_health_score(monitor_report)

        # Get trends for all metrics
        metric_trends = {}
        for metric_name in current_metrics.keys():
            metric_trends[metric_name] = self.get_performance_trend(model_id, metric_name)

        return {
            'model_id': model_id,
            'health_score': health_score,
            'current_metrics': current_metrics,
            'monitoring_results': monitor_report,
            'metric_trends': metric_trends,
            'history_length': len(history),
            'last_updated': history[-1]['timestamp']
        }

    def _calculate_health_score(self, monitor_report: Dict[str, Any]) -> float:
        """Calculate overall model health score (0-100)"""
        base_score = 100.0

        # Penalize for performance degradation
        if monitor_report['performance_degradation']['detected']:
            degraded_count = len(monitor_report['performance_degradation']['degraded_metrics'])
            base_score -= degraded_count * 10

        # Penalize for data drift
        if monitor_report['data_drift']['detected']:
            base_score -= 20

        return max(0, min(100, base_score))