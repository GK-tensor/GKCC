# portfolio_optimizer.py - ENHANCED PORTFOLIO OPTIMIZATION
import numpy as np
import pandas as pd
from scipy.optimize import minimize, Bounds
from scipy import linalg
import cvxpy as cp
from typing import Dict, List, Tuple, Optional
import warnings
import logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class EnhancedPortfolioOptimizer:
    """Enhanced portfolio optimizer with multiple optimization methods and constraints"""

    def __init__(self, risk_free_rate: float = 0.02,
                 min_weight: float = 0.0,
                 max_weight: float = 1.0):
        self.risk_free_rate = risk_free_rate
        self.min_weight = min_weight
        self.max_weight = max_weight

    def optimize_portfolio(self, returns: pd.DataFrame,
                           method: str = 'sharpe',
                           target_return: Optional[float] = None,
                           risk_aversion: float = 1.0,
                           constraints: Optional[List[Dict]] = None) -> Dict:
        """Optimize portfolio using various methods with constraints"""

        if returns.empty or len(returns.columns) == 0:
            return {"weights": np.array([]), "metrics": {}}

        # Calculate expected returns and covariance matrix
        expected_returns = returns.mean()
        cov_matrix = returns.cov()

        n_assets = len(expected_returns)
        initial_weights = np.ones(n_assets) / n_assets

        # Define bounds
        bounds = Bounds(self.min_weight, self.max_weight)

        # Define constraints
        if constraints is None:
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Sum to 1
            ]

        if method == 'sharpe':
            result = minimize(
                self._negative_sharpe_ratio,
                initial_weights,
                args=(expected_returns, cov_matrix),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )

        elif method == 'markowitz':
            if target_return is None:
                target_return = expected_returns.mean()

            constraints.append(
                {'type': 'eq', 'fun': lambda w: w @ expected_returns - target_return}
            )

            result = minimize(
                self._portfolio_variance,
                initial_weights,
                args=(cov_matrix,),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )

        elif method == 'risk_parity':
            result = self._risk_parity_optimization(cov_matrix, constraints)

        elif method == 'min_variance':
            result = minimize(
                self._portfolio_variance,
                initial_weights,
                args=(cov_matrix,),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )

        elif method == 'equal_risk_contribution':
            result = self._equal_risk_contribution(cov_matrix, constraints)

        else:
            raise ValueError(f"Unknown optimization method: {method}")

        if result.success:
            weights = result.x
            weights = np.maximum(weights, 0)  # Ensure non-negative
            weights = weights / np.sum(weights)  # Re-normalize

            metrics = self._calculate_metrics(weights, expected_returns, cov_matrix)

            return {
                "weights": weights,
                "metrics": metrics,
                "success": True
            }
        else:
            # Fallback to equal weighting
            weights = np.ones(n_assets) / n_assets
            metrics = self._calculate_metrics(weights, expected_returns, cov_matrix)

            return {
                "weights": weights,
                "metrics": metrics,
                "success": False,
                "message": result.message
            }

    def _negative_sharpe_ratio(self, weights: np.ndarray,
                               expected_returns: pd.Series,
                               cov_matrix: pd.DataFrame) -> float:
        """Calculate negative Sharpe ratio for minimization"""
        portfolio_return = weights @ expected_returns
        portfolio_volatility = np.sqrt(weights @ cov_matrix @ weights)

        if portfolio_volatility < 1e-8:
            return -1e8  # Large negative value for zero volatility

        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility
        return -sharpe_ratio

    def _portfolio_variance(self, weights: np.ndarray,
                            cov_matrix: pd.DataFrame) -> float:
        """Calculate portfolio variance"""
        return weights @ cov_matrix @ weights

    def _risk_parity_optimization(self, cov_matrix: pd.DataFrame,
                                  constraints: List) -> Dict:
        """Risk parity optimization using convex optimization"""
        n_assets = cov_matrix.shape[0]

        # Use CVXPY for convex optimization
        w = cp.Variable(n_assets)
        risk_contributions = cp.multiply(w, cov_matrix.values @ w)

        # Objective: minimize variance of risk contributions
        objective = cp.Minimize(cp.sum_squares(risk_contributions - cp.mean(risk_contributions)))

        # Constraints
        constr = [cp.sum(w) == 1, w >= self.min_weight, w <= self.max_weight]

        # Add additional constraints
        for const in constraints:
            if const['type'] == 'eq':
                constr.append(const['fun'](w) == 0)
            elif const['type'] == 'ineq':
                constr.append(const['fun'](w) >= 0)

        problem = cp.Problem(objective, constr)
        problem.solve()

        return type('obj', (object,), {
            'x': w.value,
            'success': problem.status == cp.OPTIMAL,
            'message': problem.status
        })()

    def _equal_risk_contribution(self, cov_matrix: pd.DataFrame,
                                 constraints: List) -> Dict:
        """Equal risk contribution optimization"""
        n_assets = cov_matrix.shape[0]

        def objective(weights):
            portfolio_variance = weights @ cov_matrix @ weights
            marginal_contributions = cov_matrix @ weights
            risk_contributions = weights * marginal_contributions / portfolio_variance

            # Measure deviation from equal contribution
            target_contribution = 1.0 / n_assets
            deviation = np.sum((risk_contributions - target_contribution) ** 2)
            return deviation

        initial_weights = np.ones(n_assets) / n_assets

        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=Bounds(self.min_weight, self.max_weight),
            constraints=constraints
        )

        return result

    def _calculate_metrics(self, weights: np.ndarray,
                           expected_returns: pd.Series,
                           cov_matrix: pd.DataFrame) -> Dict:
        """Calculate comprehensive portfolio metrics"""
        portfolio_return = weights @ expected_returns
        portfolio_variance = weights @ cov_matrix @ weights
        portfolio_volatility = np.sqrt(portfolio_variance)

        # Sharpe ratio
        sharpe_ratio = (
                                   portfolio_return - self.risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0

        # Sortino ratio (only penalize downside deviation)
        downside_returns = expected_returns[expected_returns < 0]
        if len(downside_returns) > 0:
            downside_volatility = np.sqrt(
                weights @ cov_matrix.loc[downside_returns.index, downside_returns.index] @ weights)
            sortino_ratio = (
                                        portfolio_return - self.risk_free_rate) / downside_volatility if downside_volatility > 0 else 0
        else:
            sortino_ratio = sharpe_ratio

        # Maximum drawdown (simplified)
        max_drawdown = portfolio_volatility * 2.5  # Approximation

        # Value at Risk (95% confidence)
        var_95 = portfolio_return - 1.645 * portfolio_volatility

        # Conditional Value at Risk
        cvar_95 = portfolio_return - 2.063 * portfolio_volatility

        return {
            "expected_return": portfolio_return,
            "volatility": portfolio_volatility,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "max_drawdown": max_drawdown,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "diversification_ratio": self._diversification_ratio(weights, cov_matrix)
        }

    def _diversification_ratio(self, weights: np.ndarray,
                               cov_matrix: pd.DataFrame) -> float:
        """Calculate diversification ratio"""
        weighted_vol = np.sqrt(np.diag(cov_matrix)) @ weights
        portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
        return weighted_vol / portfolio_vol if portfolio_vol > 0 else 1.0

    def optimize_with_views(self, returns: pd.DataFrame,
                            prior_weights: np.ndarray,
                            views: Dict[str, float],
                            confidence: float = 0.5) -> Dict:
        """Black-Litterman model with investor views"""
        # Implementation of Black-Litterman model
        tau = 0.05  # Scaling factor
        n_assets = len(returns.columns)

        # Prior distribution
        prior_returns = returns.mean()
        prior_cov = returns.cov()

        # Investor views
        P = np.eye(n_assets)  # Pick matrix (identity for simplicity)
        Q = np.array([views.get(asset, 0) for asset in returns.columns])

        # Uncertainty in views
        omega = np.diag(np.ones(n_assets) * confidence)

        # Posterior estimation
        posterior_cov = np.linalg.inv(np.linalg.inv(tau * prior_cov) + P.T @ np.linalg.inv(omega) @ P)
        posterior_returns = posterior_cov @ (
                    np.linalg.inv(tau * prior_cov) @ prior_returns + P.T @ np.linalg.inv(omega) @ Q)

        # Optimize with posterior estimates
        return self.optimize_portfolio(
            pd.DataFrame([posterior_returns], columns=returns.columns),
            method='markowitz'
        )

    def rebalance_portfolio(self, current_weights: np.ndarray,
                            target_weights: np.ndarray,
                            transaction_cost: float = 0.001,
                            max_turnover: float = 0.2) -> np.ndarray:
        """Rebalance portfolio with transaction costs and turnover constraints"""
        # Calculate required changes
        weight_changes = target_weights - current_weights

        # Apply turnover constraint
        total_turnover = np.sum(np.abs(weight_changes))
        if total_turnover > max_turnover:
            scaling_factor = max_turnover / total_turnover
            weight_changes = weight_changes * scaling_factor

        # Apply transaction costs
        adjusted_weights = current_weights + weight_changes * (1 - transaction_cost)

        # Ensure weights sum to 1
        adjusted_weights = adjusted_weights / np.sum(adjusted_weights)

        return adjusted_weights


class EnhancedRiskManager:
    """Enhanced risk management with position sizing and stop-loss mechanisms"""

    def __init__(self, max_position_size: float = 0.1,
                 max_portfolio_risk: float = 0.02,
                 stop_loss_pct: float = 0.05,
                 trailing_stop_pct: float = 0.03):
        self.max_position_size = max_position_size
        self.max_portfolio_risk = max_portfolio_risk
        self.stop_loss_pct = stop_loss_pct
        self.trailing_stop_pct = trailing_stop_pct

    def calculate_position_size(self, expected_return: float,
                                volatility: float,
                                current_cash: float,
                                confidence: float = 0.5) -> float:
        """Calculate optimal position size using Kelly criterion and risk constraints"""
        # Kelly fraction
        if volatility > 0:
            kelly_fraction = expected_return / volatility ** 2
        else:
            kelly_fraction = 0

        # Apply risk constraints
        position_size = min(
            kelly_fraction * confidence,
            self.max_position_size,
            self.max_portfolio_risk / (volatility + 1e-8)
        )

        # Convert to dollar amount
        dollar_amount = position_size * current_cash

        return max(0, dollar_amount)

    def apply_stop_loss(self, current_price: float,
                        entry_price: float,
                        highest_price: float,
                        position_size: float) -> Tuple[bool, float]:
        """Apply stop-loss and trailing stop rules"""
        # Hard stop-loss
        if current_price <= entry_price * (1 - self.stop_loss_pct):
            return True, position_size  # Sell entire position

        # Trailing stop
        if current_price <= highest_price * (1 - self.trailing_stop_pct):
            return True, position_size  # Sell entire position

        return False, 0.0

    def calculate_var(self, returns: pd.Series,
                      confidence_level: float = 0.95) -> float:
        """Calculate Value at Risk"""
        if len(returns) == 0:
            return 0.0

        return np.percentile(returns, (1 - confidence_level) * 100)

    def stress_test_portfolio(self, portfolio_weights: np.ndarray,
                              historical_returns: pd.DataFrame,
                              stress_scenarios: List[Dict]) -> Dict:
        """Stress test portfolio under various scenarios"""
        results = {}

        # Historical stress test
        worst_period = historical_returns.min().min()
        results['historical_worst'] = portfolio_weights @ historical_returns.min()

        # Custom stress scenarios
        for scenario in stress_scenarios:
            scenario_returns = historical_returns.copy()
            for asset, impact in scenario.get('impacts', {}).items():
                if asset in scenario_returns.columns:
                    scenario_returns[asset] = scenario_returns[asset] + impact

            results[scenario['name']] = portfolio_weights @ scenario_returns.mean()

        return results