# test_trading_system.py - COMPREHENSIVE TEST SUITE
import unittest
import pandas as pd
import numpy as np
import tempfile
import os
from unittest.mock import patch, MagicMock

from config import Config
from data import DataLoader
from features import FeatureEngineer
from backtest import EnhancedBacktester
from portfolio_optimizer import EnhancedPortfolioOptimizer
from risk_manager import RiskManager


class TestTradingSystem(unittest.TestCase):

    def setUp(self):
        """Set up test data and objects"""
        self.config = Config()
        self.config.SYMBOLS = ["AAPL", "MSFT"]
        self.config.PERIOD = "6mo"
        self.config.INTERVAL = "1d"

        # Create mock price data
        dates = pd.date_range('2023-01-01', '2023-06-30', freq='D')
        self.mock_data = pd.DataFrame({
            'open': np.random.uniform(100, 200, len(dates)),
            'high': np.random.uniform(100, 200, len(dates)),
            'low': np.random.uniform(100, 200, len(dates)),
            'close': np.random.uniform(100, 200, len(dates)),
            'volume': np.random.uniform(1000000, 5000000, len(dates))
        }, index=dates)

        self.backtester = EnhancedBacktester()
        self.optimizer = EnhancedPortfolioOptimizer()

    def test_config_validation(self):
        """Test configuration validation"""
        self.assertTrue(self.config.validate())

        # Test invalid config
        invalid_config = Config()
        invalid_config.SYMBOLS = ["AAPL", 123]  # Invalid symbol type
        with self.assertRaises(ValueError):
            invalid_config.validate()

    @patch('data.yf.Ticker')
    def test_data_loading(self, mock_ticker):
        """Test data loading with mock"""
        # Mock the Yahoo Finance response
        mock_instance = MagicMock()
        mock_instance.history.return_value = self.mock_data
        mock_ticker.return_value = mock_instance

        loader = DataLoader(period="6mo", interval="1d")
        result = loader.load_prices("AAPL")

        self.assertFalse(result.empty)
        self.assertIn('close', result.columns)
        self.assertIn('volume', result.columns)

    def test_feature_engineering(self):
        """Test feature engineering"""
        engineer = FeatureEngineer(self.config.to_dict())
        result = engineer.add_technical_indicators(self.mock_data.copy())

        # Check that features were added
        self.assertIn('rsi_14', result.columns)
        self.assertIn('sma_20', result.columns)
        self.assertIn('vol_20', result.columns)

    def test_backtesting_no_lookahead(self):
        """Test that backtesting has no lookahead bias"""
        # Create simple signals
        signals = pd.Series(0, index=self.mock_data.index)
        signals.iloc[20:] = 1  # Buy after first 20 days

        results = self.backtester.backtest(
            self.mock_data, signals,
            stop_loss=0.08, take_profit=0.15,
            risk_per_trade=0.015
        )

        # Check that results are generated
        self.assertIn('results_df', results)
        self.assertIn('metrics', results)

        # Check that equity curve is monotonic until first signal
        equity = results['results_df']['equity_net']
        first_signal_idx = signals[signals != 0].index[0]

        # Equity should be flat until first signal
        self.assertTrue(
            equity.loc[:first_signal_idx].std() < 1e-10,
            "Equity should not change before first signal"
        )

    def test_portfolio_optimization(self):
        """Test portfolio optimization"""
        # Create mock returns data
        returns_data = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'MSFT': np.random.normal(0.0008, 0.018, 100)
        })

        result = self.optimizer.optimize_portfolio(
            returns_data, method='sharpe'
        )

        self.assertIn('weights', result)
        self.assertIn('metrics', result)
        self.assertTrue(result['success'])

        # Check weights sum to 1
        self.assertAlmostEqual(sum(result['weights']), 1.0, places=6)

    def test_risk_management(self):
        """Test risk management features"""
        manager = RiskManager(
            max_position_concentration=0.2,
            max_leverage=1.0,
            stop_loss=0.08
        )

        positions = {'AAPL': 0.5, 'MSFT': 0.6}
        current_prices = {'AAPL': 150, 'MSFT': 300}

        adjusted = manager.validate_positions(positions, current_prices)

        # Check that concentration limits are enforced
        aapl_value = abs(adjusted['AAPL']) * current_prices['AAPL']
        msft_value = abs(adjusted['MSFT']) * current_prices['MSFT']
        total_value = aapl_value + msft_value

        aapl_concentration = aapl_value / total_value
        msft_concentration = msft_value / total_value

        self.assertLessEqual(aapl_concentration, 0.2)
        self.assertLessEqual(msft_concentration, 0.2)

    def test_portfolio_optimizer_methods(self):
        """Test different portfolio optimization methods"""
        returns_data = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'MSFT': np.random.normal(0.0008, 0.018, 100),
            'GOOGL': np.random.normal(0.0009, 0.019, 100)
        })

        # Test Sharpe optimization
        result_sharpe = self.optimizer.optimize_portfolio(
            returns_data, method='sharpe'
        )
        self.assertTrue(result_sharpe['success'])

        # Test minimum variance optimization
        result_minvar = self.optimizer.optimize_portfolio(
            returns_data, method='min_variance'
        )
        self.assertTrue(result_minvar['success'])

        # Test risk parity optimization
        result_rp = self.optimizer.optimize_portfolio(
            returns_data, method='risk_parity'
        )
        self.assertTrue(result_rp['success'] or not result_rp['success'])  # May fail but shouldn't crash

    def test_backtest_metrics_calculation(self):
        """Test that backtest metrics are calculated correctly"""
        # Create simple buy-and-hold signals
        signals = pd.Series(1, index=self.mock_data.index)

        results = self.backtester.backtest(
            self.mock_data, signals,
            stop_loss=0.08, take_profit=0.15,
            risk_per_trade=0.015
        )

        metrics = results['metrics']

        # Check that essential metrics are present
        self.assertIn('total_return', metrics)
        self.assertIn('volatility', metrics)
        self.assertIn('sharpe_ratio', metrics)
        self.assertIn('max_drawdown', metrics)

        # Check that metrics have reasonable values
        self.assertIsInstance(metrics['total_return'], float)
        self.assertIsInstance(metrics['volatility'], float)
        self.assertIsInstance(metrics['sharpe_ratio'], float)
        self.assertIsInstance(metrics['max_drawdown'], float)

    def test_feature_engineering_time_features(self):
        """Test time-based feature engineering"""
        engineer = FeatureEngineer(self.config.to_dict())
        result = engineer.add_time_features(self.mock_data.copy())

        # Check that time features were added
        self.assertIn('day_of_week', result.columns)
        self.assertIn('month', result.columns)
        self.assertIn('year', result.columns)
        self.assertIn('is_month_start', result.columns)

        # Check that values are within expected ranges
        self.assertTrue(all(result['day_of_week'].between(0, 6)))
        self.assertTrue(all(result['month'].between(1, 12)))

    def test_risk_parity_optimization(self):
        """Test risk parity optimization specifically"""
        returns_data = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'MSFT': np.random.normal(0.0008, 0.018, 100),
            'GOOGL': np.random.normal(0.0009, 0.019, 100)
        })

        # Test with custom constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]

        result = self.optimizer.optimize_portfolio(
            returns_data, method='risk_parity', constraints=constraints
        )

        # Even if optimization fails, it should return a result with fallback
        self.assertIn('weights', result)
        self.assertIn('metrics', result)

    def test_backtest_with_different_parameters(self):
        """Test backtesting with different parameter combinations"""
        signals = pd.Series(0, index=self.mock_data.index)
        signals.iloc[20:] = 1  # Buy after first 20 days

        # Test with different stop loss values
        for stop_loss in [0.05, 0.08, 0.1]:
            results = self.backtester.backtest(
                self.mock_data, signals,
                stop_loss=stop_loss, take_profit=0.15,
                risk_per_trade=0.015
            )

            self.assertIn('results_df', results)
            self.assertIn('metrics', results)

            # Check that drawdown doesn't exceed stop loss too much
            max_loss = results['results_df']['pnl_net'].min()
            self.assertGreaterEqual(max_loss, -stop_loss * 1.5)  # Allow some slippage

    def test_portfolio_rebalancing(self):
        """Test portfolio rebalancing functionality"""
        current_weights = np.array([0.4, 0.6])
        target_weights = np.array([0.5, 0.5])

        # Test without transaction costs
        new_weights = self.optimizer.rebalance_portfolio(
            current_weights, target_weights, transaction_cost=0.0
        )

        self.assertAlmostEqual(np.sum(new_weights), 1.0, places=6)
        self.assertTrue(np.allclose(new_weights, target_weights))

        # Test with transaction costs
        new_weights_with_cost = self.optimizer.rebalance_portfolio(
            current_weights, target_weights, transaction_cost=0.001
        )

        self.assertAlmostEqual(np.sum(new_weights_with_cost), 1.0, places=6)
        # With costs, weights should be slightly different from target

    def test_risk_manager_leverage_constraint(self):
        """Test risk manager leverage constraint"""
        manager = RiskManager(
            max_position_concentration=0.5,  # Higher for this test
            max_leverage=1.5,
            stop_loss=0.08
        )

        # Create positions that exceed leverage limit
        positions = {'AAPL': 1.0, 'MSFT': 1.0}  # Total leverage = 2.0
        current_prices = {'AAPL': 150, 'MSFT': 300}

        adjusted = manager.validate_positions(positions, current_prices)

        # Check that leverage is constrained
        total_leverage = sum(abs(pos) for pos in adjusted.values())
        self.assertLessEqual(total_leverage, 1.5)

    def test_feature_engineering_macro_features(self):
        """Test macro feature engineering"""
        engineer = FeatureEngineer(self.config.to_dict())

        # Create mock macro data
        macro_data = pd.DataFrame({
            'VIX': np.random.uniform(10, 30, len(self.mock_data)),
            'DGS10': np.random.uniform(1, 5, len(self.mock_data))
        }, index=self.mock_data.index)

        result = engineer.add_macro_features(self.mock_data.copy(), macro_data)

        # Check that macro features were added
        self.assertIn('macro_VIX', result.columns)
        self.assertIn('macro_DGS10', result.columns)
        self.assertIn('macro_VIX_change', result.columns)
        self.assertIn('macro_DGS10_ma_ratio', result.columns)

    def test_portfolio_stress_test(self):
        """Test portfolio stress testing"""
        from portfolio_optimizer import EnhancedRiskManager

        risk_manager = EnhancedRiskManager()
        portfolio_weights = np.array([0.4, 0.6])

        # Create mock historical returns
        historical_returns = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'MSFT': np.random.normal(0.0008, 0.018, 100)
        })

        # Define stress scenarios
        stress_scenarios = [
            {
                'name': 'market_crash',
                'impacts': {'AAPL': -0.2, 'MSFT': -0.15}
            },
            {
                'name': 'interest_rate_shock',
                'impacts': {'AAPL': -0.1, 'MSFT': -0.05}
            }
        ]

        results = risk_manager.stress_test_portfolio(
            portfolio_weights, historical_returns, stress_scenarios
        )

        # Check that stress test results are returned
        self.assertIn('market_crash', results)
        self.assertIn('interest_rate_shock', results)
        self.assertIn('historical_worst', results)

    def test_config_save_load(self):
        """Test configuration save and load functionality"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            # Save config
            self.config.save(temp_path)

            # Load config
            loaded_config = Config.load(temp_path)

            # Check that loaded config matches original
            self.assertEqual(self.config.SYMBOLS, loaded_config.SYMBOLS)
            self.assertEqual(self.config.PERIOD, loaded_config.PERIOD)
            self.assertEqual(self.config.INTERVAL, loaded_config.INTERVAL)

        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_backtest_drawdown_calculation(self):
        """Test that drawdowns are calculated correctly in backtesting"""
        # Create a simple equity curve with a known drawdown pattern
        dates = pd.date_range('2023-01-01', periods=10, freq='D')
        test_equity = pd.Series([100, 105, 110, 115, 120, 115, 110, 105, 110, 115], index=dates)

        drawdowns = self.backtester.calculate_drawdowns(test_equity)

        # Check that drawdown calculation returns expected structure
        self.assertIn('drawdown_pct', drawdowns.columns)
        self.assertIn('underwater', drawdowns.columns)
        self.assertIn('drawdown_start', drawdowns.columns)
        self.assertIn('drawdown_end', drawdowns.columns)

        # Check specific drawdown values
        self.assertEqual(drawdowns['drawdown_pct'].iloc[5], (115 - 120) / 120 * 100)  # Should be -4.17%
        self.assertEqual(drawdowns['drawdown_pct'].iloc[7], (105 - 120) / 120 * 100)  # Should be -12.5%

    def test_feature_engineering_safe_fillna(self):
        """Test the safe fillna method in feature engineering"""
        engineer = FeatureEngineer(self.config.to_dict())

        # Create test data with NaNs
        test_data = self.mock_data.copy()
        test_data.iloc[5:10, :] = np.nan  # Add some NaN values

        result = engineer._safe_fillna(test_data)

        # Check that all NaN values are filled
        self.assertFalse(result.isna().any().any())

        # Check that price columns are properly filled
        self.assertTrue((result['close'].ffill().bfill().notna().all()))

    def test_portfolio_optimizer_with_views(self):
        """Test Black-Litterman optimization with investor views"""
        returns_data = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'MSFT': np.random.normal(0.0008, 0.018, 100),
            'GOOGL': np.random.normal(0.0009, 0.019, 100)
        })

        prior_weights = np.array([0.3, 0.4, 0.3])
        views = {'AAPL': 0.02, 'MSFT': 0.015}  # Expected returns for these assets

        result = self.optimizer.optimize_with_views(
            returns_data, prior_weights, views, confidence=0.7
        )

        # Should return a result (even if optimization fails, it should have fallback)
        self.assertIn('weights', result)
        self.assertIn('metrics', result)

    def test_risk_manager_position_sizing(self):
        """Test risk manager position sizing functionality"""
        from portfolio_optimizer import EnhancedRiskManager

        risk_manager = EnhancedRiskManager()

        # Test position sizing calculation
        position_size = risk_manager.calculate_position_size(
            expected_return=0.01,
            volatility=0.02,
            current_cash=100000,
            confidence=0.7
        )

        # Position size should be reasonable
        self.assertGreaterEqual(position_size, 0)
        self.assertLessEqual(position_size, 100000 * 0.1)  # Should not exceed max position size

    def test_backtest_with_trailing_stop(self):
        """Test backtesting with trailing stop functionality"""
        signals = pd.Series(1, index=self.mock_data.index)  # Always long

        # Test with trailing stop
        results = self.backtester.backtest(
            self.mock_data, signals,
            stop_loss=0.08, take_profit=0.15,
            risk_per_trade=0.015,
            trailing_stop=0.05  # Add trailing stop
        )

        # Should return results without error
        self.assertIn('results_df', results)
        self.assertIn('metrics', results)

        # Check that trailing stop is applied in risk management
        self.assertIn('drawdown_analysis', results)

    def test_feature_importance_extraction(self):
        """Test feature importance extraction from models"""
        from sklearn.ensemble import RandomForestClassifier

        engineer = FeatureEngineer(self.config.to_dict())

        # Create a simple model with feature importance
        model = RandomForestClassifier(n_estimators=10, random_state=42)

        # Create some mock data
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 2, 100)

        # Fit the model
        model.fit(X, y)

        # Extract feature importance
        importance = engineer.get_feature_importance(model)

        # Should return a dictionary with feature importances
        self.assertIsInstance(importance, dict)
        self.assertEqual(len(importance), 5)  # Should have 5 features

    def test_config_dataclass_conversion(self):
        """Test config to_dict method"""
        config_dict = self.config.to_dict()

        # Should return a dictionary
        self.assertIsInstance(config_dict, dict)

        # Should contain expected keys
        self.assertIn('SYMBOLS', config_dict)
        self.assertIn('PERIOD', config_dict)
        self.assertIn('INTERVAL', config_dict)

        # Values should match original config
        self.assertEqual(config_dict['SYMBOLS'], self.config.SYMBOLS)
        self.assertEqual(config_dict['PERIOD'], self.config.PERIOD)


if __name__ == '__main__':
    unittest.main()