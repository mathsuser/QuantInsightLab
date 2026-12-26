import unittest
import numpy as np
import pandas as pd

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.estimators.returns_estimators.Regression_models import RegressionModel, ModelType, RegressionConfig, ModelParams

class TestRegressionModelLasso(unittest.TestCase):
    def setUp(self):
        # Create sample data
        np.random.seed(42)
        n_samples = 100
        n_features = 5
        X = np.random.randn(n_samples, n_features)
        coef = np.array([1.5, -2.0, 0.0, 0.5, 3.0])
        y = X @ coef + np.random.randn(n_samples) * 0.5
        self.X = pd.DataFrame(X, columns=[f"F{i+1}" for i in range(n_features)])
        self.y = pd.Series(y, name="target")
        self.factor_names = self.X.columns.tolist()

    def test_lasso_fit_and_stats(self):
        # Setup Lasso regression
        config = RegressionConfig(fit_intercept=True)
        model_params = ModelParams(lasso={'lambda_hat': 0.1, 'random_state': 42})
        model = RegressionModel(model_type=ModelType.LASSO, model_params=model_params, config=config)
        model.fit_with_stats(self.X, self.y)

        # Test get_factor_loadings returns DataFrame
        loadings_df = model.get_factor_loadings(self.factor_names, asset_name="Asset", as_dataframe=True)
        self.assertIsInstance(loadings_df, pd.DataFrame)
        self.assertEqual(loadings_df.shape[1], len(self.factor_names) + 1)  # Alpha + factors

        # Test get_fit_statistics returns expected keys
        stats = model.get_fit_statistics()
        self.assertIn('r2', stats)
        self.assertIn('adj_r2', stats)
        self.assertIn('residual_std', stats)
        self.assertIn('unbiased_residual_variance', stats)
        self.assertGreater(stats['r2'], 0.5)  # Should fit well
        self.assertTrue(np.isnan(stats['adj_r2']))
        self.assertTrue(np.isnan(stats['unbiased_residual_variance']))
        self.assertAlmostEqual(stats['residual_mse'], np.mean((self.y - model.predict(self.X)) ** 2))

        # Test coef_ and intercept_ properties
        self.assertTrue(hasattr(model, 'coef_'))
        self.assertTrue(hasattr(model, 'intercept_'))
        self.assertEqual(len(model.coef_), len(self.factor_names))

if __name__ == "__main__":
    unittest.main()
