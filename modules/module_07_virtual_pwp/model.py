"""Model definitions and inference helpers for the AI virtual PWP sensor."""

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def build_models(random_state: int = 42):
    """Return a small, reproducible set of regression candidates."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "svr_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma="scale")),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=7,
            l2_regularization=1.0, random_state=random_state,
        ),
    }
