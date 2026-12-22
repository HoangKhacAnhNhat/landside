"""Candidate regressors for one-input AI1 virtual PWP sensor."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def build_models(random_state: int = 42):
    models = {"dummy_mean": DummyRegressor(strategy="mean")}
    for degree in (2, 3, 4, 5):
        models[f"polynomial_ridge_{degree}"] = Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ])
    models.update({
        "extra_trees": ExtraTreesRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=random_state, n_jobs=-1),
        "random_forest": RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=random_state, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.04, max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=1.0, random_state=random_state),
    })
    return models
