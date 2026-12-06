"""Default init params and Optuna search spaces per estimator (tested defaults).

Search-space format (same as the agent's): param -> {type: int|float|categorical,
low, high, log, choices}. Tuple-valued choices are given as lists and converted back.
"""

from __future__ import annotations

from typing import Any

BOOSTER_ROUNDS = 2000  # upper bound; early stopping on validation picks the real count

# Multiclass LightGBM diverges with LightGBM's defaults (min_child_weight=1e-3, reg_lambda=0) when
# some classes have only a few dozen rows: tiny hessians make leaf values explode and macro-F1
# collapses after ~10-20 trees (0.66 -> 0.15 on the retail data at lr 0.2). A hessian floor plus
# L2 on the leaf values keeps it stable (0.966 at 40 trees), also in a refit without early stopping;
# with the defaults, early stopping ends training after ~20 rounds (one fold: 0.73 vs 0.96).
LGBM_STABLE: dict[str, Any] = {"min_child_weight": 1.0, "reg_lambda": 1.0}

DEFAULT_INIT: dict[str, dict[str, Any]] = {
    "LGBMClassifier": {"n_estimators": BOOSTER_ROUNDS, "learning_rate": 0.05, "verbosity": -1,
                       "subsample_freq": 1, **LGBM_STABLE},
    "XGBClassifier": {"n_estimators": BOOSTER_ROUNDS, "learning_rate": 0.05, "tree_method": "hist",
                      "verbosity": 0},
    "CatBoostClassifier": {"iterations": BOOSTER_ROUNDS, "learning_rate": 0.08, "verbose": False,
                           "allow_writing_files": False},
    "LogisticRegression": {"max_iter": 1000},
    "SVC": {"probability": True},
    "NuSVC": {"probability": True},
    "MLPClassifier": {"max_iter": 300, "early_stopping": True},
    "RandomForestClassifier": {"n_estimators": 300},
    "ExtraTreesClassifier": {"n_estimators": 300},
}

SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "LGBMClassifier": {
        "num_leaves": {"type": "int", "low": 15, "high": 255, "log": True},
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
        "min_child_samples": {"type": "int", "low": 5, "high": 100, "log": True},
        "subsample": {"type": "float", "low": 0.5, "high": 1.0},
        "colsample_bytree": {"type": "float", "low": 0.4, "high": 1.0},
        "reg_lambda": {"type": "float", "low": 0.1, "high": 10.0, "log": True},  # >0: see LGBM_STABLE
        "reg_alpha": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
        "min_child_weight": {"type": "float", "low": 0.05, "high": 10.0, "log": True},
    },
    "XGBClassifier": {
        "max_depth": {"type": "int", "low": 3, "high": 10},
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
        "subsample": {"type": "float", "low": 0.5, "high": 1.0},
        "colsample_bytree": {"type": "float", "low": 0.4, "high": 1.0},
        "min_child_weight": {"type": "float", "low": 0.01, "high": 10.0, "log": True},
        "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
    },
    "CatBoostClassifier": {
        "depth": {"type": "int", "low": 4, "high": 10},
        "learning_rate": {"type": "float", "low": 0.02, "high": 0.3, "log": True},
        "l2_leaf_reg": {"type": "float", "low": 1.0, "high": 10.0, "log": True},
        "bagging_temperature": {"type": "float", "low": 0.0, "high": 1.0},
    },
    "HistGradientBoostingClassifier": {
        "learning_rate": {"type": "float", "low": 0.02, "high": 0.3, "log": True},
        "max_leaf_nodes": {"type": "int", "low": 15, "high": 127, "log": True},
        "min_samples_leaf": {"type": "int", "low": 5, "high": 100, "log": True},
        "l2_regularization": {"type": "float", "low": 1e-4, "high": 10.0, "log": True},
        "max_features": {"type": "float", "low": 0.5, "high": 1.0},
    },
    "RandomForestClassifier": {
        "n_estimators": {"type": "int", "low": 100, "high": 500},
        "max_depth": {"type": "int", "low": 8, "high": 40},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 20, "log": True},
        "max_features": {"type": "categorical", "choices": ["sqrt", "log2", 0.5]},
    },
    "ExtraTreesClassifier": {
        "n_estimators": {"type": "int", "low": 100, "high": 500},
        "max_depth": {"type": "int", "low": 8, "high": 40},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 20, "log": True},
        "max_features": {"type": "categorical", "choices": ["sqrt", "log2", 0.5]},
    },
    "LogisticRegression": {
        "C": {"type": "float", "low": 1e-3, "high": 100.0, "log": True},
    },
    "KNeighborsClassifier": {
        "n_neighbors": {"type": "int", "low": 3, "high": 50, "log": True},
        "weights": {"type": "categorical", "choices": ["uniform", "distance"]},
        "p": {"type": "categorical", "choices": [1, 2]},
    },
    "SVC": {
        "C": {"type": "float", "low": 0.1, "high": 100.0, "log": True},
        "gamma": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
    },
    "MLPClassifier": {
        "hidden_layer_sizes": {"type": "categorical", "choices": [[64], [128], [64, 32], [128, 64]]},
        "alpha": {"type": "float", "low": 1e-5, "high": 0.1, "log": True},
        "learning_rate_init": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
    },
    "DecisionTreeClassifier": {
        "max_depth": {"type": "int", "low": 3, "high": 40},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 50, "log": True},
        "criterion": {"type": "categorical", "choices": ["gini", "entropy"]},
    },
    "GradientBoostingClassifier": {
        "n_estimators": {"type": "int", "low": 50, "high": 300},
        "learning_rate": {"type": "float", "low": 0.02, "high": 0.3, "log": True},
        "max_depth": {"type": "int", "low": 2, "high": 6},
        "subsample": {"type": "float", "low": 0.6, "high": 1.0},
    },
    "AdaBoostClassifier": {
        "n_estimators": {"type": "int", "low": 50, "high": 400},
        "learning_rate": {"type": "float", "low": 0.01, "high": 2.0, "log": True},
    },
}


def to_param_value(v: Any) -> Any:
    """JSON lists in categorical choices become tuples (e.g. hidden_layer_sizes)."""
    return tuple(v) if isinstance(v, list) else v
