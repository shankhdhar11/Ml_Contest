
import re
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


RANDOM_STATE = 42

GRID_NUM = [
    "ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2",
    "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day",
]
GRID_CAT = ["substation_zone"]
GRID_BIN = ["is_weekend"]

PAY_NUM = [
    "txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h",
    "geo_distance_km", "device_trust_score", "ip_proxy_risk_index",
    "account_age_days", "failed_auth_attempts",
]
PAY_CAT = ["merchant_category"]
PAY_BIN = ["is_cross_border"]

SHOP_NUM = [
    "annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd",
    "days_since_last_order", "discount_affinity_pct", "return_rate_pct",
    "app_session_mins_wk",
]
SHOP_CAT = ["preferred_channel", "loyalty_tier"]


def _numeric(series):
    
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    s = series.astype("string").str.strip()
    s = s.str.replace(",", ".", regex=False)
    
    extracted = s.str.extract(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)", expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype(float)


def _category(series):
    s = series.astype("string").str.strip().str.lower()
    s = s.replace({
        "": pd.NA, "na": pd.NA, "n/a": pd.NA, "null": pd.NA,
        "none": pd.NA, "nan": pd.NA, "--": pd.NA, "unknown": pd.NA,
        "missing": pd.NA, "tbd": pd.NA, "error": pd.NA,
        "corrupt_sensor": pd.NA, "err_read": pd.NA,
    })
    s = s.astype(object)
    return s.where(pd.notna(s), np.nan)


def _binary(series):
    s = series.astype("string").str.strip().str.lower()
    mapping = {
        "1": 1.0, "1.0": 1.0, "true": 1.0, "yes": 1.0, "y": 1.0,
        "0": 0.0, "0.0": 0.0, "false": 0.0, "no": 0.0, "n": 0.0,
    }
    return s.map(mapping).astype(float)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    
    def __init__(self, track):
        self.track = track

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.track == "grid":
            out = pd.DataFrame(index=X.index)
            for c in GRID_NUM:
                out[c] = _numeric(X[c]) if c in X else np.nan
            for c in GRID_CAT:
                out[c] = _category(X[c]) if c in X else pd.NA
            for c in GRID_BIN:
                out[c] = _binary(X[c]) if c in X else np.nan

            hour = out["hour_of_day"].clip(0, 23)
            out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
            out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
            out["temp_squared"] = out["ambient_temp_c"] ** 2
            out["temp_humidity"] = out["ambient_temp_c"] * out["relative_humidity_pct"]
            out["industrial_weekend"] = out["industrial_activity_index"] * out["is_weekend"]
            return out

        if self.track == "pay":
            out = pd.DataFrame(index=X.index)
            for c in PAY_NUM:
                out[c] = _numeric(X[c]) if c in X else np.nan
            for c in PAY_CAT:
                out[c] = _category(X[c]) if c in X else pd.NA
            for c in PAY_BIN:
                out[c] = _binary(X[c]) if c in X else np.nan

            amount = out["txn_amount_usd"].clip(lower=0)
            out["log_txn_amount"] = np.log1p(amount)
            out["velocity_ratio"] = out["txn_velocity_1h"] / (out["txn_velocity_24h"] + 1.0)
            out["auth_amount_interaction"] = out["failed_auth_attempts"] * out["log_txn_amount"]
            out["device_proxy_interaction"] = (100.0 - out["device_trust_score"]) * out["ip_proxy_risk_index"]
            out["cross_border_distance"] = out["is_cross_border"] * out["geo_distance_km"]
            return out

        
        out = pd.DataFrame(index=X.index)
        for c in SHOP_NUM:
            out[c] = _numeric(X[c]) if c in X else np.nan
        for c in SHOP_CAT:
            out[c] = _category(X[c]) if c in X else pd.NA

        out["log_annual_spend"] = np.log1p(out["annual_spend_usd"].clip(lower=0))
        out["log_basket_size"] = np.log1p(out["avg_basket_size_usd"].clip(lower=0))
        out["spend_per_order"] = out["annual_spend_usd"] / (out["purchase_frequency_yr"] + 1.0)
        out["engagement_per_order"] = out["app_session_mins_wk"] / (out["purchase_frequency_yr"] + 1.0)
        out["recency_discount_interaction"] = out["days_since_last_order"] * out["discount_affinity_pct"] / 100.0
        return out



class FrameClipper(BaseEstimator, TransformerMixin):
    
    def __init__(self, track, lower_quantile=0.01, upper_quantile=0.99):
        self.track = track
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def _numeric_columns(self):
        if self.track == "grid":
            return GRID_NUM + ["is_weekend", "hour_sin", "hour_cos",
                               "temp_squared", "temp_humidity", "industrial_weekend"]
        if self.track == "pay":
            return PAY_NUM + ["is_cross_border", "log_txn_amount", "velocity_ratio",
                              "auth_amount_interaction", "device_proxy_interaction",
                              "cross_border_distance"]
        return SHOP_NUM + ["log_annual_spend", "log_basket_size", "spend_per_order",
                           "engagement_per_order", "recency_discount_interaction"]

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        cols = self._numeric_columns()
        self.lower_ = frame[cols].quantile(self.lower_quantile)
        self.upper_ = frame[cols].quantile(self.upper_quantile)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        cols = self._numeric_columns()
        frame.loc[:, cols] = frame[cols].clip(self.lower_, self.upper_, axis=1)
        return frame


def _make_preprocessor(track, scale_numeric=False):
    if track == "grid":
        numeric = GRID_NUM + [
            "is_weekend", "hour_sin", "hour_cos", "temp_squared",
            "temp_humidity", "industrial_weekend",
        ]
        categorical = GRID_CAT
    elif track == "pay":
        numeric = PAY_NUM + [
            "is_cross_border", "log_txn_amount", "velocity_ratio",
            "auth_amount_interaction", "device_proxy_interaction",
            "cross_border_distance",
        ]
        categorical = PAY_CAT
    else:
        numeric = SHOP_NUM + [
            "log_annual_spend", "log_basket_size", "spend_per_order",
            "engagement_per_order", "recency_discount_interaction",
        ]
        categorical = SHOP_CAT

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", RobustScaler()))
    numeric_pipe = Pipeline(num_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def train_gridvolt(X_train: pd.DataFrame, y_train: pd.Series):
    
    X = pd.DataFrame(X_train).copy()
    y = _numeric(pd.Series(y_train, index=X.index))
    valid = y.notna() & np.isfinite(y)
    X, y = X.loc[valid], y.loc[valid]
    if len(X) == 0:
        raise ValueError("GridVolt: no valid target rows were supplied.")

    
    pipe = Pipeline([
        ("features", FeatureBuilder("grid")),
        ("clip", FrameClipper("grid")),
        ("prep", _make_preprocessor("grid")),
        ("model", HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.065, max_iter=350,
            max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=2.0,
            random_state=RANDOM_STATE,
        )),
    ])
    pipe.fit(X, y)
    return pipe


def predict_gridvolt(model, X_test: pd.DataFrame) -> np.ndarray:
    
    preds = np.asarray(model.predict(pd.DataFrame(X_test)), dtype=float).reshape(-1)
    return np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)


def train_payshield(X_train: pd.DataFrame, y_train: pd.Series):
    
    X = pd.DataFrame(X_train).copy()
    y = _numeric(pd.Series(y_train, index=X.index))
    valid = y.isin([0, 1])
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if len(X) == 0 or y.nunique() < 2:
        raise ValueError("PayShield: training requires valid examples of both classes.")

    
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    def build():
        return Pipeline([
            ("features", FeatureBuilder("pay")),
            ("clip", FrameClipper("pay")),
            ("prep", _make_preprocessor("pay")),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.08, max_iter=250, max_leaf_nodes=25,
                min_samples_leaf=25, l2_regularization=2.0,
                random_state=RANDOM_STATE,
            )),
        ])

    temp = build()
    counts = y_fit.value_counts()
    weights = y_fit.map({0: len(y_fit) / (2.0 * counts[0]),
                         1: len(y_fit) / (2.0 * counts[1])}).to_numpy()
    temp.fit(X_fit, y_fit, model__sample_weight=weights)
    probabilities = temp.predict_proba(X_val)[:, 1]

    best_threshold, best_f1 = 0.50, -1.0
    for threshold in np.arange(0.15, 0.751, 0.01):
        score = f1_score(y_val, (probabilities >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_threshold = score, float(threshold)

    final_model = build()
    counts = y.value_counts()
    weights = y.map({0: len(y) / (2.0 * counts[0]),
                     1: len(y) / (2.0 * counts[1])}).to_numpy()
    final_model.fit(X, y, model__sample_weight=weights)
    return {"pipeline": final_model, "threshold": best_threshold}


def predict_payshield(model, X_test: pd.DataFrame) -> np.ndarray:
    
    X = pd.DataFrame(X_test)
    probabilities = model["pipeline"].predict_proba(X)[:, 1]
    return (probabilities >= float(model["threshold"])).astype(int)


def train_shopsphere(X_train: pd.DataFrame):
    
    X = pd.DataFrame(X_train).copy()
    pipe = Pipeline([
        ("features", FeatureBuilder("shop")),
        ("clip", FrameClipper("shop")),
        ("prep", _make_preprocessor("shop", scale_numeric=True)),
        ("cluster", KMeans(
            n_clusters=5, init="k-means++", n_init=20,
            max_iter=400, random_state=RANDOM_STATE,
        )),
    ])
    pipe.fit(X)
    return pipe


def predict_shopsphere(model, X_test: pd.DataFrame) -> np.ndarray:
    
    preds = np.asarray(model.predict(pd.DataFrame(X_test)), dtype=int).reshape(-1)
    return np.clip(preds, 0, 4)
