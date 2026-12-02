import argparse
import json
import math
import warnings
import re
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

@dataclass(frozen=True)
class Config:
    random_state: int = 42
    interval_min: int = 30
    rows_per_day_expected: int = 21
    primary_horizon_h: int = 2
    horizons_h: Tuple[int, ...] = (1, 2, 3)

    n_train_days: int = 255
    n_val_days: int = 54
    n_test_days: int = 56

    warning_q: float = 0.95
    severe_q: float = 0.975
    critical_q: float = 0.99

    range_low_q: float = 0.01
    range_high_q: float = 0.99
    knn_k: int = 5
    local_support_q: float = 0.95

    ad_range_pairs: Tuple[Tuple[float, float], ...] = (
        (0.005, 0.995),
        (0.010, 0.990),
        (0.025, 0.975),
    )
    ad_local_support_qs: Tuple[float, ...] = (0.90, 0.95, 0.975)

    holdout_q: float = 0.75
    ridge_alpha: float = 1.0  

    ach_base: float = 0.4
    ach_scenarios: Tuple[float, ...] = (0.4, 0.6, 0.8)

    selective_coverages: Tuple[float, ...] = (1.00, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50)


CFG = Config()

def ensure_columns(df: pd.DataFrame, cols: Iterable[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(err)),
    }


def trapezoid_rolling_by_day(
    df: pd.DataFrame,
    value_col: str,
    horizon_h: int,
    direction: str,
    interval_h: float,
) -> pd.Series:
    """Rolling trapezoidal integral that never crosses day boundaries.

    direction='hist'   => [t-H, t]
    direction='future' => [t, t+H]
    """
    n_intervals = int(round(horizon_h / interval_h))
    if not np.isclose(n_intervals * interval_h, horizon_h):
        raise ValueError("Horizon is not an integer multiple of the sampling interval")
    n_points = n_intervals + 1

    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, idx in df.groupby("date", sort=True).groups.items():
        idx = list(idx)
        values = df.loc[idx, value_col].to_numpy(dtype=float)
        n = len(values)
        if n < n_points:
            continue

        if direction == "hist":
            for end in range(n_points - 1, n):
                start = end - n_points + 1
                v = values[start : end + 1]
                out.loc[idx[end]] = float(np.trapezoid(v, dx=interval_h))
        elif direction == "future":
            for start in range(0, n - n_points + 1):
                end = start + n_points
                v = values[start:end]
                out.loc[idx[start]] = float(np.trapezoid(v, dx=interval_h))
        else:
            raise ValueError("direction must be 'hist' or 'future'")
    return out


def make_models(cfg: Config = CFG) -> Dict[str, object]:
    return {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.9,
            random_state=cfg.random_state,
            loss="squared_error",
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=350,
            max_features=0.8,
            min_samples_leaf=2,
            random_state=cfg.random_state,
            n_jobs=-1,
        ),
    }


def sanitize_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    sanitize_for_csv(df).to_csv(path, index=False, encoding="utf-8-sig")

def load_and_prepare(path: Path, cfg: Config = CFG) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)

    required = [
        "timestamp",
        "indoor_co2_ppm",
        "outdoor_co2_ppm",
        "daily_arrival_passengers",
        "daily_departure_passengers",
        "daily_total_passengers_arr_plus_dep",
        "daily_service_disruption_flag",
        "scheduled_flights_prev30",
        "scheduled_flights_next30",
        "scheduled_flights_prev60",
        "scheduled_flights_next60",
        "est_departure_passengers_prev30",
        "est_departure_passengers_next30",
        "est_departure_passengers_prev60",
        "est_departure_passengers_next60",
    ]
    ensure_columns(df, required)

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["date"] = df["timestamp"].dt.normalize()
    df["time"] = df["timestamp"].dt.strftime("%H:%M")
    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["dow"] = df["timestamp"].dt.dayofweek

    numeric_cols = [
        "indoor_co2_ppm", "outdoor_co2_ppm",
        "daily_arrival_passengers", "daily_departure_passengers",
        "daily_total_passengers_arr_plus_dep", "daily_service_disruption_flag",
        "scheduled_flights_prev30", "scheduled_flights_next30",
        "scheduled_flights_prev60", "scheduled_flights_next60",
        "est_departure_passengers_prev30", "est_departure_passengers_next30",
        "est_departure_passengers_prev60", "est_departure_passengers_next60",
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["indoor_minus_outdoor_ppm_recalc"] = df["indoor_co2_ppm"] - df["outdoor_co2_ppm"]
    df["excess_co2_ppm_recalc"] = df["indoor_minus_outdoor_ppm_recalc"].clip(lower=0.0)

    tod_h = df["hour"] + df["minute"] / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * tod_h / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * tod_h / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7.0)

    for base in ["indoor_co2_ppm", "outdoor_co2_ppm", "excess_co2_ppm_recalc"]:
        for lag in [1, 2]:
            df[f"{base}_lag{lag}"] = df.groupby("date")[base].shift(lag)

    interval_h = cfg.interval_min / 60.0
    for h in cfg.horizons_h:
        for prefix, col in [
            ("abs", "indoor_co2_ppm"),
            ("exc", "excess_co2_ppm_recalc"),
        ]:
            df[f"hist_{prefix}_{h}h_recalc"] = trapezoid_rolling_by_day(
                df, col, h, "hist", interval_h
            )
            df[f"future_{prefix}_{h}h_recalc"] = trapezoid_rolling_by_day(
                df, col, h, "future", interval_h
            )

    qc_rows = []
    qc_rows.append(("n_rows", len(df)))
    qc_rows.append(("n_unique_days", df["date"].nunique()))
    qc_rows.append(("duplicate_timestamps", int(df["timestamp"].duplicated().sum())))
    qc_rows.append(("indoor_lt_outdoor_count", int((df["indoor_co2_ppm"] < df["outdoor_co2_ppm"]).sum())))
    qc_rows.append(("negative_indoor_count", int((df["indoor_co2_ppm"] < 0).sum())))
    qc_rows.append(("negative_outdoor_count", int((df["outdoor_co2_ppm"] < 0).sum())))
    qc_rows.append(("negative_daily_departures", int((df["daily_departure_passengers"] < 0).sum())))

    rows_per_day = df.groupby("date").size()
    qc_rows.append(("days_not_expected_rows", int((rows_per_day != cfg.rows_per_day_expected).sum())))
    qc_rows.append(("min_rows_per_day", int(rows_per_day.min())))
    qc_rows.append(("max_rows_per_day", int(rows_per_day.max())))

    passenger_balance = (
        df["daily_arrival_passengers"] + df["daily_departure_passengers"]
        - df["daily_total_passengers_arr_plus_dep"]
    ).abs()
    qc_rows.append(("max_daily_passenger_balance_error", float(passenger_balance.max())))

    for h in cfg.horizons_h:
        for kind in ["hist", "future"]:
            for prefix in ["abs", "exc"]:
                original = f"{kind}_{prefix}_{h}h_ppm_h"
                recalced = f"{kind}_{prefix}_{h}h_recalc"
                if original in df.columns:
                    diff = (pd.to_numeric(df[original], errors="coerce") - df[recalced]).abs()
                    qc_rows.append((f"max_abs_diff_{original}_vs_recalc", float(diff.max(skipna=True))))

    qc = pd.DataFrame(qc_rows, columns=["check", "value"])
    return df, qc

def feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    co2_time = [
        "indoor_co2_ppm",
        "outdoor_co2_ppm",
        "excess_co2_ppm_recalc",
        "indoor_co2_ppm_lag1",
        "indoor_co2_ppm_lag2",
        "outdoor_co2_ppm_lag1",
        "outdoor_co2_ppm_lag2",
        "excess_co2_ppm_recalc_lag1",
        "excess_co2_ppm_recalc_lag2",
        "hist_exc_1h_recalc",
        "hist_exc_2h_recalc",
        "hist_abs_1h_recalc",
        "hist_abs_2h_recalc",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ]

    schedule = co2_time + [
        "scheduled_flights_prev30",
        "scheduled_flights_next30",
        "scheduled_flights_prev60",
        "scheduled_flights_next60",
    ]

    retrospective = schedule + [
        "est_departure_passengers_prev30",
        "est_departure_passengers_next30",
        "est_departure_passengers_prev60",
        "est_departure_passengers_next60",
        "daily_arrival_passengers",
        "daily_departure_passengers",
        "daily_total_passengers_arr_plus_dep",
        "daily_service_disruption_flag",
    ]

    if "template_allocation_coverage_ratio" in df.columns:
        retrospective.append("template_allocation_coverage_ratio")

    return {
        "co2_time": co2_time,
        "primary_schedule": schedule,
        "retrospective_passenger_enriched": retrospective,
    }


def chronological_day_split(df: pd.DataFrame, cfg: Config = CFG) -> Dict[str, np.ndarray]:
    dates = np.array(sorted(df["date"].dropna().unique()))
    if len(dates) != cfg.n_train_days + cfg.n_val_days + cfg.n_test_days:
        n = len(dates)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        n_test = n - n_train - n_val
        return {
            "train": dates[:n_train],
            "validation": dates[n_train:n_train+n_val],
            "test": dates[n_train+n_val:n_train+n_val+n_test],
        }

    a = cfg.n_train_days
    b = a + cfg.n_val_days
    return {
        "train": dates[:a],
        "validation": dates[a:b],
        "test": dates[b:],
    }


def supervised_subset(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    days: Sequence[pd.Timestamp],
) -> pd.DataFrame:
    cols = list(dict.fromkeys(["timestamp", "date"] + list(features) + [target]))
    x = df.loc[df["date"].isin(days), cols].copy()
    x = x.dropna(subset=list(features) + [target])
    return x

def build_daily_summary(df: pd.DataFrame) -> pd.DataFrame:
    first_cols = [
        "daily_arrival_passengers",
        "daily_departure_passengers",
        "daily_total_passengers_arr_plus_dep",
        "daily_service_disruption_flag",
    ]
    if "daily_service_note" in df.columns:
        first_cols.append("daily_service_note")
    if "template_allocation_coverage_ratio" in df.columns:
        first_cols.append("template_allocation_coverage_ratio")

    g = df.groupby("date", sort=True)
    daily = pd.DataFrame({
        "date": g.size().index,
        "n_observations": g.size().values,
        "mean_indoor_co2_ppm": g["indoor_co2_ppm"].mean().values,
        "max_indoor_co2_ppm": g["indoor_co2_ppm"].max().values,
        "mean_outdoor_co2_ppm": g["outdoor_co2_ppm"].mean().values,
        "mean_excess_co2_ppm": g["excess_co2_ppm_recalc"].mean().values,
        "max_excess_co2_ppm": g["excess_co2_ppm_recalc"].max().values,
        "max_hist_exc_2h_ppm_h": g["hist_exc_2h_recalc"].max().values,
        "max_future_exc_2h_ppm_h": g["future_exc_2h_recalc"].max().values,
        "max_hist_abs_2h_ppm_h": g["hist_abs_2h_recalc"].max().values,
        "max_future_abs_2h_ppm_h": g["future_abs_2h_recalc"].max().values,
    })
    for c in first_cols:
        daily[c] = g[c].first().values

    daily["zero_departure_day"] = (daily["daily_departure_passengers"] == 0).astype(int)
    return daily


def correlation_tables(df: pd.DataFrame, daily: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    point_vars = [
        "indoor_co2_ppm", "outdoor_co2_ppm", "excess_co2_ppm_recalc",
        "hist_exc_2h_recalc", "hist_abs_2h_recalc",
        "scheduled_flights_prev30", "scheduled_flights_next30",
        "est_departure_passengers_prev30", "est_departure_passengers_next30",
    ]
    point_vars = [c for c in point_vars if c in df.columns]
    corr_point = df[point_vars].corr(method="spearman")
    corr_point.index.name = "variable"
    corr_point = corr_point.reset_index()

    daily_vars = [
        "daily_arrival_passengers", "daily_departure_passengers",
        "daily_total_passengers_arr_plus_dep",
        "mean_indoor_co2_ppm", "max_indoor_co2_ppm",
        "max_hist_exc_2h_ppm_h", "max_hist_abs_2h_ppm_h",
    ]
    corr_daily = daily[daily_vars].corr(method="spearman")
    corr_daily.index.name = "variable"
    corr_daily = corr_daily.reset_index()
    return corr_point, corr_daily


def exposure_metric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in CFG.horizons_h:
        a = df[f"hist_abs_{h}h_recalc"]
        e = df[f"hist_exc_{h}h_recalc"]
        v = pd.concat([a, e], axis=1).dropna()
        rows.append({
            "horizon_h": h,
            "n": len(v),
            "corr_pearson_abs_vs_excess": float(v.iloc[:, 0].corr(v.iloc[:, 1], method="pearson")),
            "corr_spearman_abs_vs_excess": float(v.iloc[:, 0].corr(v.iloc[:, 1], method="spearman")),
            "mean_abs_ppm_h": float(v.iloc[:, 0].mean()),
            "mean_excess_ppm_h": float(v.iloc[:, 1].mean()),
            "max_abs_ppm_h": float(v.iloc[:, 0].max()),
            "max_excess_ppm_h": float(v.iloc[:, 1].max()),
        })
    return pd.DataFrame(rows)

def evaluate_horizons(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    primary_features: Sequence[str],
    cfg: Config = CFG,
) -> Tuple[pd.DataFrame, Dict[Tuple[int, str], pd.DataFrame]]:
    rows = []
    prediction_tables: Dict[Tuple[int, str], pd.DataFrame] = {}

    for h in cfg.horizons_h:
        target = f"future_exc_{h}h_recalc"
        train = supervised_subset(df, primary_features, target, splits["train"])
        val = supervised_subset(df, primary_features, target, splits["validation"])
        test = supervised_subset(df, primary_features, target, splits["test"])

        Xtr, ytr = train[list(primary_features)], train[target]
        Xte, yte = test[list(primary_features)], test[target]

        base_pred = h * test["excess_co2_ppm_recalc"].to_numpy(float)
        m = metrics(yte, base_pred)
        rows.append({"horizon_h": h, "model": "StationaryExcess", "split": "test", **m})

        pred_frame = test[["timestamp", "date", target]].copy()
        pred_frame["StationaryExcess"] = base_pred

        for name, model in make_models(cfg).items():
            fitted = clone(model).fit(Xtr, ytr)
            pred = fitted.predict(Xte)
            m = metrics(yte, pred)
            rows.append({"horizon_h": h, "model": name, "split": "test", **m})
            pred_frame[name] = pred

            if len(val):
                pv = fitted.predict(val[list(primary_features)])
                mv = metrics(val[target], pv)
                rows.append({"horizon_h": h, "model": name, "split": "validation", **mv})

        prediction_tables[(h, "excess")] = pred_frame

    return pd.DataFrame(rows), prediction_tables


def compare_feature_sets_2h(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    feature_dict: Dict[str, List[str]],
    cfg: Config = CFG,
) -> pd.DataFrame:
    target = "future_exc_2h_recalc"
    rows = []

    for fs_name, features in feature_dict.items():
        train = supervised_subset(df, features, target, splits["train"])
        test = supervised_subset(df, features, target, splits["test"])
        for model_name, model in make_models(cfg).items():
            fitted = clone(model).fit(train[features], train[target])
            pred = fitted.predict(test[features])
            rows.append({
                "feature_set": fs_name,
                "model": model_name,
                **metrics(test[target], pred),
            })
    return pd.DataFrame(rows)


def absolute_endpoint_robustness(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    features: Sequence[str],
    cfg: Config = CFG,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target = "future_abs_2h_recalc"
    train = supervised_subset(df, features, target, splits["train"])
    test = supervised_subset(df, features, target, splits["test"])

    rows = []
    pred_table = test[["timestamp", "date", target]].copy()

    base = cfg.primary_horizon_h * test["indoor_co2_ppm"].to_numpy(float)
    rows.append({"model": "StationaryIndoorCO2", **metrics(test[target], base)})
    pred_table["StationaryIndoorCO2"] = base

    for name, model in make_models(cfg).items():
        fitted = clone(model).fit(train[list(features)], train[target])
        pred = fitted.predict(test[list(features)])
        rows.append({"model": name, **metrics(test[target], pred)})
        pred_table[name] = pred
    return pd.DataFrame(rows), pred_table

def training_thresholds(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    features: Sequence[str],
    cfg: Config = CFG,
) -> Dict[str, float]:

    target = "future_exc_2h_recalc"
    tr = supervised_subset(df, features, target, splits["train"])
    s = tr["hist_exc_2h_recalc"].dropna()
    return {
        "warning": float(s.quantile(cfg.warning_q)),
        "severe": float(s.quantile(cfg.severe_q)),
        "critical": float(s.quantile(cfg.critical_q)),
    }


def severity_label(values: pd.Series, thresholds: Dict[str, float]) -> pd.Series:
    v = values.to_numpy(float)
    labels = np.full(len(v), "normal", dtype=object)
    labels[v >= thresholds["warning"]] = "warning"
    labels[v >= thresholds["severe"]] = "severe"
    labels[v >= thresholds["critical"]] = "critical"
    return pd.Series(labels, index=values.index)


def severity_performance(
    prediction_table: pd.DataFrame,
    target_col: str,
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    y = prediction_table[target_col]
    subsets = {
        "all": pd.Series(True, index=prediction_table.index),
        "warning_or_higher": y >= thresholds["warning"],
        "severe_or_higher": y >= thresholds["severe"],
        "critical_or_higher": y >= thresholds["critical"],
    }
    rows = []
    for subset_name, mask in subsets.items():
        for model in ["GradientBoosting", "RandomForest"]:
            if model not in prediction_table.columns or int(mask.sum()) == 0:
                continue
            m = metrics(y[mask], prediction_table.loc[mask, model])
            rows.append({"subset": subset_name, "model": model, **m})
    return pd.DataFrame(rows)


def applicability_domain(
    train_X: pd.DataFrame,
    test_X: pd.DataFrame,
    cfg: Config = CFG,
    training_loo: bool = False,
) -> pd.DataFrame:
    Xtr = train_X.astype(float).copy()
    Xte = test_X.astype(float).copy()

    low = Xtr.quantile(cfg.range_low_q)
    high = Xtr.quantile(cfg.range_high_q)
    width = high - low

    range_scores = []
    for _, row in Xte.iterrows():
        scores = []
        for c in Xtr.columns:
            w = float(width[c])
            if not np.isfinite(w) or abs(w) < 1e-12:
                scores.append(0.0)
                continue
            x = float(row[c])
            l = float(low[c])
            u = float(high[c])
            scores.append(max(0.0, (x-u)/w, (l-x)/w))
        range_scores.append(max(scores) if scores else 0.0)

    scaler = StandardScaler().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    Zte = scaler.transform(Xte)

    nn_train = NearestNeighbors(n_neighbors=cfg.knn_k + 1).fit(Ztr)
    d_train, _ = nn_train.kneighbors(Ztr)
    loo_mean = d_train[:, 1:cfg.knn_k+1].mean(axis=1)
    local_ref = float(np.quantile(loo_mean, cfg.local_support_q))
    if local_ref <= 0:
        local_ref = 1.0

    nn = NearestNeighbors(n_neighbors=cfg.knn_k).fit(Ztr)
    d_test, _ = nn.kneighbors(Zte)
    local_mean = d_test.mean(axis=1)
    if training_loo:
        if not Xtr.equals(Xte):
            raise ValueError("LOO requires identical training and evaluation rows")
        local_mean = loo_mean
    local_score = local_mean / local_ref

    result = pd.DataFrame({
        "range_score": np.asarray(range_scores, dtype=float),
        "local_score": np.asarray(local_score, dtype=float),
    }, index=test_X.index)
    result["in_domain"] = (
        (result["range_score"] <= 1e-12) & (result["local_score"] <= 1.0)
    )
    return result


def domain_performance(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    features: Sequence[str],
    cfg: Config = CFG,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target = "future_exc_2h_recalc"
    train = supervised_subset(df, features, target, splits["train"])
    test = supervised_subset(df, features, target, splits["test"])

    ad = applicability_domain(train[list(features)], test[list(features)], cfg)
    detail_cols = [
        "timestamp", "date", target,
        "hist_exc_2h_recalc", "excess_co2_ppm_recalc", "indoor_co2_ppm",
    ]
    detail = test[detail_cols].copy()
    detail = detail.join(ad)

    r = detail["range_score"].to_numpy(float)
    l = detail["local_score"].to_numpy(float)
    detail["support_score"] = np.where(r <= 1e-12, l, np.maximum(l, 1.0 + r))

    rows = []
    for model_name, model in make_models(cfg).items():
        fitted = clone(model).fit(train[list(features)], train[target])
        pred = fitted.predict(test[list(features)])
        detail[f"pred_{model_name}"] = pred

        for label, mask in {
            "in_domain": detail["in_domain"],
            "out_of_domain": ~detail["in_domain"],
        }.items():
            if int(mask.sum()) == 0:
                continue
            rows.append({
                "domain": label,
                "model": model_name,
                **metrics(detail.loc[mask, target], detail.loc[mask, f"pred_{model_name}"]),
            })

    return pd.DataFrame(rows), detail

def range_holdout_test(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    features: Sequence[str],
    holdout_variable: str,
    cfg: Config = CFG,
) -> pd.DataFrame:
    target = "future_exc_2h_recalc"
    train = supervised_subset(df, features, target, splits["train"])
    test = supervised_subset(df, features, target, splits["test"])

    if holdout_variable not in train.columns:
        train[holdout_variable] = df.loc[train.index, holdout_variable]
    if holdout_variable not in test.columns:
        test[holdout_variable] = df.loc[test.index, holdout_variable]

    cutoff = float(train[holdout_variable].quantile(cfg.holdout_q))
    train_routine = train[train[holdout_variable] <= cutoff].dropna(subset=[holdout_variable])
    test_in = test[test[holdout_variable] <= cutoff].dropna(subset=[holdout_variable])
    test_ext = test[test[holdout_variable] > cutoff].dropna(subset=[holdout_variable])

    models = make_models(cfg)
    models["RidgeRegression"] = make_pipeline(StandardScaler(), Ridge(alpha=cfg.ridge_alpha))
    mean_in = float(test_in[target].mean()) if len(test_in) else np.nan
    mean_ext = float(test_ext[target].mean()) if len(test_ext) else np.nan
    base_in = metrics(test_in[target], cfg.primary_horizon_h * test_in["excess_co2_ppm_recalc"]) if len(test_in) else {"mae": np.nan, "rmse": np.nan}
    base_ext = metrics(test_ext[target], cfg.primary_horizon_h * test_ext["excess_co2_ppm_recalc"]) if len(test_ext) else {"mae": np.nan, "rmse": np.nan}

    def ratio(num, den):
        return float(num / den) if np.isfinite(den) and den > 0 else np.nan

    rows = []
    for model_name, model in models.items():
        fitted = clone(model).fit(train_routine[list(features)], train_routine[target])
        pred_in = fitted.predict(test_in[list(features)]) if len(test_in) else np.array([])
        pred_ext = fitted.predict(test_ext[list(features)]) if len(test_ext) else np.array([])

        m_in = metrics(test_in[target], pred_in) if len(test_in) else {k: np.nan for k in ["n","r2","rmse","mae","bias"]}
        m_ext = metrics(test_ext[target], pred_ext) if len(test_ext) else {k: np.nan for k in ["n","r2","rmse","mae","bias"]}

        edr = float(m_ext["rmse"] / m_in["rmse"]) if np.isfinite(m_ext["rmse"]) and np.isfinite(m_in["rmse"]) and m_in["rmse"] > 0 else np.nan
        bias_pct = float(100 * m_ext["bias"] / mean_ext) if mean_ext and np.isfinite(mean_ext) else np.nan

        rows.append({
            "holdout_variable": holdout_variable,
            "cutoff_q": cfg.holdout_q,
            "cutoff": cutoff,
            "model": model_name,
            "n_train_routine": len(train_routine),
            "n_test_in_range": int(m_in["n"]) if np.isfinite(m_in["n"]) else 0,
            "n_test_extrapolation": int(m_ext["n"]) if np.isfinite(m_ext["n"]) else 0,
            "rmse_in_range": m_in["rmse"],
            "rmse_extrapolation": m_ext["rmse"],
            "mae_in_range": m_in["mae"],
            "mae_extrapolation": m_ext["mae"],
            "bias_extrapolation": m_ext["bias"],
            "mean_observed_extrapolation": mean_ext,
            "bias_pct_of_mean_extrapolation": bias_pct,
            "edr": edr,
            "mean_observed_in_range": mean_in,
            "nrmse_in_range": ratio(m_in["rmse"], mean_in),
            "nrmse_extrapolation": ratio(m_ext["rmse"], mean_ext),
            "persistence_mae_in_range": base_in["mae"],
            "persistence_mae_extrapolation": base_ext["mae"],
            "persistence_rmse_in_range": base_in["rmse"],
            "persistence_rmse_extrapolation": base_ext["rmse"],
            "mae_skill_in_range": 1 - ratio(m_in["mae"], base_in["mae"]),
            "mae_skill_extrapolation": 1 - ratio(m_ext["mae"], base_ext["mae"]),
            "negative_predictions_in_range": int((pred_in < 0).sum()),
            "negative_predictions_extrapolation": int((pred_ext < 0).sum()),
            "ridge_alpha": cfg.ridge_alpha if model_name == "RidgeRegression" else np.nan,
        })
    return pd.DataFrame(rows)

def binary_event_metrics(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Dict[str, float]:
    """Binary event-detection metrics with severe future exposure as the event."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have the same length")

    tp = int(np.sum(yt & yp))
    tn = int(np.sum(~yt & ~yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))

    def safe_div(a: float, b: float) -> float:
        return float(a / b) if b else np.nan

    return {
        "n": int(len(yt)),
        "event_n": int(np.sum(yt)),
        "non_event_n": int(np.sum(~yt)),
        "event_prevalence": safe_div(np.sum(yt), len(yt)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "precision": safe_div(tp, tp + fp),
        "npv": safe_div(tn, tn + fn),
        "false_negative_rate": safe_div(fn, tp + fn),
        "false_positive_rate": safe_div(fp, tn + fp),
        "accuracy": safe_div(tp + tn, len(yt)),
    }


def future_severe_detection(
    detail: pd.DataFrame,
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Evaluate severe-event detection overall and by applicability domain.

    The severe threshold is estimated from training data only. No decision
    threshold is tuned on the chronological test set.
    """
    severe = float(thresholds["severe"])
    y_event = detail["future_exc_2h_recalc"].to_numpy(float) >= severe
    rows = []

    subset_masks = {
        "all": np.ones(len(detail), dtype=bool),
        "in_domain": detail["in_domain"].to_numpy(bool),
        "out_of_domain": ~detail["in_domain"].to_numpy(bool),
    }

    predictors = {
        "MeasuredCurrentState": detail["hist_exc_2h_recalc"].to_numpy(float) >= severe,
        "GradientBoosting": detail["pred_GradientBoosting"].to_numpy(float) >= severe,
        "RandomForest": detail["pred_RandomForest"].to_numpy(float) >= severe,
    }

    for subset_name, mask in subset_masks.items():
        for model_name, pred_event in predictors.items():
            if int(np.sum(mask)) == 0:
                continue
            m = binary_event_metrics(y_event[mask], pred_event[mask])
            rows.append({
                "subset": subset_name,
                "model": model_name,
                "severe_threshold_ppm_h": severe,
                **m,
            })
    return pd.DataFrame(rows)


def selective_prediction_risk_coverage(
    detail: pd.DataFrame,
    thresholds: Dict[str, float],
    cfg: Config = CFG,
) -> pd.DataFrame:
    """Risk--coverage analysis using training-defined applicability support.

    Test records are ranked only by the feature-space support score. At lower
    coverage, the least-supported records are deferred. This is a selective
    prediction analysis, not post-hoc error filtering: observed test outcomes
    are never used to decide which records are retained.
    """
    severe = float(thresholds["severe"])
    y = detail["future_exc_2h_recalc"].to_numpy(float)
    future_severe = y >= severe
    score = detail["support_score"].to_numpy(float)
    order = np.argsort(score, kind="mergesort")
    n = len(detail)
    total_severe = int(np.sum(future_severe))
    rows = []

    for model_name in ["GradientBoosting", "RandomForest"]:
        pred = detail[f"pred_{model_name}"].to_numpy(float)

        for requested_coverage in cfg.selective_coverages:
            n_keep = max(1, min(n, int(math.ceil(requested_coverage * n))))
            accepted_idx = order[:n_keep]
            accepted = np.zeros(n, dtype=bool)
            accepted[accepted_idx] = True

            reg = metrics(y[accepted], pred[accepted])
            cls = binary_event_metrics(
                future_severe[accepted],
                pred[accepted] >= severe,
            )
            severe_retained = int(np.sum(future_severe & accepted))
            severe_deferred = total_severe - severe_retained

            rows.append({
                "model": model_name,
                "gate": f"support_rank_{requested_coverage:.2f}",
                "requested_coverage": requested_coverage,
                "accepted_n": int(np.sum(accepted)),
                "deferred_n": int(np.sum(~accepted)),
                "actual_coverage": float(np.mean(accepted)),
                "max_support_score_accepted": float(np.max(score[accepted])),
                "rmse": reg["rmse"],
                "mae": reg["mae"],
                "bias": reg["bias"],
                "r2": reg["r2"],
                "accepted_future_severe_n": severe_retained,
                "deferred_future_severe_n": severe_deferred,
                "future_severe_retained_fraction": (
                    float(severe_retained / total_severe) if total_severe else np.nan
                ),
                "accepted_severe_sensitivity": cls["sensitivity"],
                "accepted_severe_false_negative_rate": cls["false_negative_rate"],
                "accepted_severe_precision": cls["precision"],
            })

        accepted = detail["in_domain"].to_numpy(bool)
        if int(np.sum(accepted)):
            reg = metrics(y[accepted], pred[accepted])
            cls = binary_event_metrics(
                future_severe[accepted],
                pred[accepted] >= severe,
            )
            severe_retained = int(np.sum(future_severe & accepted))
            rows.append({
                "model": model_name,
                "gate": "fixed_in_domain",
                "requested_coverage": np.nan,
                "accepted_n": int(np.sum(accepted)),
                "deferred_n": int(np.sum(~accepted)),
                "actual_coverage": float(np.mean(accepted)),
                "max_support_score_accepted": float(np.max(score[accepted])),
                "rmse": reg["rmse"],
                "mae": reg["mae"],
                "bias": reg["bias"],
                "r2": reg["r2"],
                "accepted_future_severe_n": severe_retained,
                "deferred_future_severe_n": total_severe - severe_retained,
                "future_severe_retained_fraction": (
                    float(severe_retained / total_severe) if total_severe else np.nan
                ),
                "accepted_severe_sensitivity": cls["sensitivity"],
                "accepted_severe_false_negative_rate": cls["false_negative_rate"],
                "accepted_severe_precision": cls["precision"],
            })

    return pd.DataFrame(rows)


def supervisory_policy_analysis(
    detail: pd.DataFrame,
    thresholds: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare forecast-only and reliability-aware supervisory policies.

    Three policy concepts are evaluated without fitting any new threshold to the
    test set:

    1. forecast_only: escalate only when predicted future 2-h exposure is severe.
    2. measured_plus_forecast: escalate when the measured historical 2-h state
       is already severe OR the forecast is severe.
    3. reliability_aware: escalate for measured/predicted severe states; when a
       non-severe forecast is OOD, defer automatic authority to operator review
       rather than treating that forecast as evidence for normal operation.

    "Defer" is not counted as a successful prediction. It is a supervisory
    action indicating that the model should not autonomously authorize a normal
    ventilation state outside empirical support.
    """
    severe = float(thresholds["severe"])
    y_future_severe = detail["future_exc_2h_recalc"].to_numpy(float) >= severe
    measured_severe = detail["hist_exc_2h_recalc"].to_numpy(float) >= severe
    ood = ~detail["in_domain"].to_numpy(bool)

    rows = []
    action_detail = detail[[
        "timestamp", "date", "future_exc_2h_recalc", "hist_exc_2h_recalc",
        "in_domain", "range_score", "local_score", "support_score",
    ]].copy()
    action_detail["observed_future_severe"] = y_future_severe
    action_detail["measured_current_severe"] = measured_severe

    for model_name in ["GradientBoosting", "RandomForest"]:
        pred = detail[f"pred_{model_name}"].to_numpy(float)
        pred_severe = pred >= severe
        action_detail[f"pred_{model_name}"] = pred
        action_detail[f"predicted_severe_{model_name}"] = pred_severe

        policies = {}
        policies["forecast_only"] = np.where(pred_severe, "escalate", "normal")
        policies["measured_plus_forecast"] = np.where(
            measured_severe | pred_severe, "escalate", "normal"
        )

        reliability_action = np.full(len(detail), "normal", dtype=object)
        reliability_action[ood] = "defer"
        reliability_action[measured_severe | pred_severe] = "escalate"
        policies["reliability_aware"] = reliability_action

        for policy_name, action in policies.items():
            action = np.asarray(action, dtype=object)
            action_detail[f"action_{model_name}_{policy_name}"] = action

            escalate = action == "escalate"
            defer = action == "defer"
            normal = action == "normal"
            severe_n = int(np.sum(y_future_severe))
            nonsevere = ~y_future_severe
            nonsevere_n = int(np.sum(nonsevere))

            severe_escalate = int(np.sum(y_future_severe & escalate))
            severe_defer = int(np.sum(y_future_severe & defer))
            severe_normal = int(np.sum(y_future_severe & normal))
            nonsevere_escalate = int(np.sum(nonsevere & escalate))
            nonsevere_defer = int(np.sum(nonsevere & defer))

            rows.append({
                "model": model_name,
                "policy": policy_name,
                "severe_threshold_ppm_h": severe,
                "n": len(detail),
                "future_severe_n": severe_n,
                "escalate_n": int(np.sum(escalate)),
                "defer_n": int(np.sum(defer)),
                "normal_n": int(np.sum(normal)),
                "escalate_rate": float(np.mean(escalate)),
                "defer_rate": float(np.mean(defer)),
                "normal_rate": float(np.mean(normal)),
                "future_severe_escalate_n": severe_escalate,
                "future_severe_defer_n": severe_defer,
                "future_severe_normal_n": severe_normal,
                "future_severe_escalate_rate": (
                    float(severe_escalate / severe_n) if severe_n else np.nan
                ),
                "future_severe_defer_rate": (
                    float(severe_defer / severe_n) if severe_n else np.nan
                ),
                "future_severe_normal_rate": (
                    float(severe_normal / severe_n) if severe_n else np.nan
                ),
                "future_severe_escalate_or_defer_rate": (
                    float((severe_escalate + severe_defer) / severe_n) if severe_n else np.nan
                ),
                "nonsevere_escalate_n": nonsevere_escalate,
                "nonsevere_defer_n": nonsevere_defer,
                "nonsevere_escalate_rate": (
                    float(nonsevere_escalate / nonsevere_n) if nonsevere_n else np.nan
                ),
                "nonsevere_defer_rate": (
                    float(nonsevere_defer / nonsevere_n) if nonsevere_n else np.nan
                ),
            })

    return pd.DataFrame(rows), action_detail


def severe_day_event_robustness(
    action_detail: pd.DataFrame,
    cfg: Config = CFG,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse repeated 30-min severe records to day- and episode-level units.

    The record-level test observations are serially correlated. To avoid
    treating every overlapping 2-h window as an independent severe event, this
    robustness analysis reports two coarser units:

    * severe day: a calendar day containing >=1 observed future-severe record;
    * severe episode: consecutive future-severe records separated by no more
      than one sampling interval (30 min by default).

    For each unit, the primary robustness outcome is the action at the FIRST
    observed future-severe record. A unit is "initially protected" when that
    first action is either ``escalate`` or ``defer``; ``defer`` means automatic
    normal authorization is withheld, not that the severe state was correctly
    forecast. ``Fully missed`` means every severe record in that day/episode
    was left ``normal``.
    """
    if action_detail.empty:
        return pd.DataFrame(), pd.DataFrame()

    d = action_detail.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d = d.sort_values("timestamp")
    sev = d[d["observed_future_severe"].astype(bool)].copy()
    if sev.empty:
        return pd.DataFrame(), pd.DataFrame()

    max_gap = pd.Timedelta(minutes=cfg.interval_min)
    new_episode = (
        sev["date"].astype(str).ne(sev["date"].astype(str).shift())
        | sev["timestamp"].diff().gt(max_gap)
    )
    sev["episode_id"] = new_episode.cumsum().astype(int)

    policies = ["forecast_only", "measured_plus_forecast", "reliability_aware"]
    models = ["GradientBoosting", "RandomForest"]
    detail_rows = []
    summary_rows = []

    for scope, group_col in [("day", "date"), ("episode", "episode_id")]:
        for model_name in models:
            for policy_name in policies:
                action_col = f"action_{model_name}_{policy_name}"
                if action_col not in sev.columns:
                    continue

                unit_rows = []
                for unit_id, g in sev.groupby(group_col, sort=True):
                    g = g.sort_values("timestamp")
                    actions = g[action_col].astype(str).str.lower()
                    first_action = actions.iloc[0]
                    initially_protected = first_action in {"escalate", "defer"}
                    fully_missed = bool((actions == "normal").all())
                    any_normal = bool((actions == "normal").any())
                    row = {
                        "scope": scope,
                        "unit_id": str(unit_id),
                        "date": str(g["date"].iloc[0]),
                        "model": model_name,
                        "policy": policy_name,
                        "n_severe_records": int(len(g)),
                        "first_severe_timestamp": g["timestamp"].iloc[0],
                        "last_severe_timestamp": g["timestamp"].iloc[-1],
                        "first_action": first_action,
                        "initially_protected": initially_protected,
                        "fully_missed": fully_missed,
                        "contains_any_normal_severe_record": any_normal,
                    }
                    detail_rows.append(row)
                    unit_rows.append(row)

                u = pd.DataFrame(unit_rows)
                n_units = len(u)
                summary_rows.append({
                    "scope": scope,
                    "model": model_name,
                    "policy": policy_name,
                    "n_units": n_units,
                    "initial_escalate_n": int((u["first_action"] == "escalate").sum()),
                    "initial_defer_n": int((u["first_action"] == "defer").sum()),
                    "initial_normal_n": int((u["first_action"] == "normal").sum()),
                    "initially_protected_n": int(u["initially_protected"].sum()),
                    "initially_protected_rate": float(u["initially_protected"].mean()),
                    "fully_missed_n": int(u["fully_missed"].sum()),
                    "units_with_any_normal_severe_record_n": int(
                        u["contains_any_normal_severe_record"].sum()
                    ),
                })

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def applicability_domain_sensitivity_analysis(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    features: Sequence[str],
    prediction_detail: pd.DataFrame,
    thresholds: Dict[str, float],
    cfg: Config = CFG,
) -> pd.DataFrame:
    """Sensitivity of OOD and supervisory conclusions to AD definitions.

    The grid is fixed in ``Config`` and varies only training-derived support
    definitions. Predictive models and the severe threshold are NOT re-tuned on
    the test set. For every AD definition, the function reports how many future
    severe records are classified OOD and whether reliability-aware supervision
    still prevents unsupported non-severe forecasts from authorizing ``normal``.
    Day-level protection is evaluated at the first observed severe record of
    each severe day to reduce dependence on overlapping 30-min windows.
    """
    target = "future_exc_2h_recalc"
    train = supervised_subset(df, features, target, splits["train"])
    test = supervised_subset(df, features, target, splits["test"])

    detail = prediction_detail.loc[test.index].copy()
    severe_thr = float(thresholds["severe"])
    observed_severe = detail[target].to_numpy(float) >= severe_thr
    measured_severe = detail["hist_exc_2h_recalc"].to_numpy(float) >= severe_thr
    severe_dates = pd.Series(detail.loc[observed_severe, "date"].astype(str)).drop_duplicates()
    n_severe_days = int(len(severe_dates))

    severe_frame = detail.loc[observed_severe, ["date", "timestamp"]].copy()
    severe_frame["timestamp"] = pd.to_datetime(severe_frame["timestamp"])
    first_severe_indices = (
        severe_frame.sort_values("timestamp").groupby("date", sort=True).head(1).index
    )

    rows = []
    for range_low, range_high in cfg.ad_range_pairs:
        for local_q in cfg.ad_local_support_qs:
            cfg_ad = replace(
                cfg,
                range_low_q=float(range_low),
                range_high_q=float(range_high),
                local_support_q=float(local_q),
            )
            ad = applicability_domain(train[list(features)], test[list(features)], cfg_ad)
            in_domain = ad["in_domain"].reindex(detail.index).to_numpy(bool)
            ood = ~in_domain

            severe_n = int(observed_severe.sum())
            nonsevere = ~observed_severe
            nonsevere_n = int(nonsevere.sum())
            severe_ood_n = int(np.sum(observed_severe & ood))
            nonsevere_ood_n = int(np.sum(nonsevere & ood))
            baseline_definition = bool(
                np.isclose(range_low, cfg.range_low_q)
                and np.isclose(range_high, cfg.range_high_q)
                and np.isclose(local_q, cfg.local_support_q)
            )

            for model_name in ["GradientBoosting", "RandomForest"]:
                pred = detail[f"pred_{model_name}"].to_numpy(float)
                pred_severe = pred >= severe_thr
                escalate = measured_severe | pred_severe
                defer = (~escalate) & ood
                normal = (~escalate) & in_domain

                severe_escalate_n = int(np.sum(observed_severe & escalate))
                severe_defer_n = int(np.sum(observed_severe & defer))
                severe_normal_n = int(np.sum(observed_severe & normal))
                nonsevere_defer_n = int(np.sum(nonsevere & defer))

                action = np.full(len(detail), "normal", dtype=object)
                action[defer] = "defer"
                action[escalate] = "escalate"
                action_s = pd.Series(action, index=detail.index)
                first_actions = action_s.loc[first_severe_indices].astype(str)
                day_protected_n = int(first_actions.isin(["escalate", "defer"]).sum())
                day_normal_n = int((first_actions == "normal").sum())

                rows.append({
                    "baseline_definition": baseline_definition,
                    "range_low_q": float(range_low),
                    "range_high_q": float(range_high),
                    "local_support_q": float(local_q),
                    "model": model_name,
                    "n_test": int(len(detail)),
                    "in_domain_n": int(in_domain.sum()),
                    "ood_n": int(ood.sum()),
                    "ood_rate": float(ood.mean()),
                    "future_severe_n": severe_n,
                    "future_severe_ood_n": severe_ood_n,
                    "future_severe_ood_rate": (
                        float(severe_ood_n / severe_n) if severe_n else np.nan
                    ),
                    "nonsevere_ood_n": nonsevere_ood_n,
                    "nonsevere_ood_rate": (
                        float(nonsevere_ood_n / nonsevere_n) if nonsevere_n else np.nan
                    ),
                    "severe_escalate_n": severe_escalate_n,
                    "severe_defer_n": severe_defer_n,
                    "severe_normal_n": severe_normal_n,
                    "severe_protected_rate": (
                        float((severe_escalate_n + severe_defer_n) / severe_n)
                        if severe_n else np.nan
                    ),
                    "nonsevere_defer_n": nonsevere_defer_n,
                    "nonsevere_defer_rate": (
                        float(nonsevere_defer_n / nonsevere_n)
                        if nonsevere_n else np.nan
                    ),
                    "severe_day_n": n_severe_days,
                    "severe_day_initially_protected_n": day_protected_n,
                    "severe_day_initially_normal_n": day_normal_n,
                    "severe_day_initially_protected_rate": (
                        float(day_protected_n / n_severe_days) if n_severe_days else np.nan
                    ),
                })

    return pd.DataFrame(rows)

def simulate_ventilation_event(
    event: pd.DataFrame,
    trigger_idx: int,
    ach: float,
    cfg: Config = CFG,
) -> np.ndarray:
    """Euler sensitivity simulation using effective source inferred under baseline ACH.

    Baseline ACH reproduces the observed trajectory interval by interval because
    the source term is defined from the observed finite difference.
    """
    dt = cfg.interval_min / 60.0
    cin = event["indoor_co2_ppm"].to_numpy(float)
    cout = event["outdoor_co2_ppm"].to_numpy(float)
    n = len(event)

    source = np.full(n - 1, np.nan)
    for i in range(n - 1):
        source[i] = (cin[i+1] - cin[i]) / dt - cfg.ach_base * (cout[i] - cin[i])

    sim = cin.copy()
    sim[0] = cin[0]
    for i in range(n - 1):
        ach_i = cfg.ach_base if i < trigger_idx else ach
        if i < trigger_idx:
            sim[i] = cin[i]
            sim[i+1] = cin[i+1]
        else:
            sim[i+1] = sim[i] + dt * (source[i] + ach_i * (cout[i] - sim[i]))
    return sim


def integrate_segment(values: np.ndarray, start: int, n_intervals: int, dt_h: float) -> float:
    end = start + n_intervals + 1
    if start < 0 or end > len(values):
        return np.nan
    return float(np.trapezoid(values[start:end], dx=dt_h))


def ventilation_sensitivity_analysis(
    df: pd.DataFrame,
    thresholds: Dict[str, float],
    cfg: Config = CFG,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    profiles = []
    dt_h = cfg.interval_min / 60.0
    h_intervals = int(round(cfg.primary_horizon_h / dt_h))

    for date, day in df.groupby("date", sort=True):
        day = day.sort_values("timestamp").copy().reset_index(drop=True)
        eligible = day["hist_exc_2h_recalc"].notna() & (day["hist_exc_2h_recalc"] >= thresholds["severe"])
        if not eligible.any():
            continue

        trigger_idx = int(np.flatnonzero(eligible.to_numpy())[0])
        trigger_time = day.loc[trigger_idx, "timestamp"]
        obs = day["indoor_co2_ppm"].to_numpy(float)
        cout = day["outdoor_co2_ppm"].to_numpy(float)
        baseline_excess = np.maximum(obs - cout, 0.0)
        base_2h = integrate_segment(baseline_excess, trigger_idx, h_intervals, dt_h)

        for ach in cfg.ach_scenarios:
            sim = simulate_ventilation_event(day, trigger_idx, ach, cfg)
            sim_excess = np.maximum(sim - cout, 0.0)
            sim_2h = integrate_segment(sim_excess, trigger_idx, h_intervals, dt_h)
            reduction_pct = 100 * (base_2h - sim_2h) / base_2h if np.isfinite(base_2h) and base_2h > 0 and np.isfinite(sim_2h) else np.nan

            rows.append({
                "date": date,
                "trigger_time": trigger_time,
                "trigger_hist_exc_2h_ppm_h": float(day.loc[trigger_idx, "hist_exc_2h_recalc"]),
                "daily_departure_passengers": float(day.loc[0, "daily_departure_passengers"]),
                "daily_service_disruption_flag": int(day.loc[0, "daily_service_disruption_flag"]),
                "ach_h_minus1": ach,
                "following_2h_excess_ppm_h": sim_2h,
                "baseline_following_2h_excess_ppm_h": base_2h,
                "following_2h_reduction_pct": reduction_pct,
            })

            for i in range(len(day)):
                profiles.append({
                    "date": date,
                    "timestamp": day.loc[i, "timestamp"],
                    "ach_h_minus1": ach,
                    "simulated_indoor_co2_ppm": sim[i],
                    "observed_indoor_co2_ppm": obs[i],
                    "outdoor_co2_ppm": cout[i],
                    "trigger_time": trigger_time,
                })

    return pd.DataFrame(rows), pd.DataFrame(profiles)

def build_manuscript_table_1(
    horizon_perf: pd.DataFrame,
    sev_perf: pd.DataFrame,
    domain_perf: pd.DataFrame,
    holdout: pd.DataFrame,
) -> pd.DataFrame:
    """Compact evidence table for prediction skill and reliability degradation.

    This table intentionally focuses on the primary 2-h endpoint. The complete
    1/2/3-h, feature-set, absolute-endpoint, and diagnostic outputs remain in
    raw_outputs/ for reproducibility and supplementary reporting.
    """
    rows = []

    overall = horizon_perf[
        (horizon_perf["horizon_h"] == 2)
        & (horizon_perf["split"] == "test")
        & (horizon_perf["model"].isin(["GradientBoosting", "RandomForest"]))
    ]
    for _, r in overall.iterrows():
        rows.append({
            "analysis_block": "chronological_test",
            "evaluation_state": "overall",
            "model": r["model"],
            "n": int(r["n"]),
            "r2": r["r2"],
            "rmse_ppm_h": r["rmse"],
            "mae_ppm_h": r["mae"],
            "bias_ppm_h": r["bias"],
            "edr": np.nan,
            "note": "Primary future 2-h cumulative excess CO2 endpoint",
        })

    sev_keep = sev_perf[
        sev_perf["subset"].isin(["warning_or_higher", "severe_or_higher"])
    ]
    labels = {
        "warning_or_higher": "warning_or_higher",
        "severe_or_higher": "severe_or_higher",
    }
    for _, r in sev_keep.iterrows():
        rows.append({
            "analysis_block": "severity",
            "evaluation_state": labels[r["subset"]],
            "model": r["model"],
            "n": int(r["n"]),
            "r2": r["r2"],
            "rmse_ppm_h": r["rmse"],
            "mae_ppm_h": r["mae"],
            "bias_ppm_h": r["bias"],
            "edr": np.nan,
            "note": "Severity threshold estimated from training data only",
        })

    for _, r in domain_perf.iterrows():
        rows.append({
            "analysis_block": "applicability_domain",
            "evaluation_state": r["domain"],
            "model": r["model"],
            "n": int(r["n"]),
            "r2": r["r2"],
            "rmse_ppm_h": r["rmse"],
            "mae_ppm_h": r["mae"],
            "bias_ppm_h": r["bias"],
            "edr": np.nan,
            "note": "Empirical training-support classification",
        })

    ext = holdout[holdout["holdout_variable"] == "hist_exc_2h_recalc"]
    for _, r in ext.iterrows():
        rows.append({
            "analysis_block": "routine_to_severe_holdout",
            "evaluation_state": "extrapolation_subset",
            "model": r["model"],
            "n": int(r["n_test_extrapolation"]),
            "r2": np.nan,
            "rmse_ppm_h": r["rmse_extrapolation"],
            "mae_ppm_h": r["mae_extrapolation"],
            "bias_ppm_h": r["bias_extrapolation"],
            "edr": r["edr"],
            "rmse_in_range_ppm_h": r["rmse_in_range"],
            "nrmse_in_range": r["nrmse_in_range"],
            "nrmse_extrapolation": r["nrmse_extrapolation"],
            "mae_skill_in_range": r["mae_skill_in_range"],
            "mae_skill_extrapolation": r["mae_skill_extrapolation"],
            "note": f"Training restricted to <=75th percentile; cutoff={r['cutoff']:.1f}",
        })

    return pd.DataFrame(rows)


def build_manuscript_table_2(
    policy: pd.DataFrame,
    day_event_robustness: pd.DataFrame,
    ad_sensitivity: pd.DataFrame,
) -> pd.DataFrame:
    """Compact supervisory table with record-, day-, and AD-robustness evidence."""
    if policy.empty:
        return pd.DataFrame()
    keep = policy.copy()
    keep["future_severe_escalate_pct"] = 100.0 * keep["future_severe_escalate_rate"]
    keep["future_severe_defer_pct"] = 100.0 * keep["future_severe_defer_rate"]
    keep["future_severe_normal_pct"] = 100.0 * keep["future_severe_normal_rate"]
    keep["nonsevere_defer_pct"] = 100.0 * keep["nonsevere_defer_rate"]
    keep["overall_defer_pct"] = 100.0 * keep["defer_rate"]

    if not day_event_robustness.empty:
        for scope in ["day", "episode"]:
            sub = day_event_robustness[day_event_robustness["scope"] == scope][[
                "model", "policy", "n_units", "initially_protected_n",
                "initially_protected_rate", "fully_missed_n",
            ]].copy()
            sub = sub.rename(columns={
                "n_units": f"severe_{scope}_n",
                "initially_protected_n": f"severe_{scope}_initially_protected_n",
                "initially_protected_rate": f"severe_{scope}_initially_protected_rate",
                "fully_missed_n": f"severe_{scope}_fully_missed_n",
            })
            keep = keep.merge(sub, on=["model", "policy"], how="left")

    keep["ad_sensitivity_min_severe_protected_pct"] = np.nan
    keep["ad_sensitivity_min_day_protected_pct"] = np.nan
    keep["ad_sensitivity_max_nonsevere_defer_pct"] = np.nan
    if not ad_sensitivity.empty:
        for model_name in ["GradientBoosting", "RandomForest"]:
            z = ad_sensitivity[ad_sensitivity["model"] == model_name]
            mask = (keep["model"] == model_name) & (keep["policy"] == "reliability_aware")
            if len(z):
                keep.loc[mask, "ad_sensitivity_min_severe_protected_pct"] = (
                    100.0 * float(z["severe_protected_rate"].min())
                )
                keep.loc[mask, "ad_sensitivity_min_day_protected_pct"] = (
                    100.0 * float(z["severe_day_initially_protected_rate"].min())
                )
                keep.loc[mask, "ad_sensitivity_max_nonsevere_defer_pct"] = (
                    100.0 * float(z["nonsevere_defer_rate"].max())
                )

    for scope in ["day", "episode"]:
        col = f"severe_{scope}_initially_protected_rate"
        if col in keep.columns:
            keep[f"severe_{scope}_initially_protected_pct"] = 100.0 * keep[col]

    cols = [
        "model", "policy", "n", "future_severe_n",
        "future_severe_escalate_pct", "future_severe_defer_pct",
        "future_severe_normal_pct", "nonsevere_defer_pct", "overall_defer_pct",
        "severe_day_n", "severe_day_initially_protected_n",
        "severe_day_initially_protected_pct", "severe_day_fully_missed_n",
        "severe_episode_n", "severe_episode_initially_protected_n",
        "severe_episode_initially_protected_pct", "severe_episode_fully_missed_n",
        "ad_sensitivity_min_severe_protected_pct",
        "ad_sensitivity_min_day_protected_pct",
        "ad_sensitivity_max_nonsevere_defer_pct",
    ]
    cols = [c for c in cols if c in keep.columns]
    return keep[cols]


def build_manuscript_table_3(vent: pd.DataFrame) -> pd.DataFrame:
    """Ventilation sensitivity for the full-suspension severe events only."""
    if vent.empty:
        return vent.copy()
    z = vent[vent["daily_departure_passengers"] == 0].copy()
    cols = [
        "date", "trigger_time", "trigger_hist_exc_2h_ppm_h",
        "ach_h_minus1", "baseline_following_2h_excess_ppm_h",
        "following_2h_excess_ppm_h", "following_2h_reduction_pct",
    ]
    z = z[cols].sort_values(["date", "ach_h_minus1"]).reset_index(drop=True)
    return z

_MODEL_ORDER = ['GradientBoosting', 'RandomForest']
_MODEL_LABEL = {'GradientBoosting': 'GB', 'RandomForest': 'RF',
                'RidgeRegression': 'Ridge', 'StationaryExcess': 'Persistence'}
_MODEL_COLOR = {'GradientBoosting': '#0072B2', 'RandomForest': '#D55E00',
                'RidgeRegression': '#009E73', 'StationaryExcess': '#777777'}
_FIG_STYLE = {'font.family': 'DejaVu Sans', 'font.size': 10,
              'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
              'legend.fontsize': 8.5, 'axes.spines.top': False,
              'axes.spines.right': False, 'axes.axisbelow': True,
              'figure.facecolor': 'white', 'savefig.facecolor': 'white'}


def _panel(ax, letter):
    ax.text(-0.11, 1.035, f'({letter})', transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='bottom', ha='left')
    ax.grid(axis='y', alpha=.20, linewidth=.6)


def _save_figure(fig, outdir, name):
    fig.savefig(outdir / name, dpi=600, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def plot_manuscript_workflow(outdir: Path) -> None:
    """Figure 2: research workflow. Weather is explicitly retrospective."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    with plt.rc_context(_FIG_STYLE):
        fig, ax = plt.subplots(figsize=(11.7, 8.1))
        ax.set(xlim=(0, 12), ylim=(0, 8.5))
        ax.axis('off')
        def box(x, y, w, h, text, fc='#F5F7FA', ec='#49647A', fs=10):
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.09',
                         facecolor='white', edgecolor='black', linewidth=1.15))
            ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,linespacing=1.35)
        def arrow(x1,y1,x2,y2, dashed=False, color='#526371'):
            ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,
                          linewidth=1.15,linestyle='--' if dashed else '-',color=color,
                          shrinkA=2,shrinkB=2))
        box(.25,7.35,3.25,.80,'Indoor and outdoor CO$_2$\n30-min records; one year', '#EAF3F9')
        box(3.85,7.35,3.40,.80,'Airport flight timetable\nScheduled operation features', '#EAF3F9')
        box(8.0,7.35,3.65,.80,'Daily passenger / cancellation records\nDaily station weather (365 days)', '#F5F1E7', fs=9.5)
        box(.65,5.95,6.2,.85,'Data preparation and cumulative excess CO$_2$\nHistorical / future 2-h windows; chronological split\nTraining-only exposure thresholds', '#EAF3F9')
        arrow(1.88,7.35,2.15,6.80); arrow(5.55,7.35,5.35,6.80)
        box(8.0,5.95,3.65,.85,'Retrospective context only\nDisruption and weather stratification', '#F5F1E7', fs=9.5)
        arrow(9.825,7.35,9.825,6.80,True)
        box(.25,4.55,3.25,.90,'Forecasting\nGB / RF; persistence baseline', '#EAF3F9')
        box(3.85,4.55,3.40,.90,'Training-defined support\nFeature ranges and\nk-nearest neighbors', '#E8F3EF', fs=9.5)
        arrow(2.15,5.95,1.88,5.45); arrow(5.35,5.95,5.55,5.45)
        box(8.0,4.55,3.65,.90,'Evaluation\nConditional skill; range-holdout\nGB / RF / Ridge', '#F5F1E7', fs=9.5)
        arrow(9.825,5.95,9.825,5.45,True)
        ax.plot([1.88,1.88,7.55,7.55],[4.55,4.30,4.30,5.00],color='#526371',lw=1.05,ls='--')
        arrow(7.55,5.00,8.0,5.00,True)
        box(.55,2.95,6.35,.88,'Decision rule: measured or predicted high exposure?\nOtherwise, check applicability-domain status', '#E8F3EF')
        arrow(1.88,4.30,2.15,3.83); arrow(5.55,4.55,5.55,3.83)
        box(8.0,2.95,3.65,.88,'Retrospective policy assessment\nRisk–coverage, matched deferral, costs', '#F5F1E7', fs=9.5)
        arrow(9.825,4.55,9.825,3.83,True)
        arrow(6.90,3.39,8.0,3.39,True)
        box(.15,1.20,2.30,.95,'Escalate\nMeasured or forecast high', '#FCEEE7', '#B85D36',9.5)
        box(2.65,1.20,2.30,.95,'Defer to operator\nNon-high and OOD', '#FFF4D9', '#A87823',9.5)
        box(5.15,1.20,2.30,.95,'Normal authorization\nNon-high and in-domain', '#E8F3EF', '#40816A',9.5)
        for x in [1.30,3.80,6.30]: arrow(3.725,2.95,x,2.15)
        box(8.0,1.20,3.65,.95,'Ventilation sensitivity (observed CO$_2$)\nIllustrative mass-balance scenarios\nNot measured intervention effects', '#F5F1E7',fs=9.5)
        ax.text(.25,.40,'Solid arrows: forecasting and supervisory logic',fontsize=9,color='#526371')
        ax.text(6.0,.40,'Dashed arrows: retrospective evaluation / context',fontsize=9,color='#526371')
        _save_figure(fig,outdir,'manuscript_fig_0_research_workflow.png')


def plot_manuscript_reliability_degradation(horizon_perf, detail, holdout, thresholds, outdir, cfg=CFG):
    """Figure 3: full-training performance and restricted-training extrapolation."""
    with plt.rc_context(_FIG_STYLE):
        fig, axes = plt.subplots(2,2,figsize=(10.5,7.5),layout='constrained')
        a,b,c,d=axes.flat
        overall=horizon_perf.query('horizon_h == 2 and split == "test"').set_index('model')
        names=['StationaryExcess']+_MODEL_ORDER
        bars=a.bar(range(3),overall.loc[names,'rmse'],color=[_MODEL_COLOR[m] for m in names],width=.60)
        a.set_xticks(range(3),[_MODEL_LABEL[m] for m in names]); a.set_ylabel('Test RMSE (ppm h)'); a.set_ylim(0,max(overall.rmse)*1.22)
        a.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        y=detail['future_exc_2h_recalc'].to_numpy(float)
        base=cfg.primary_horizon_h*detail['excess_co2_ppm_recalc'].to_numpy(float)
        high=y>=thresholds['severe']; masks=[np.ones(len(y),bool),~high,high]
        for j,m in enumerate(_MODEL_ORDER):
            p=detail['pred_'+m].to_numpy(float)
            vals=[100*(1-np.mean(np.abs(p[k]-y[k]))/np.mean(np.abs(base[k]-y[k]))) if k.any() and np.mean(np.abs(base[k]-y[k]))>0 else np.nan for k in masks]
            bars=b.bar(np.arange(3)+(j-.5)*.34,vals,.34,color=_MODEL_COLOR[m],label=_MODEL_LABEL[m]); b.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
        b.set_xticks(range(3),[f'All\n(n={len(y)})',f'Non-high\n(n={(~high).sum()})',f'High\n(n={high.sum()})']); b.set_ylabel('MAE skill vs persistence (%)'); b.axhline(0,color='#444444',lw=.8); b.set_ylim(min(0,b.get_ylim()[0]),max(75,b.get_ylim()[1])); b.legend(loc='upper right')
        for ax,var in [(c,'hist_exc_2h_recalc'),(d,'indoor_co2_ppm')]:
            sub=holdout[holdout.holdout_variable.eq(var)].set_index('model').reindex(_MODEL_ORDER+['RidgeRegression'])
            xx=np.arange(3)
            for j,(col,lab,clr) in enumerate([('mae_skill_in_range','Within retained range','#0072B2'),('mae_skill_extrapolation','Above retained range','#D55E00')]):
                bars=ax.bar(xx+(j-.5)*.34,100*sub[col],.34,color=clr,label=lab)
                ax.bar_label(bars,fmt='%.0f',padding=2,fontsize=8)
            ax.axhline(0,color='#444444',lw=.8); ax.set_xticks(xx,['GB','RF','Ridge']); ax.set_ylabel('MAE skill vs persistence (%)'); ax.set_ylim(-135,130)
            varlabel='Historical 2-h excess CO$_2$' if var.startswith('hist') else 'Current indoor CO$_2$'
            unit='ppm h' if var.startswith('hist') else 'ppm'
            ax.set_xlabel(f'{varlabel} restriction ({sub.cutoff.iloc[0]:g} {unit})\nTest: {sub.n_test_in_range.iloc[0]:.0f} within / {sub.n_test_extrapolation.iloc[0]:.0f} above')
            ax.legend(loc='upper right')
        for ax,letter in zip(axes.flat,'abcd'): _panel(ax,letter)
        _save_figure(fig,outdir,'manuscript_fig_1_reliability_degradation.png')


def plot_manuscript_risk_coverage(selective, ood, detail, thresholds, outdir):
    """Figure 4: support diagnostics and retention trade-off, without outcome-based selection."""
    with plt.rc_context(_FIG_STYLE):
        fig,axes=plt.subplots(2,2,figsize=(10.5,7.3),layout='constrained')
        a,b,c,d=axes.flat
        splits=['train','validation','test']; xx=np.arange(3)
        for j,(subset,label,color) in enumerate([('all','All','#7A8792'),('non_high_exposure','Non-high','#0072B2'),('high_exposure','High','#D55E00')]):
            q=ood[ood.subset.eq(subset)].set_index('split').reindex(splits)
            bars=a.bar(xx+(j-1)*.24,100*q.ood_rate,.24,label=label,color=color)
            if subset=='high_exposure': a.bar_label(bars,labels=[f'{int(x)}/{int(n)}' for x,n in zip(q.ood_n,q.n)],fontsize=8,padding=2)
        a.set_xticks(xx,['Training\n(LOO)','Validation','Test']); a.set_ylabel('Outside AD (%)'); a.set_ylim(0,117); a.legend(loc='upper left',ncol=3,fontsize=8)
        y=detail['future_exc_2h_recalc']; hi=y>=thresholds['severe']; score=detail.support_score
        for mask,label,color in [(~hi,'Non-high','#0072B2'),(hi,'High','#D55E00')]:
            z=np.sort(score[mask].to_numpy(float)); b.step(z,np.arange(1,len(z)+1)/len(z)*100,where='post',color=color,label=f'{label} (n={len(z)})',lw=1.7)
        b.axvline(1,color='#444444',ls='--',lw=1,label='AD boundary'); b.set(xlabel='Support score (larger = weaker support)',ylabel='Cumulative test records (%)',ylim=(0,105)); b.legend(loc='lower right')
        rank=selective[selective.gate.str.startswith('support_rank_')]; fixed=selective[~selective.gate.str.startswith('support_rank_')]
        for m in _MODEL_ORDER:
            q=rank[rank.model.eq(m)].sort_values('actual_coverage'); f=fixed[fixed.model.eq(m)]
            c.plot(100*q.actual_coverage,q.rmse,'o-',color=_MODEL_COLOR[m],label=_MODEL_LABEL[m],lw=1.6,ms=4)
            c.scatter(100*f.actual_coverage,f.rmse,marker='D',facecolors='none',edgecolors=_MODEL_COLOR[m],s=55,zorder=5)
        c.set(xlabel='Retained prediction coverage (%)',ylabel='Retained-record RMSE (ppm h)',ylim=(0,None)); c.legend(loc='upper left'); c.text(.03,.06,'Open diamonds: fixed AD gate',transform=c.transAxes,fontsize=8)
        q=rank[rank.model.eq(_MODEL_ORDER[0])].sort_values('actual_coverage'); f=fixed[fixed.model.eq(_MODEL_ORDER[0])]
        d.plot(100*q.actual_coverage,100*q.future_severe_retained_fraction,'o-',color='#D55E00',lw=1.8,ms=4,label='Observed high-exposure records')
        d.scatter(100*f.actual_coverage,100*f.future_severe_retained_fraction,marker='D',facecolors='none',edgecolors='#D55E00',s=55,zorder=5)
        d.set(xlabel='Retained prediction coverage (%)',ylabel='High-exposure records retained (%)',ylim=(0,108)); d.legend(loc='upper left')
        for ax in (c,d): ax.set_xlim(48,102); ax.set_xticks([50,60,70,80,90,100])
        for ax,letter in zip(axes.flat,'abcd'): _panel(ax,letter)
        _save_figure(fig,outdir,'manuscript_fig_2_risk_coverage.png')


def plot_manuscript_supervisory_policy(policy, matched, cost, outdir):
    """Figure 5: high-exposure dispositions, workload, and hypothetical relative loss."""
    with plt.rc_context(_FIG_STYLE):
        fig,axes=plt.subplots(2,2,figsize=(11.0,8.3),layout='constrained')
        a,b,c,d=axes.flat
        order=['forecast_only','measured_plus_forecast','reliability_aware']; short=['Forecast\nonly','Measured\n+ forecast','AD']
        q=policy.set_index(['model','policy']).loc[[(m,p) for m in _MODEL_ORDER for p in order]].reset_index()
        xx=np.arange(6)+np.repeat([0,.45],3); labels=short*2
        bottom=np.zeros(len(q))
        for col,lab,color in [('future_severe_escalate_n','Escalate','#0072B2'),('future_severe_defer_n','Defer','#E69F00'),('future_severe_normal_n','Normal','#CC6677')]:
            val=q[col].to_numpy(float); bars=a.bar(xx,val,.70,bottom=bottom,color=color,label=lab)
            a.bar_label(bars,labels=[f'{int(v)}' if v else '' for v in val],label_type='center',fontsize=8,color='white' if lab=='Escalate' else '#222222'); bottom+=val
        a.set_xticks(xx,labels,rotation=0); a.set_ylabel('High-exposure records (count)'); a.set_ylim(0,max(bottom)*1.21); a.legend(ncol=3,loc='upper center');
        for ax in (a,b):
            ax.axvline(2.72,color='#999999',lw=.6,ls=':'); ax.text(.25,-.19,'GB',transform=ax.transAxes,ha='center',fontweight='bold'); ax.text(.77,-.19,'RF',transform=ax.transAxes,ha='center',fontweight='bold')
        for j,(col,lab,color) in enumerate([('nonsevere_escalate_n','Escalate','#0072B2'),('nonsevere_defer_n','Defer','#E69F00')]):
            bars=b.bar(xx+(j-.5)*.32,q[col],.32,color=color,label=lab); b.bar_label(bars,fmt='%.0f',padding=2,fontsize=8)
        b.set_xticks(xx,labels); b.set_ylabel('Non-high records (count)'); b.set_ylim(0,max(q.nonsevere_defer_n)*1.23); b.legend(loc='upper center',ncol=2)
        mp=['reliability_aware','historical_2h_highest','forecast_highest','current_excess_highest','current_indoor_highest','random_matched']
        ml=['AD','Historical 2-h excess','Forecast cumulative','Current excess','Current indoor','Random (mean)']; yy=np.arange(len(mp))
        for j,m in enumerate(_MODEL_ORDER):
            z=matched[matched.model.eq(m)].set_index('policy').reindex(mp); bars=c.barh(yy+(j-.5)*.32,z.defer_runs,.32,color=_MODEL_COLOR[m],label=_MODEL_LABEL[m]); c.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
        c.set_yticks(yy,ml); c.invert_yaxis(); c.set_xlabel('Contiguous deferral runs (count)'); c.set_xlim(0,max(matched.defer_runs)*1.22); c.legend(loc='upper right'); c.grid(axis='x',alpha=.20); c.grid(axis='y',visible=False)
        z=cost[(cost.deferral_basis=='per_record') & (cost.cost_nonhigh_escalate==5) & (cost.cost_defer==1)]
        for m in _MODEL_ORDER:
            for p,lab,ls in [('measured_plus_forecast','Measured + forecast','--'),('reliability_aware','AD','-')]:
                t=z[z.model.eq(m)&z.policy.eq(p)].sort_values('cost_high_normal'); d.plot(t.cost_high_normal,t.total_relative_loss,marker='o',ms=3.5,ls=ls,lw=1.5,color=_MODEL_COLOR[m],label=f'{_MODEL_LABEL[m]}: {lab}')
        d.set(xlabel='Relative cost of high-exposure normal authorization',ylabel='Total hypothetical relative loss',ylim=(0,None)); d.legend(loc='upper left',fontsize=8); d.text(.98,.04,'Per record: defer = 1; non-high escalation = 5',ha='right',transform=d.transAxes,fontsize=8)
        for ax,letter in zip(axes.flat,'abcd'): _panel(ax,letter)
        _save_figure(fig,outdir,'manuscript_fig_3_supervisory_policy.png')

WEATHER_FIELDS = {
    "StnPres": "weather_station_pressure_hpa",
    "Temperature": "weather_mean_temperature_c",
    "T Max": "weather_max_temperature_c",
    "T Min": "weather_min_temperature_c",
    "RH": "weather_mean_rh_pct",
    "WS": "weather_mean_wind_m_s",
    "WSGust": "weather_max_gust_m_s",
    "PrecpHour": "weather_rain_hours",
    "Sunshine": "weather_sunshine_hours",
    "Cloud Amount Sat": "weather_cloud_amount",
    "VisbMean Auto": "weather_mean_visibility_km",
}


def load_daily_weather(path: Path) -> pd.DataFrame:
    """Read CODiS monthly CSVs with Chinese and English header rows.

    Precipitation code T is retained and treated as trace rain, with a numeric
    zero solely for amount summaries. Missing visibility is never imputed.
    """
    parts = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            m = re.fullmatch(r"467110-(\d{4})-(\d{2})\.csv", Path(name).name)
            if not m:
                continue
            with z.open(name) as f:
                v = pd.read_csv(f, header=1, dtype=str, encoding="utf-8-sig")
            v.columns = v.columns.str.strip()
            day = pd.to_numeric(v["ObsTime"], errors="coerce")
            v = v.loc[day.notna()].copy()
            day = day.loc[v.index].astype(int)
            out = pd.DataFrame(index=v.index)
            out["date"] = pd.to_datetime(dict(year=int(m[1]), month=int(m[2]), day=day))
            out["weather_station"] = "467110"
            for source, dest in WEATHER_FIELDS.items():
                out[dest] = pd.to_numeric(v[source], errors="coerce") if source in v else np.nan
            out["weather_gust_time_lst"] = v.get("WGustTime", pd.Series(index=v.index, dtype=object))
            rain = v["Precp"].str.strip().str.upper()
            out["weather_rain_original"] = rain
            amount = pd.to_numeric(rain, errors="coerce")
            amount = amount.where(amount >= 0)
            trace = rain.eq("T").fillna(False)
            out["weather_trace_rain"] = trace
            out["weather_rainfall_mm"] = amount.mask(trace, 0.0)
            out["weather_rain_flag"] = (amount.gt(0) | trace).astype(float).where(amount.notna() | trace)
            parts.append(out)
    if not parts:
        raise ValueError(f"No station 467110 monthly CSVs found: {path}")
    weather = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    if weather["date"].duplicated().any():
        raise ValueError("Duplicate daily weather dates")
    return weather


def r1_weather_analysis(df, daily, weather, splits, detail, thresholds, outdir, cfg=CFG):
    """Export tables only. No full-day weather summary enters a forecast."""
    save_csv(weather, outdir / "r1_weather_daily.csv")
    qc = pd.DataFrame({"field": weather.columns, "valid_days": weather.notna().sum().values,
                       "missing_days": weather.isna().sum().values})
    save_csv(qc, outdir / "r1_weather_qc.csv")
    d = daily.merge(weather, on="date", validate="one_to_one")
    d["high_exposure_day"] = d["max_hist_exc_2h_ppm_h"] >= thresholds["severe"]
    d["month"] = d["date"].dt.strftime("%Y-%m")
    for name, days in splits.items():
        d.loc[d["date"].isin(days), "split"] = name
    save_csv(d, outdir / "r1_daily_co2_weather.csv")
    save_csv(d.loc[d["zero_departure_day"].eq(1)], outdir / "r1_zero_departure_weather.csv")
    save_csv(d.loc[d["daily_service_disruption_flag"].eq(1)], outdir / "r1_disruption_weather.csv")
    save_csv(d.loc[d["high_exposure_day"]], outdir / "r1_high_exposure_weather.csv")
    cols = list(WEATHER_FIELDS.values()) + ["weather_rainfall_mm", "weather_rain_flag"]
    rows = []
    for flag, g in d.groupby("high_exposure_day"):
        for c in cols:
            x = g[c].dropna()
            rows.append(dict(high_exposure_day=flag, variable=c, n_days=len(g), n_valid=len(x),
                             mean=x.mean(), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75)))
    save_csv(pd.DataFrame(rows), outdir / "r1_weather_high_vs_other.csv")
    corr = d[cols+["max_hist_exc_2h_ppm_h"]].corr(method="spearman")["max_hist_exc_2h_ppm_h"]
    save_csv(corr.rename_axis("variable").reset_index(name="spearman_rho"), outdir / "r1_weather_correlations.csv")
    rain_rows = []
    for rain, g in d.groupby("weather_rain_flag"):
        rain_rows.append(dict(rain_flag=rain, n_days=len(g), high_days=int(g.high_exposure_day.sum()),
                              high_day_fraction=g.high_exposure_day.mean()))
    save_csv(pd.DataFrame(rain_rows), outdir / "r1_rain_high_day_frequency.csv")
    a = detail.merge(weather, on="date", validate="many_to_one")
    a["month"] = a["date"].dt.strftime("%Y-%m")
    a["high_exposure"] = a["future_exc_2h_recalc"] >= thresholds["severe"]
    a["persistence"] = cfg.primary_horizon_h*a["excess_co2_ppm_recalc"]
    a["weather_high_rh"] = (a["weather_mean_rh_pct"] >= 90).astype(float).where(a["weather_mean_rh_pct"].notna())
    save_csv(a, outdir / "r1_test_weather_detail.csv")
    rows = []
    groups = [("all", "all", a)]
    for c in ["month", "weather_rain_flag", "weather_high_rh", "high_exposure", "in_domain"]:
        groups.extend((c, str(k), g) for k, g in a.groupby(c))

    groups.extend(("month_x_AD", str(k), g) for k,g in a.groupby(["month", "in_domain"]))
    for typ, label, g in groups:
        y = g["future_exc_2h_recalc"]
        base = metrics(y, g["persistence"])
        for model in ["GradientBoosting", "RandomForest"]:
            m = metrics(y, g[f"pred_{model}"])
            rows.append(dict(group_type=typ, group=label, model=model, n_days=g.date.nunique(),
                             n_high=int(g.high_exposure.sum()), ood_rate=1-g.in_domain.mean(),
                             mean_target=y.mean(), nrmse=m["rmse"]/y.mean() if y.mean()>0 else np.nan,
                             persistence_mae=base["mae"], mae_skill=1-m["mae"]/base["mae"] if base["mae"]>0 else np.nan, **m))
    save_csv(pd.DataFrame(rows), outdir / "r1_weather_stratified_skill.csv")

    merged = df.merge(weather, on="date", validate="many_to_one")
    save_csv(merged, outdir / "r1_co2_weather_retrospective.csv")
    return manuscript_weather_statistics(d, a, outdir)


def manuscript_weather_statistics(d, test_weather, outdir):
    """One observation per day; weather is retrospective only.

    Trace rain counts as rain, zero only for amount summaries. High-day labels
    use maximum historical 2-h exposure; test high records use observed future
    exposure at eligible prediction times. Missing visibility is not imputed.
    """
    fields = list(WEATHER_FIELDS.values()) + ["weather_rainfall_mm"]
    groups = [("overall", "all", d)]
    for c in ["split", "month", "high_exposure_day"]:
        groups.extend((c, str(k), g) for k, g in d.groupby(c, sort=True))
    rows, counts = [], []
    for kind, label, g in groups:
        for c in fields:
            x = g[c].dropna()
            rows.append(dict(group_type=kind, group=label, variable=c,
                             n_days=len(g), n_valid=len(x), n_missing=len(g)-len(x),
                             mean=x.mean(), sd=x.std(ddof=1), minimum=x.min(),
                             q25=x.quantile(.25), median=x.median(), q75=x.quantile(.75), maximum=x.max()))
        rain = g["weather_rain_flag"].dropna()
        counts.append(dict(group_type=kind, group=label, start_date=g.date.min(), end_date=g.date.max(),
                           n_days=len(g), rain_valid_days=len(rain), rain_days=int(rain.sum()),
                           rain_day_fraction=rain.mean(), trace_rain_days=int(g.weather_trace_rain.sum()),
                           rainfall_total_mm=g.weather_rainfall_mm.sum(min_count=1),
                           high_exposure_days=int(g.high_exposure_day.sum()),
                           high_day_fraction=g.high_exposure_day.mean(),
                           visibility_valid_days=int(g.weather_mean_visibility_km.notna().sum())))
    save_csv(pd.DataFrame(rows), outdir / "r1_weather_descriptive_statistics.csv")
    save_csv(pd.DataFrame(counts), outdir / "r1_weather_group_counts.csv")
    suspension = d.daily_arrival_passengers.eq(0) & d.daily_departure_passengers.eq(0)
    high_test = test_weather.loc[test_weather.high_exposure].groupby("date").agg(
        n_high_future_records=("high_exposure", "size"),
        max_eligible_future_2h_ppm_h=("future_exc_2h_recalc", "max"))
    events = d.loc[suspension | d.date.isin(high_test.index)].copy()
    events["full_suspension"] = suspension.loc[events.index]
    events = events.merge(high_test, left_on="date", right_index=True, how="left", validate="one_to_one")
    events["n_high_future_records"] = events.n_high_future_records.fillna(0).astype(int)
    event_cols = ["date", "split", "full_suspension", "daily_arrival_passengers",
                  "daily_departure_passengers", "daily_service_disruption_flag",
                  "max_hist_exc_2h_ppm_h", "max_future_exc_2h_ppm_h",
                  "n_high_future_records", "max_eligible_future_2h_ppm_h",
                  "weather_rain_original", "weather_trace_rain", "weather_gust_time_lst"] + fields
    save_csv(events[event_cols], outdir / "r1_weather_key_events.csv")
    return pd.DataFrame(rows), pd.DataFrame(counts), events[event_cols]

def reviewer_ood_and_importance(df, splits, features, thresholds, outdir, cfg=CFG):
    target = "future_exc_2h_recalc"
    sets = {k: supervised_subset(df, features, target, days) for k, days in splits.items()}
    train = sets["train"]
    X = train[list(features)]
    rows, details, imp = [], [], []
    for split, data in sets.items():
        ad = applicability_domain(X, data[list(features)], cfg, training_loo=(split == "train"))
        d = data[["timestamp", "date", target]].join(ad)
        d["split"] = split
        details.append(d)
        high = d[target] >= thresholds["severe"]
        for name, mask in [("all", np.ones(len(d), bool)), ("high_exposure", high), ("non_high_exposure", ~high)]:
            q = d.loc[mask]
            r, l = q.range_score > 1e-12, q.local_score > 1.0
            rows.append(dict(split=split, subset=name, n=len(q), n_days=q.date.nunique(),
                range_ood_n=int(r.sum()), local_ood_n=int(l.sum()), both_ood_n=int((r & l).sum()),
                ood_n=int((~q.in_domain).sum()), ood_rate=float((~q.in_domain).mean()),
                reference="training_leave_one_out" if split == "train" else "training_reference"))
    for name, model in make_models(cfg).items():
        fitted = clone(model).fit(X, train[target])
        for f, value in zip(features, fitted.feature_importances_):
            imp.append(dict(model=name, feature=f, importance=float(value), method="training_impurity_decrease", n_train=len(train)))
    importance = pd.DataFrame(imp).sort_values(["model", "importance"], ascending=[True, False])
    importance["rank"] = importance.groupby("model").cumcount() + 1
    ood = pd.DataFrame(rows)
    save_csv(ood, outdir / "r1_ood_by_split.csv")
    save_csv(pd.concat(details, ignore_index=True), outdir / "r1_ood_split_detail.csv")
    save_csv(importance, outdir / "r1_feature_importance.csv")
    return ood, importance


def reviewer_policy_comparison(detail, policy_detail, thresholds, outdir, cfg=CFG):
    """Retrospective matched workload, not a deployed threshold. No observed outcomes used in ranking.
    Random comparator uses 200 fixed-seed replicates. Costs are hypothetical units."""
    high = detail["future_exc_2h_recalc"].to_numpy(float) >= thresholds["severe"]
    n = len(detail)
    days = detail.date.to_numpy()
    times = pd.to_datetime(detail.timestamp).to_numpy()
    ix = np.argsort(times, kind="stable")
    adjacent = (days[ix][1:] == days[ix][:-1]) & ((times[ix][1:] - times[ix][:-1]) == np.timedelta64(cfg.interval_min, "m"))
    rng = np.random.default_rng(cfg.random_state)
    rows = []
    for name in make_models(cfg):
        prefix = f"action_{name}_"
        base = policy_detail[prefix + "measured_plus_forecast"].to_numpy()
        ad = policy_detail[prefix + "reliability_aware"].to_numpy()
        eligible = np.flatnonzero(base == "normal")
        budget = int((ad == "defer").sum())
        scores = {"historical_2h_highest": detail.hist_exc_2h_recalc.to_numpy(float),
            "forecast_highest": detail[f"pred_{name}"].to_numpy(float),
            "current_excess_highest": detail.excess_co2_ppm_recalc.to_numpy(float),
            "current_indoor_highest": detail.indoor_co2_ppm.to_numpy(float)}
        def record(label, action, rep=-1):
            e, d, normal = action == "escalate", action == "defer", action == "normal"
            a = d[ix]
            starts = int(a[0]) + int(np.sum(a[1:] & ~(a[:-1] & adjacent))) if n else 0
            rows.append(dict(model=name, policy=label, replicate=rep, n=n, high_n=int(high.sum()),
                nonhigh_n=int((~high).sum()), escalate_n=int(e.sum()), defer_n=int(d.sum()), normal_n=int(normal.sum()),
                normal_rate=float(normal.mean()), nondeferred_coverage=float((~d).mean()),
                high_escalate_n=int((high & e).sum()), high_defer_n=int((high & d).sum()), high_normal_n=int((high & normal).sum()),
                nonhigh_escalate_n=int((~high & e).sum()), nonhigh_defer_n=int((~high & d).sum()), nonhigh_normal_n=int((~high & normal).sum()),
                defer_days=int(pd.Series(days[d]).nunique()), defer_runs=starts))
        for label in ("forecast_only", "measured_plus_forecast", "reliability_aware"):
            record(label, policy_detail[prefix+label].to_numpy())
        for label, score in scores.items():
            ranked = eligible[np.lexsort((times[eligible], -score[eligible]))]
            action = base.copy(); action[ranked[:budget]] = "defer"
            record(label, action)
        for rep in range(200):
            action = base.copy(); action[rng.choice(eligible, size=budget, replace=False)] = "defer"
            record("random_matched", action, rep)
    detail = pd.DataFrame(rows)
    summary = detail.drop(columns="replicate").groupby(["model", "policy"], sort=False).mean(numeric_only=True).reset_index()
    costs = []
    for _, row in summary.iterrows():
        for missed_cost in (1, 5, 10, 25, 50, 100):
            for escalation_cost in (1, 5, 10):
                for basis, count in [("per_record", row.defer_n), ("per_contiguous_run", row.defer_runs)]:
                    loss = missed_cost*row.high_normal_n + count + escalation_cost*row.nonhigh_escalate_n
                    costs.append(dict(model=row.model, policy=row.policy, deferral_basis=basis,
                        cost_high_normal=missed_cost, cost_defer=1, cost_nonhigh_escalate=escalation_cost,
                        total_relative_loss=loss, relative_loss_per_record=loss/row.n))
    cost = pd.DataFrame(costs)
    save_csv(detail, outdir / "r1_policy_comparison_replicates.csv")
    save_csv(summary, outdir / "r1_policy_matched_deferral.csv")
    save_csv(cost, outdir / "r1_policy_relative_cost.csv")
    return summary, cost


def main() -> None:
    parser = argparse.ArgumentParser(description="Indoor Air R1 v4: R1 v3 analyses with four redesigned manuscript figures.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV")
    parser.add_argument("--outdir", type=Path, default=Path("Indoor_Air_2026_R1_outputs"))
    parser.add_argument("--weather", type=Path, default=Path(__file__).resolve().parent / "467110-2025-06.zip", help="CODiS daily weather ZIP (station 467110)")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    rawdir = args.outdir / "raw_outputs"
    rawdir.mkdir(parents=True, exist_ok=True)

    df, qc = load_and_prepare(args.input, CFG)
    weather = load_daily_weather(args.weather)
    if set(weather["date"]) != set(df["date"]):
        raise ValueError("Weather dates must match the CO2 monitoring dates exactly.")
    save_csv(qc, rawdir / "table_00_data_qc.csv")

    fsets = feature_sets(df)
    primary_features = fsets["primary_schedule"]
    splits = chronological_day_split(df, CFG)

    split_rows = []
    for name, dates in splits.items():
        split_rows.append({
            "split": name,
            "n_days": len(dates),
            "start_date": pd.Timestamp(dates[0]).date().isoformat(),
            "end_date": pd.Timestamp(dates[-1]).date().isoformat(),
        })
    save_csv(pd.DataFrame(split_rows), rawdir / "table_01_chronological_split.csv")

    daily = build_daily_summary(df)
    save_csv(daily, rawdir / "table_02_daily_summary.csv")

    point_corr, daily_corr = correlation_tables(df, daily)
    save_csv(point_corr, rawdir / "table_03_point_spearman_correlations.csv")
    save_csv(daily_corr, rawdir / "table_04_daily_spearman_correlations.csv")

    exp_summary = exposure_metric_summary(df)
    save_csv(exp_summary, rawdir / "table_05_absolute_vs_excess_summary.csv")

    zero_events = daily[daily["zero_departure_day"] == 1].copy()
    save_csv(zero_events, rawdir / "table_06_zero_departure_event_summary.csv")

    disruption = daily[daily["daily_service_disruption_flag"] == 1].copy()
    save_csv(disruption, rawdir / "table_07_disruption_day_summary.csv")

    thresholds = training_thresholds(df, splits, primary_features, CFG)
    threshold_table = pd.DataFrame([
        {"state": "warning", "quantile": CFG.warning_q, "threshold_ppm_h": thresholds["warning"]},
        {"state": "severe", "quantile": CFG.severe_q, "threshold_ppm_h": thresholds["severe"]},
        {"state": "critical", "quantile": CFG.critical_q, "threshold_ppm_h": thresholds["critical"]},
    ])
    save_csv(threshold_table, rawdir / "table_08_training_only_exposure_thresholds.csv")

    horizon_perf, pred_tables = evaluate_horizons(df, splits, primary_features, CFG)
    save_csv(horizon_perf, rawdir / "table_09_model_performance_by_horizon.csv")
    for (h, endpoint), pred in pred_tables.items():
        save_csv(pred, rawdir / f"predictions_{endpoint}_{h}h_test.csv")

    pred2 = pred_tables[(2, "excess")]
    sev_perf = severity_performance(pred2, "future_exc_2h_recalc", thresholds)
    save_csv(sev_perf, rawdir / "table_10_severity_dependent_performance.csv")

    fs_comp = compare_feature_sets_2h(df, splits, fsets, CFG)
    save_csv(fs_comp, rawdir / "table_11_feature_set_comparison_2h.csv")

    abs_perf, abs_pred = absolute_endpoint_robustness(df, splits, primary_features, CFG)
    save_csv(abs_perf, rawdir / "table_12_absolute_endpoint_robustness.csv")
    save_csv(abs_pred, rawdir / "predictions_absolute_2h_test.csv")

    domain_perf, domain_detail = domain_performance(df, splits, primary_features, CFG)
    save_csv(domain_perf, rawdir / "table_13_applicability_domain_performance.csv")
    save_csv(domain_detail, rawdir / "applicability_domain_test_detail.csv")

    severe_detection = future_severe_detection(domain_detail, thresholds)
    save_csv(severe_detection, rawdir / "table_16_future_severe_detection.csv")

    selective = selective_prediction_risk_coverage(domain_detail, thresholds, CFG)
    save_csv(selective, rawdir / "table_17_selective_prediction_risk_coverage.csv")

    policy, policy_detail = supervisory_policy_analysis(domain_detail, thresholds)
    save_csv(policy, rawdir / "table_18_supervisory_policy_comparison.csv")
    save_csv(policy_detail, rawdir / "supervisory_decision_test_detail.csv")
    reviewer_policy, reviewer_cost = reviewer_policy_comparison(domain_detail, policy_detail, thresholds, rawdir, CFG)
    reviewer_ood, reviewer_importance = reviewer_ood_and_importance(df, splits, primary_features, thresholds, rawdir, CFG)

    weather_stats, weather_counts, weather_events = r1_weather_analysis(
        df, daily, weather, splits, domain_detail, thresholds, rawdir, CFG)

    day_event_robustness, day_event_detail = severe_day_event_robustness(policy_detail, CFG)
    save_csv(day_event_robustness, rawdir / "table_19_severe_day_event_robustness.csv")
    save_csv(day_event_detail, rawdir / "severe_day_event_robustness_detail.csv")

    ad_sensitivity = applicability_domain_sensitivity_analysis(
        df, splits, primary_features, domain_detail, thresholds, CFG
    )
    save_csv(ad_sensitivity, rawdir / "table_20_applicability_domain_sensitivity.csv")

    holdout_1 = range_holdout_test(df, splits, primary_features, "hist_exc_2h_recalc", CFG)
    holdout_2 = range_holdout_test(df, splits, primary_features, "indoor_co2_ppm", CFG)
    holdout = pd.concat([holdout_1, holdout_2], ignore_index=True)
    save_csv(holdout, rawdir / "table_14_routine_to_severe_holdout.csv")

    vent, vent_profiles = ventilation_sensitivity_analysis(df, thresholds, CFG)
    save_csv(vent, rawdir / "table_15_ventilation_sensitivity.csv")
    save_csv(vent_profiles, rawdir / "ventilation_sensitivity_profiles.csv")

    df["hist_exc_2h_state"] = severity_label(df["hist_exc_2h_recalc"].fillna(-np.inf), thresholds)
    save_csv(df, rawdir / "analysis_ready_recomputed.csv")

    manuscript_table_1 = build_manuscript_table_1(horizon_perf, sev_perf, domain_perf, holdout)
    manuscript_table_2 = build_manuscript_table_2(policy, day_event_robustness, ad_sensitivity)
    manuscript_table_3 = build_manuscript_table_3(vent)
    save_csv(manuscript_table_1, args.outdir / "manuscript_table_1_prediction_reliability.csv")
    save_csv(manuscript_table_2, args.outdir / "manuscript_table_2_supervisory_policy.csv")
    save_csv(manuscript_table_3, args.outdir / "manuscript_table_3_ventilation_sensitivity.csv")

    plot_manuscript_workflow(args.outdir)
    plot_manuscript_reliability_degradation(horizon_perf, domain_detail, holdout, thresholds, args.outdir, CFG)
    plot_manuscript_risk_coverage(selective, reviewer_ood, domain_detail, thresholds, args.outdir)
    plot_manuscript_supervisory_policy(policy, reviewer_policy, reviewer_cost, args.outdir)

    test2 = horizon_perf[(horizon_perf["horizon_h"] == 2) & (horizon_perf["split"] == "test")]
    summary = {
        "input_file": str(args.input),
        "weather_file": str(args.weather),
        "weather_days": len(weather),
        "weather_role": "Retrospective daily summaries only; not predictors or AD inputs.",
        "weather_statistical_outputs": [
            "raw_outputs/r1_weather_descriptive_statistics.csv",
            "raw_outputs/r1_weather_group_counts.csv",
            "raw_outputs/r1_weather_key_events.csv",
            "raw_outputs/r1_weather_stratified_skill.csv",
        ],
        "reviewer_diagnostics": {
            "ood_by_split": "raw_outputs/r1_ood_by_split.csv",
            "feature_importance": "raw_outputs/r1_feature_importance.csv",
            "matched_deferral": "raw_outputs/r1_policy_matched_deferral.csv",
            "relative_cost": "raw_outputs/r1_policy_relative_cost.csv",
            "note": "Matched workload is retrospective; no outcome-based ranking. Costs are hypothetical; impurity importance is descriptive, not causal."
        },
        "range_holdout_comparison": json.loads(holdout.to_json(orient="records")),
        "ridge_scope": "Range-holdout only; scaler fitted on restricted training rows; fixed alpha=1.0; predictions not clipped.",
        "n_rows": int(len(df)),
        "n_days": int(df["date"].nunique()),
        "date_start": df["date"].min().date().isoformat(),
        "date_end": df["date"].max().date().isoformat(),
        "co2": {
            "indoor_mean_ppm": float(df["indoor_co2_ppm"].mean()),
            "indoor_max_ppm": float(df["indoor_co2_ppm"].max()),
            "outdoor_mean_ppm": float(df["outdoor_co2_ppm"].mean()),
            "excess_mean_ppm": float(df["excess_co2_ppm_recalc"].mean()),
        },
        "training_thresholds_ppm_h": thresholds,
        "zero_departure_dates": [pd.Timestamp(x).date().isoformat() for x in zero_events["date"]],
        "primary_2h_test_metrics": test2[["model", "r2", "rmse", "mae", "bias", "n"]].to_dict(orient="records"),
        "feature_set_note": (
            "Primary prediction excludes daily passenger totals and reconstructed 30/60-min passenger estimates; "
            "those are evaluated only as retrospective sensitivity features to avoid same-day information leakage."
        ),
        "reliability_aware_supervisory_policy": policy.to_dict(orient="records"),
        "future_severe_detection": severe_detection.to_dict(orient="records"),
        "severe_day_event_robustness": day_event_robustness.to_dict(orient="records"),
        "applicability_domain_sensitivity": ad_sensitivity.to_dict(orient="records"),
        "manuscript_outputs": {
            "tables": [
                "manuscript_table_1_prediction_reliability.csv",
                "manuscript_table_2_supervisory_policy.csv",
                "manuscript_table_3_ventilation_sensitivity.csv",
            ],
            "figures": [
                "manuscript_fig_0_research_workflow.png",
                "manuscript_fig_1_reliability_degradation.png",
                "manuscript_fig_2_risk_coverage.png",
                "manuscript_fig_3_supervisory_policy.png",
            ],
            "raw_outputs_directory": "raw_outputs",
        },
    }
    with open(args.outdir / "manuscript_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 78)
    print("Indoor Air full analysis completed")
    print("=" * 78)
    print(f"Input  : {args.input}")
    print(f"Weather: {args.weather} ({len(weather)} daily records; retrospective only)")
    print(f"Output : {args.outdir.resolve()}")
    print(f"Raw    : {rawdir.resolve()}")
    print("Manuscript outputs: 3 tables + 4 figures (600 dpi)")
    print(f"Rows   : {len(df):,}")
    print(f"Days   : {df['date'].nunique()}")
    print("Training-only 2-h exposure thresholds:")
    for k, v in thresholds.items():
        print(f"  {k:8s}: {v:8.2f} ppm h")
    print("\nPrimary 2-h chronological test performance:")
    print(test2[["model", "r2", "rmse", "mae", "bias", "n"]].round(4).to_string(index=False))
    print("\nRange-holdout comparison (GB, RF, standardized Ridge):")
    print(holdout[["holdout_variable", "model", "n_train_routine", "n_test_in_range",
                   "n_test_extrapolation", "rmse_in_range", "rmse_extrapolation", "edr",
                   "nrmse_extrapolation", "mae_skill_extrapolation"]].round(4).to_string(index=False))
    print("\nRetrospective weather: daily counts by chronological split:")
    print(weather_counts.loc[weather_counts.group_type.eq("split"),
          ["group", "n_days", "rain_days", "trace_rain_days", "high_exposure_days", "visibility_valid_days"]].to_string(index=False))
    print("\nReliability-aware supervisory policy comparison:")
    cols = [
        "model", "policy", "future_severe_n", "future_severe_escalate_rate",
        "future_severe_defer_rate", "future_severe_normal_rate",
        "nonsevere_escalate_rate", "nonsevere_defer_rate",
    ]
    print(policy[cols].round(4).to_string(index=False))

    print("\nOOD rates by split (training evaluated leave-one-out):")
    print(reviewer_ood.loc[reviewer_ood.subset.eq("all"), ["split", "n", "ood_n", "ood_rate"]].round(4).to_string(index=False))
    print("\nMatched deferral and operational burden (random: mean of 200 replicates):")
    print(reviewer_policy[["model", "policy", "defer_n", "high_normal_n", "nonhigh_defer_n", "defer_runs"]].round(3).to_string(index=False))
    print("\nTop five training impurity-based features per model:")
    print(reviewer_importance.loc[reviewer_importance["rank"] <= 5].round(4).to_string(index=False))
    print("\nSevere day/episode robustness (first severe record):")
    rcols = [
        "scope", "model", "policy", "n_units", "initially_protected_n",
        "fully_missed_n",
    ]
    print(day_event_robustness[rcols].to_string(index=False))

    print("\nApplicability-domain sensitivity for reliability-aware supervision:")
    for model_name in ["GradientBoosting", "RandomForest"]:
        z = ad_sensitivity[ad_sensitivity["model"] == model_name]
        if len(z):
            print(
                f"  {model_name}: severe protected "
                f"{100*z['severe_protected_rate'].min():.1f}--{100*z['severe_protected_rate'].max():.1f}% across AD grid; "
                f"severe-day initial protection "
                f"{100*z['severe_day_initially_protected_rate'].min():.1f}--{100*z['severe_day_initially_protected_rate'].max():.1f}%"
            )

    print("\nIMPORTANT: update manuscript numeric results from these outputs; do not reuse older values blindly.")


if __name__ == "__main__":
    main()
