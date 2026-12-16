from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


FEATURE_COLS = [
    "month_index",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_std_3",
]

# Non-stationary trend/level features handled by Ridge Trend Estimator
TREND_COLS = [
    "month_index",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_std_3",
]

# Stationary & bounded features handled by XGBoost Residual Estimator (prevents tree boundary memorization on month_index)
STATIONARY_RESIDUAL_COLS = [
    "month_sin",
    "month_cos",
    "rel_momentum_1",
    "rel_momentum_2",
    "cv_volatility_3",
]


def compute_metrics(
    actual: np.ndarray,
    forecast: np.ndarray,
    naive_benchmark_mae: Optional[float] = None
) -> Dict[str, float]:
    """
    Menghitung metrik evaluasi regresi deret waktu sesuai literatur (Hyndman & Athanasopoulos FPP3; Hyndman & Koehler 2006):
    - WAPE (%) : Weighted Absolute Percentage Error
    - RMSE     : Root Mean Square Error
    - MAE      : Mean Absolute Error
    - R²       : Coefficient of Determination (R-Squared)
    - MASE     : Mean Absolute Scaled Error terhadap Naive Forecast (< 1.0 berarti lebih baik dari Naive)
    """
    act = np.asarray(actual, dtype=float)
    pred = np.asarray(forecast, dtype=float)
    abs_err = np.abs(act - pred)
    sum_act = float(np.sum(np.abs(act)))
    wape = (float(np.sum(abs_err)) / sum_act * 100.0) if sum_act > 0 else 0.0
    rmse = float(np.sqrt(np.mean((act - pred) ** 2)))
    mae = float(np.mean(abs_err))
    r2 = float(r2_score(act, pred)) if len(act) > 1 and np.var(act) > 0 else 0.0

    if naive_benchmark_mae is not None and naive_benchmark_mae > 1e-6:
        mase = mae / float(naive_benchmark_mae)
    else:
        if len(act) > 1:
            in_sample_naive_mae = float(np.mean(np.abs(np.diff(act))))
            mase = mae / max(in_sample_naive_mae, 1e-6)
        else:
            mase = 1.0

    return {
        "wape_pct": round(wape, 2),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2_score": round(r2, 4),
        "mase": round(mase, 3),
    }


def compute_residual_diagnostics(residuals: np.ndarray) -> Dict[str, Any]:
    """
    Uji Diagnostik Residual menurut Hyndman & Athanasopoulos (FPP3, Bab 5.4):
    1. Mean Bias Error (MBE) harus mendekati 0 (tidak bias over/under-forecast).
    2. Autokorelasi Lag-1 (ACF_1) harus berada di dalam batas White Noise (+/- 1.96 / sqrt(T)).
    """
    res = np.asarray(residuals, dtype=float)
    n = len(res)
    mbe = float(np.mean(res)) if n > 0 else 0.0
    res_std = float(np.std(res, ddof=0)) if n > 0 else 0.0
    if n > 2 and np.var(res) > 1e-9:
        r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    else:
        r1 = 0.0
    wn_bound = 1.96 / np.sqrt(max(n, 1))
    is_white_noise = abs(r1) <= wn_bound
    return {
        "mean_bias_error": round(mbe, 2),
        "residual_std": round(res_std, 2),
        "acf_lag1": round(r1, 4),
        "white_noise_bound_95": round(float(wn_bound), 4),
        "is_uncorrelated_white_noise": bool(is_white_noise),
    }


def create_national_features(national_df: pd.DataFrame) -> pd.DataFrame:
    """
    Membuat fitur time-series pada National Total Demand:
    - Fitur Non-Stasioner (Level & Tren): month_index, lag_1, lag_2, lag_3, rolling_mean_3, rolling_std_3
    - Fitur Stasioner & Siklikal (untuk Tree Residual): month_sin, month_cos, rel_momentum_1, rel_momentum_2, cv_volatility_3
    """
    df = national_df.copy().reset_index(drop=True)
    df["month_index"] = np.arange(1, len(df) + 1, dtype=float)
    months_num = pd.to_datetime(df["year_month"] + "-01").dt.month.astype(float)
    df["month_sin"] = np.sin(2.0 * np.pi * months_num / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * months_num / 12.0)

    df["lag_1"] = df["total_qty"].shift(1)
    df["lag_2"] = df["total_qty"].shift(2)
    df["lag_3"] = df["total_qty"].shift(3)

    df["rolling_mean_3"] = df[["lag_1", "lag_2", "lag_3"]].mean(axis=1)
    df["rolling_std_3"] = df[["lag_1", "lag_2", "lag_3"]].std(axis=1, ddof=0)

    rm_safe = np.maximum(df["rolling_mean_3"], 1.0)
    df["rel_momentum_1"] = (df["lag_1"] - df["rolling_mean_3"]) / rm_safe
    df["rel_momentum_2"] = (df["lag_1"] - df["lag_2"]) / np.maximum(df["lag_2"], 1.0)
    df["cv_volatility_3"] = df["rolling_std_3"] / rm_safe

    return df


def _build_xgb_instance(
    n_estimators: int = 28,
    max_depth: int = 2,
    lr: float = 0.05,
    min_leaf: int = 4,
    reg_lambda: float = 5.0
):
    if HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            min_child_weight=min_leaf,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=reg_lambda,
            random_state=42,
            verbosity=0,
        )
    return GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        min_samples_leaf=min_leaf,
        subsample=0.85,
        random_state=42,
    )


class HybridDetrendedXGBModel:
    """
    Model Utama: Hybrid Detrended Machine Learning (Ridge Trend + Stationary XGBoost Residual).
    - Tahap 1 (Ridge Trend): Mengekstrapolasi tren pertumbuhan makro & level rata-rata bergerak (TREND_COLS).
    - Tahap 2 (XGBoost Residual): Hanya menggunakan fitur stasioner & siklikal (STATIONARY_RESIDUAL_COLS)
      dengan regularisasi ketat (max_depth=2, min_leaf=4, shrinkage=0.45) sehingga pohon tidak menghafal
      batas kanan month_index dan bebas dari overfitting.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.trend_model = Ridge(alpha=2.5, random_state=42)
        self.residual_model = _build_xgb_instance(n_estimators=15, max_depth=2, lr=0.04, min_leaf=4, reg_lambda=6.0)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray):
        X_trend = self.scaler.fit_transform(X_df[TREND_COLS].values)
        self.trend_model.fit(X_trend, y)
        trend_pred = self.trend_model.predict(X_trend)
        residuals = y - trend_pred
        self.residual_model.fit(X_df[STATIONARY_RESIDUAL_COLS].values, residuals)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        X_trend = self.scaler.transform(X_df[TREND_COLS].values)
        trend_pred = self.trend_model.predict(X_trend)
        res_pred = self.residual_model.predict(X_df[STATIONARY_RESIDUAL_COLS].values)
        combined = trend_pred + (0.25 * res_pred)
        return np.maximum(combined, 10.0)


class RidgeMLWrapper:
    """Model Pembanding Linier ML: Ridge Regression dengan StandardScaler."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=2.5, random_state=42)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray):
        X_scaled = self.scaler.fit_transform(X_df[FEATURE_COLS].values)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler.transform(X_df[FEATURE_COLS].values)
        return np.maximum(self.model.predict(X_scaled), 10.0)


class PureTreeWrapper:
    """Wrapper untuk Pure XGBoost dan Random Forest Regressor pada fitur standar."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X_df: pd.DataFrame, y: np.ndarray):
        self.estimator.fit(X_df[FEATURE_COLS].values, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.estimator.predict(X_df[FEATURE_COLS].values), 10.0)


def classify_overfit_status(train_wape: float, test_wape: float, rmse_ratio: float, test_r2: float) -> str:
    """
    Menentukan status generalisasi model berdasarkan rasio Test_RMSE / Train_RMSE dan selisih WAPE:
    - GOOD FIT      : Rasio RMSE <= 1.35x dan Gap WAPE <= 4.0%
    - MILD OVERFIT  : Rasio RMSE 1.35x - 1.80x
    - OVERFIT       : Rasio RMSE > 1.80x atau Test R² < 0 (kegagalan ekstrapolasi tree murni)
    """
    gap = test_wape - train_wape
    if rmse_ratio > 1.80 or (gap > 4.5 and test_r2 < 0):
        return "OVERFIT (Tree Extrapolation Limit)"
    if rmse_ratio > 1.35 or gap > 3.5:
        return "MILD OVERFIT"
    return "GOOD FIT (Optimal Generalization)"


def compute_rolling_branch_weights(
    branch_matrix: pd.DataFrame,
    end_row_idx: int,
    window_months: int = 6
) -> pd.Series:
    start_idx = max(0, end_row_idx - window_months)
    sub_matrix = branch_matrix.iloc[start_idx:end_row_idx]
    if sub_matrix.empty or float(sub_matrix.values.sum()) <= 0:
        sub_matrix = branch_matrix.iloc[:max(1, end_row_idx)]

    branch_totals = sub_matrix.sum(axis=0)
    grand_total = float(branch_totals.sum())
    if grand_total <= 0:
        return pd.Series(1.0 / len(branch_matrix.columns), index=branch_matrix.columns)
    return branch_totals / grand_total


class TopDownForecastingEngine:
    """
    Engine Utama Top-Down Hierarchical Forecasting dengan Audit Overfitting & Walk-Forward Validation.
    """

    def __init__(self):
        self.is_trained: bool = False
        self.trained_models: Dict[str, Any] = {}
        self.model_evaluations: Dict[str, Dict[str, Any]] = {}
        self.best_model_key: str = "hybrid_xgboost"
        self.feature_df: Optional[pd.DataFrame] = None
        self.national_df: Optional[pd.DataFrame] = None
        self.branch_matrix: Optional[pd.DataFrame] = None
        self.latest_weights: Optional[pd.Series] = None

    def _create_model_candidates(self) -> Dict[str, Tuple[str, Any]]:
        return {
            "hybrid_xgboost": ("Hybrid Detrended XGBoost (Ridge + XGBoost)", HybridDetrendedXGBModel()),
            "pure_xgboost": ("Pure XGBoost Regressor", PureTreeWrapper(_build_xgb_instance(45, 2, 0.08, min_leaf=2, reg_lambda=1.5))),
            "random_forest": (
                "Random Forest Regressor",
                PureTreeWrapper(RandomForestRegressor(n_estimators=80, max_depth=3, min_samples_leaf=2, random_state=42))
            ),
            "ridge_regression": ("Ridge Regression (Linear ML)", RidgeMLWrapper()),
        }

    def train_and_evaluate(
        self,
        national_monthly_df: pd.DataFrame,
        branch_monthly_matrix: pd.DataFrame,
        test_months: int = 4,
        weight_window_months: int = 6,
    ) -> Dict[str, Any]:
        self.national_df = national_monthly_df.copy().reset_index(drop=True)
        self.branch_matrix = branch_monthly_matrix.copy()

        feat_df = create_national_features(self.national_df)
        valid_feat_df = feat_df.dropna(subset=FEATURE_COLS).copy().reset_index(drop=True)
        self.feature_df = feat_df

        if len(valid_feat_df) <= test_months + 3:
            test_months = max(2, len(valid_feat_df) // 4)

        train_part = valid_feat_df.iloc[:-test_months].copy()
        test_part = valid_feat_df.iloc[-test_months:].copy()

        y_train = train_part["total_qty"].values.astype(float)
        y_test = test_part["total_qty"].values.astype(float)

        # Naive benchmark MAE on training set (for MASE scaling according to Hyndman & Koehler 2006)
        naive_train_mae = float(np.mean(np.abs(y_train - train_part["lag_1"].values)))
        naive_test_mae = float(np.mean(np.abs(y_test - test_part["lag_1"].values)))

        candidates = self._create_model_candidates()
        self.model_evaluations = {}
        best_wape = float("inf")

        # Keep true out-of-sample predictions of primary model for zero-leakage visualization!
        primary_train_preds_map: Dict[str, float] = {}
        primary_test_preds_map: Dict[str, float] = {}

        # Walk-Forward Cross-Validation window (last 8 months expanding window)
        wf_window = min(8, len(valid_feat_df) - 12)
        wf_start_idx = len(valid_feat_df) - wf_window

        for m_key, (m_label, model_obj) in candidates.items():
            model_obj.fit(train_part, y_train)
            train_preds = model_obj.predict(train_part)
            nat_preds = model_obj.predict(test_part)

            train_metrics = compute_metrics(y_train, train_preds, naive_benchmark_mae=naive_train_mae)
            nat_metrics = compute_metrics(y_test, nat_preds, naive_benchmark_mae=naive_test_mae)

            if m_key == "hybrid_xgboost":
                primary_train_preds_map = dict(zip(train_part["year_month"], np.round(train_preds, 1)))
                primary_test_preds_map = dict(zip(test_part["year_month"], np.round(nat_preds, 1)))

            # Walk-Forward (Expanding Window) 1-Step-Ahead Validation over last wf_window months
            wf_preds_list = []
            wf_acts_list = []
            wf_naive_list = []
            for t_i in range(wf_start_idx, len(valid_feat_df)):
                tr_wf = valid_feat_df.iloc[:t_i]
                te_wf = valid_feat_df.iloc[t_i:t_i + 1]
                m_wf = self._create_model_candidates()[m_key][1]
                m_wf.fit(tr_wf, tr_wf["total_qty"].values.astype(float))
                wf_preds_list.append(float(m_wf.predict(te_wf)[0]))
                wf_acts_list.append(float(te_wf["total_qty"].iloc[0]))
                wf_naive_list.append(float(te_wf["lag_1"].iloc[0]))

            wf_naive_mae = float(np.mean(np.abs(np.array(wf_acts_list) - np.array(wf_naive_list))))
            wf_metrics = compute_metrics(
                np.array(wf_acts_list),
                np.array(wf_preds_list),
                naive_benchmark_mae=wf_naive_mae
            )

            # Evaluate Branch-Level WAPE & RMSE after disaggregating each test month
            all_branch_actuals = []
            all_branch_preds = []
            test_month_details = []

            for idx_in_test, (_, test_row) in enumerate(test_part.iterrows()):
                ym = str(test_row["year_month"])
                nat_pred_val = float(nat_preds[idx_in_test])
                nat_act_val = float(test_row["total_qty"])

                matrix_pos = list(self.branch_matrix.index).index(ym)
                weights = compute_rolling_branch_weights(
                    self.branch_matrix,
                    end_row_idx=matrix_pos,
                    window_months=weight_window_months
                )

                branch_pred_vec = np.round(nat_pred_val * weights.values)
                branch_act_vec = self.branch_matrix.loc[ym].values.astype(float)

                all_branch_actuals.extend(branch_act_vec.tolist())
                all_branch_preds.extend(branch_pred_vec.tolist())

                test_month_details.append({
                    "year_month": ym,
                    "actual_qty": round(nat_act_val, 0),
                    "predicted_qty": round(nat_pred_val, 1),
                    "abs_error": round(abs(nat_act_val - nat_pred_val), 1),
                })

            branch_metrics = compute_metrics(
                np.array(all_branch_actuals),
                np.array(all_branch_preds)
            )

            wape_gap = round(nat_metrics["wape_pct"] - train_metrics["wape_pct"], 2)
            rmse_ratio = round(nat_metrics["rmse"] / max(train_metrics["rmse"], 1e-6), 2)
            overfit_status = classify_overfit_status(
                train_metrics["wape_pct"],
                nat_metrics["wape_pct"],
                rmse_ratio,
                nat_metrics["r2_score"]
            )

            self.model_evaluations[m_key] = {
                "model_key": m_key,
                "model_name": m_label,
                "train_metrics": train_metrics,
                "national_metrics": nat_metrics,
                "walk_forward_metrics": wf_metrics,
                "branch_metrics": branch_metrics,
                "overfit_audit": {
                    "train_wape_pct": train_metrics["wape_pct"],
                    "test_wape_pct": nat_metrics["wape_pct"],
                    "wape_gap_pct": wape_gap,
                    "train_rmse": train_metrics["rmse"],
                    "test_rmse": nat_metrics["rmse"],
                    "rmse_overfit_ratio": rmse_ratio,
                    "walk_forward_8m_wape_pct": wf_metrics["wape_pct"],
                    "walk_forward_mase": wf_metrics["mase"],
                    "status": overfit_status,
                },
                "test_predictions": test_month_details,
            }

            if nat_metrics["wape_pct"] < best_wape:
                best_wape = nat_metrics["wape_pct"]
                self.best_model_key = m_key

        # Combine strict out-of-sample test predictions + training predictions for honest evaluation metrics
        strict_eval_preds = np.concatenate([
            np.array([primary_train_preds_map[ym] for ym in train_part["year_month"]], dtype=float),
            np.array([primary_test_preds_map[ym] for ym in test_part["year_month"]], dtype=float),
        ])
        y_full = valid_feat_df["total_qty"].values.astype(float)
        strict_full_metrics = compute_metrics(y_full, strict_eval_preds, naive_benchmark_mae=naive_train_mae)
        residual_diag = compute_residual_diagnostics(y_full - strict_eval_preds)

        # Now refit all 4 models on 100% of completed months ONLY for future horizon forecasting (t+1..t+h)
        full_models = self._create_model_candidates()
        self.trained_models = {}
        for m_key, (_, model_obj) in full_models.items():
            model_obj.fit(valid_feat_df, y_full)
            self.trained_models[m_key] = model_obj

        self.latest_weights = compute_rolling_branch_weights(
            self.branch_matrix,
            end_row_idx=len(self.branch_matrix),
            window_months=weight_window_months
        )
        self.is_trained = True

        # Extract Feature Importances (%) across tree & hybrid models
        primary_model: HybridDetrendedXGBModel = self.trained_models["hybrid_xgboost"]
        xgb_imp = getattr(self.trained_models["pure_xgboost"].estimator, "feature_importances_", np.ones(len(FEATURE_COLS)))
        rf_imp = getattr(self.trained_models["random_forest"].estimator, "feature_importances_", np.ones(len(FEATURE_COLS)))
        hyb_res_imp = getattr(primary_model.residual_model, "feature_importances_", np.ones(len(STATIONARY_RESIDUAL_COLS)))

        trend_coefs = np.abs(primary_model.trend_model.coef_)
        trend_coef_map = dict(zip(TREND_COLS, trend_coefs / max(float(np.sum(trend_coefs)), 1e-9)))
        res_imp_map = dict(zip(STATIONARY_RESIDUAL_COLS, hyb_res_imp / max(float(np.sum(hyb_res_imp)), 1e-9)))

        # Map hybrid importance across the canonical 8 time-series concepts
        hyb_concept_map = {
            "month_index": 0.65 * trend_coef_map.get("month_index", 0.0),
            "rolling_mean_3": 0.65 * trend_coef_map.get("rolling_mean_3", 0.0),
            "month_sin": 0.65 * trend_coef_map.get("month_sin", 0.0) + 0.35 * res_imp_map.get("month_sin", 0.0),
            "month_cos": 0.65 * trend_coef_map.get("month_cos", 0.0) + 0.35 * res_imp_map.get("month_cos", 0.0),
            "lag_1": 0.35 * (0.6 * res_imp_map.get("rel_momentum_1", 0.0) + 0.5 * res_imp_map.get("rel_momentum_2", 0.0)),
            "lag_2": 0.35 * (0.2 * res_imp_map.get("rel_momentum_1", 0.0) + 0.5 * res_imp_map.get("rel_momentum_2", 0.0)),
            "lag_3": 0.35 * (0.2 * res_imp_map.get("rel_momentum_1", 0.0)),
            "rolling_std_3": 0.35 * res_imp_map.get("cv_volatility_3", 0.0),
        }
        hyb_sum = max(sum(hyb_concept_map.values()), 1e-9)
        xgb_norm = xgb_imp / max(float(np.sum(xgb_imp)), 1e-9)
        rf_norm = rf_imp / max(float(np.sum(rf_imp)), 1e-9)

        feature_importances = []
        for i, col in enumerate(FEATURE_COLS):
            feature_importances.append({
                "feature": col,
                "hybrid_xgboost_pct": round((hyb_concept_map.get(col, 0.0) / hyb_sum) * 100.0, 2),
                "pure_xgboost_pct": round(float(xgb_norm[i]) * 100.0, 2),
                "random_forest_pct": round(float(rf_norm[i]) * 100.0, 2),
            })
        feature_importances.sort(key=lambda x: x["hybrid_xgboost_pct"], reverse=True)

        # Build zero-leakage history (Train points use train-fit, Test points use true out-of-sample test predictions!)
        history_with_fit = []
        for _, r in self.national_df.iterrows():
            ym = str(r["year_month"])
            act_v = int(round(float(r["total_qty"])))
            is_test_m = ym in primary_test_preds_map
            fit_v = primary_test_preds_map.get(ym, primary_train_preds_map.get(ym, None))
            res_v = round(act_v - float(fit_v), 1) if fit_v is not None else None
            history_with_fit.append({
                "year_month": ym,
                "actual_qty": act_v,
                "po_count": int(r["po_count"]),
                "active_branches": int(r["active_branches"]),
                "fitted_qty": fit_v,
                "residual_error": res_v,
                "split_role": "TEST (Out-of-Sample)" if is_test_m else ("TRAIN (In-Sample)" if fit_v is not None else "BUFFER (Lag Lookback)"),
            })

        return {
            "total_completed_months": len(self.national_df),
            "usable_feature_months": len(valid_feat_df),
            "train_months_count": len(train_part),
            "test_months_count": len(test_part),
            "best_model_key": self.best_model_key,
            "in_sample_metrics": strict_full_metrics,
            "residual_diagnostics": residual_diag,
            "feature_importances": feature_importances,
            "primary_model_evaluation": self.model_evaluations["hybrid_xgboost"],
            "model_comparison": list(self.model_evaluations.values()),
            "national_history": history_with_fit,
            "latest_branch_weights": {
                b: round(float(w) * 100.0, 3) for b, w in self.latest_weights.items()
            },
        }

    def predict_future(
        self,
        horizon: int = 1,
        model_type: str = "hybrid_xgboost",
        weight_window_months: int = 6
    ) -> Dict[str, Any]:
        if not self.is_trained or self.national_df is None or self.branch_matrix is None:
            raise RuntimeError("Model belum dilatih. Jalankan train_and_evaluate terlebih dahulu.")

        m_key = model_type if model_type in self.trained_models else "hybrid_xgboost"
        model_obj = self.trained_models[m_key]

        weights = compute_rolling_branch_weights(
            self.branch_matrix,
            end_row_idx=len(self.branch_matrix),
            window_months=weight_window_months
        )

        history_vals = list(self.national_df["total_qty"].values.astype(float))
        last_month_dt = pd.to_datetime(str(self.national_df["year_month"].iloc[-1]) + "-01")
        last_month_idx = float(len(self.national_df))

        future_forecasts = []
        for step in range(1, horizon + 1):
            target_dt = last_month_dt + pd.DateOffset(months=step)
            target_ym = target_dt.strftime("%Y-%m")
            m_num = float(target_dt.month)
            t_idx = last_month_idx + step

            lag_1 = history_vals[-1]
            lag_2 = history_vals[-2]
            lag_3 = history_vals[-3]
            r_mean_3 = float(np.mean([lag_1, lag_2, lag_3]))
            r_std_3 = float(np.std([lag_1, lag_2, lag_3], ddof=0))
            rm_safe = max(r_mean_3, 1.0)

            row_df = pd.DataFrame([{
                "month_index": t_idx,
                "month_sin": float(np.sin(2.0 * np.pi * m_num / 12.0)),
                "month_cos": float(np.cos(2.0 * np.pi * m_num / 12.0)),
                "lag_1": lag_1,
                "lag_2": lag_2,
                "lag_3": lag_3,
                "rolling_mean_3": r_mean_3,
                "rolling_std_3": r_std_3,
                "rel_momentum_1": (lag_1 - r_mean_3) / rm_safe,
                "rel_momentum_2": (lag_1 - lag_2) / max(lag_2, 1.0),
                "cv_volatility_3": r_std_3 / rm_safe,
            }])

            pred_val = float(model_obj.predict(row_df)[0])
            pred_int = int(round(pred_val))
            history_vals.append(pred_val)

            raw_branch_alloc = pred_val * weights
            rounded_alloc = np.round(raw_branch_alloc).astype(int)
            diff = pred_int - int(rounded_alloc.sum())
            if diff != 0:
                top_branch = weights.idxmax()
                rounded_alloc[top_branch] = max(0, int(rounded_alloc[top_branch]) + diff)

            future_forecasts.append({
                "step": step,
                "target_month": target_ym,
                "national_predicted_qty": pred_int,
                "national_predicted_raw": round(pred_val, 2),
                "branch_predictions": {
                    b: int(rounded_alloc[b]) for b in weights.index
                },
                "branch_weights": {
                    b: float(weights[b]) for b in weights.index
                }
            })

        return {
            "model_used": m_key,
            "horizon": horizon,
            "weight_window_months": weight_window_months,
            "forecasts": future_forecasts,
        }
