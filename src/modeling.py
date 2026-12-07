"""Huấn luyện và đánh giá mô hình dự đoán is_viral dùng chung cho pipeline và giao diện."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:  # thiếu hoặc lỗi phiên bản -> dùng phương án dự phòng
    HAS_XGBOOST = False

from common import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE

MIN_ROWS = 60
MIN_CLASS_SAMPLES = 5


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def build_models(neg_pos_ratio: float) -> list[tuple[str, str, object]]:
    models: list[tuple[str, str, object]] = [
        (
            "Logistic Regression",
            "Logistic",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        ),
        (
            "Random Forest",
            "Random Forest",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
    if HAS_XGBOOST:
        models.append(
            (
                "XGBoost",
                "XGBoost",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    scale_pos_weight=neg_pos_ratio,
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    else:
        models.append(
            (
                "HistGradientBoosting (dự phòng XGBoost)",
                "HistGB",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.08,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            )
        )
    return models


def collapse_importance(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> list[dict]:
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()

    if hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
    elif hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    else:
        sample = X_test.sample(min(4000, len(X_test)), random_state=RANDOM_STATE)
        result = permutation_importance(
            pipeline,
            sample,
            y_test.loc[sample.index],
            scoring="roc_auc",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        values = np.clip(result.importances_mean, 0.0, None)

    aggregated: dict[str, float] = {}
    for raw_name, value in zip(names, values):
        feature = raw_name.split("__", 1)[1]
        if feature.startswith("category_"):
            feature = "category"
        elif feature.startswith("duration_group_"):
            feature = "duration_group"
        aggregated[feature] = aggregated.get(feature, 0.0) + float(value)

    total = sum(aggregated.values()) or 1.0
    importance = [
        {"feature": feature, "importance": round(value / total, 4)}
        for feature, value in aggregated.items()
        if value > 0
    ]
    importance.sort(key=lambda item: item["importance"], reverse=True)
    return importance


def train_and_evaluate(df: pd.DataFrame, verbose: bool = False) -> dict:
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_viral"].astype(int)

    if len(df) < MIN_ROWS:
        raise ValueError(
            f"cần ít nhất {MIN_ROWS} video hợp lệ để huấn luyện (hiện có {len(df)})"
        )
    if y.nunique() < 2:
        raise ValueError("dữ liệu chỉ có một lớp is_viral nên không thể huấn luyện")
    class_counts = y.value_counts()
    if int(class_counts.min()) < MIN_CLASS_SAMPLES:
        raise ValueError(
            f"mỗi lớp is_viral cần ít nhất {MIN_CLASS_SAMPLES} mẫu để chia train/test"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    neg_pos_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    model_results: list[dict] = []
    fitted: dict[str, Pipeline] = {}
    for name, short_name, estimator in build_models(neg_pos_ratio):
        if verbose:
            print(f"Đang huấn luyện {name} ...")
        pipeline = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)

        probability = pipeline.predict_proba(X_test)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        result = {
            "name": name,
            "short_name": short_name,
            "roc_auc": round(float(roc_auc_score(y_test, probability)), 4),
            "f1": round(float(f1_score(y_test, prediction, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, prediction, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, prediction, zero_division=0)), 4),
            "selected": False,
        }
        model_results.append(result)
        fitted[name] = pipeline
        if verbose:
            print(
                f"  ROC-AUC={result['roc_auc']:.4f} · F1={result['f1']:.4f} "
                f"· Precision={result['precision']:.4f} · Recall={result['recall']:.4f}"
            )

    best_index = max(
        range(len(model_results)),
        key=lambda index: (model_results[index]["roc_auc"], model_results[index]["f1"]),
    )
    best_result = model_results[best_index]
    best_result["selected"] = True
    best_pipeline = fitted[best_result["name"]]

    return {
        "models": model_results,
        "best_model": best_result["name"],
        "best_pipeline": best_pipeline,
        "feature_importance": collapse_importance(best_pipeline, X_test, y_test),
        "dataset": {
            "rows": int(len(df)),
            "positive_rate": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "random_state": RANDOM_STATE,
        "decision_threshold": 0.5,
    }
