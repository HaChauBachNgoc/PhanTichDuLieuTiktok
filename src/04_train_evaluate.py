"""Bước 4 — Huấn luyện, so sánh mô hình và lưu pipeline dự đoán is_viral."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CURATED_PATH,
    ETL_SUMMARY_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    ROOT,
    enable_utf8_console,
    ensure_dirs,
    load_json,
    save_json,
)
from modeling import train_and_evaluate  # noqa: E402

METRIC_SPECS = [
    ("roc_auc", "ROC-AUC", "#2563eb"),
    ("f1", "F1", "#16a34a"),
    ("precision", "Precision", "#f59e0b"),
    ("recall", "Recall", "#ef4444"),
]


def plot_model_report(model_results: list[dict], importance: list[dict], best_name: str) -> Path:
    path = FIGURES_DIR / "model_comparison_importance.png"
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    x = np.arange(len(model_results))
    for idx, (key, label, color) in enumerate(METRIC_SPECS):
        values = [m[key] for m in model_results]
        bars = axes[0].bar(x + (idx - 1.5) * 0.19, values, width=0.19, label=label, color=color, alpha=0.88)
        for bar, value in zip(bars, values):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.2f}",
                ha="center",
                fontsize=7,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m["short_name"] for m in model_results])
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Giá trị")
    axes[0].set_title("So sánh mô hình trên tập test")
    axes[0].legend(ncol=2, fontsize=8)

    top = importance[:10][::-1]
    axes[1].barh([item["feature"] for item in top], [item["importance"] for item in top], color="#0ea5e9")
    axes[1].set_xlabel("Độ quan trọng (chuẩn hóa)")
    axes[1].set_title(f"Độ quan trọng đặc trưng — {best_name}")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    enable_utf8_console()
    ensure_dirs()
    started = time.perf_counter()

    if not CURATED_PATH.exists():
        raise SystemExit("LỖI: chưa có data/curated/fact_tiktok_videos.parquet. Chạy bước 02 trước.")

    df = pd.read_parquet(CURATED_PATH)
    try:
        result = train_and_evaluate(df, verbose=True)
    except ValueError as exc:
        raise SystemExit(f"LỖI: {exc}")

    joblib.dump(result["best_pipeline"], MODEL_PATH)

    importance = result["feature_importance"]
    figure_path = plot_model_report(result["models"], importance, result["best_model"])

    viral_definition = {}
    if ETL_SUMMARY_PATH.exists():
        viral_definition = load_json(ETL_SUMMARY_PATH).get("viral_definition", {})

    metrics = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "random_state": result["random_state"],
        "decision_threshold": result["decision_threshold"],
        "dataset": result["dataset"],
        "viral_definition": viral_definition,
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "excluded": ["views", "weighted_engagement_rate"],
            "exclusion_reason": "Loại khỏi X để tránh rò rỉ nhãn (BR-04).",
        },
        "models": result["models"],
        "best_model": result["best_model"],
        "feature_importance": importance,
        "model_file": str(MODEL_PATH.relative_to(ROOT)),
        "figure": str(figure_path.relative_to(ROOT)),
        "runtime_seconds": round(time.perf_counter() - started, 2),
    }
    save_json(metrics, METRICS_PATH)

    best = next(model for model in result["models"] if model["selected"])
    print(f"\nMô hình được chọn: {best['name']} (ROC-AUC = {best['roc_auc']:.4f})")
    if best["roc_auc"] < 0.70:
        print("CẢNH BÁO: ROC-AUC dưới ngưỡng 0,70 — cần giải thích trong báo cáo (MT-02).")
    print(f"Đã lưu {MODEL_PATH.relative_to(ROOT)} và {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
