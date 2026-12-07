"""Cấu hình, đường dẫn và tiện ích dùng chung cho toàn bộ pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = ROOT / "data" / "raw"
DATA_CURATED_DIR = ROOT / "data" / "curated"
FIGURES_DIR = ROOT / "outputs" / "figures"
MODELS_DIR = ROOT / "outputs" / "models"

RAW_PATH = DATA_RAW_DIR / "tiktok_raw.parquet"
CURATED_PATH = DATA_CURATED_DIR / "fact_tiktok_videos.parquet"
MODEL_PATH = MODELS_DIR / "viral_predictor.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
HYPOTHESIS_PATH = MODELS_DIR / "hypothesis_results.json"
ETL_SUMMARY_PATH = MODELS_DIR / "etl_summary.json"
INGEST_LOG_PATH = MODELS_DIR / "ingest_log.json"

RANDOM_STATE = 42
ALPHA = 0.05
DEFAULT_N_ROWS = 200_000

# QT-01: viral = nhóm lượt xem cao (top 10%) VÀ weighted_engagement_rate trên trung vị.
# Đổi VIRAL_RULE thành "or" nếu hội đồng chốt điều kiện HOẶC.
VIRAL_VIEWS_QUANTILE = 0.90
VIRAL_ENGAGEMENT_QUANTILE = 0.50
VIRAL_RULE = "and"

REQUIRED_COLUMNS = [
    "video_id",
    "create_time",
    "duration_sec",
    "views",
    "likes",
    "comments",
    "shares",
    "saves",
]

CATEGORIES = [
    "Giải trí",
    "Âm nhạc",
    "Hài hước",
    "Ẩm thực",
    "Thể thao",
    "Giáo dục",
    "Thời trang",
    "Du lịch",
]

DURATION_GROUPS = ["<15s", "15-30s", "30-60s", ">60s"]

COUNT_COLUMNS = ["views", "likes", "comments", "shares", "saves"]

RATE_COLUMNS = [
    "like_rate",
    "comment_rate",
    "share_rate",
    "save_rate",
    "weighted_engagement_rate",
    "completion_rate",
]

# Không đưa views / weighted_engagement_rate vào X để tránh rò rỉ nhãn (BR-04).
NUMERIC_FEATURES = [
    "duration_sec",
    "author_followers",
    "hashtag_count",
    "avg_watch_time",
    "completion_rate",
    "share_rate",
    "save_rate",
    "comment_rate",
    "post_hour",
    "day_of_week",
    "is_weekend",
    "music_is_trending",
]
CATEGORICAL_FEATURES = ["category", "duration_group"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def ensure_dirs() -> None:
    for directory in (DATA_RAW_DIR, DATA_CURATED_DIR, FIGURES_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def enable_utf8_console() -> None:
    """Tránh UnicodeEncodeError khi in tiếng Việt trên console Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def save_json(payload: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def duration_group_array(duration_sec: np.ndarray) -> np.ndarray:
    d = np.asarray(duration_sec, dtype=np.float64)
    return np.select(
        [d < 15, d < 30, d <= 60],
        ["<15s", "15-30s", "30-60s"],
        default=">60s",
    )


def duration_group_of(duration_sec: float) -> str:
    if duration_sec < 15:
        return "<15s"
    if duration_sec < 30:
        return "15-30s"
    if duration_sec <= 60:
        return "30-60s"
    return ">60s"


def format_p_value(p: float) -> str:
    """Định dạng p-value kiểu Việt Nam: dấu phẩy thập phân."""
    if p < 0.001:
        return "<0,001"
    return f"{p:.3f}".replace(".", ",")
