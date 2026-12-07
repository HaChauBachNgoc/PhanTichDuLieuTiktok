"""Làm sạch dữ liệu thô và tạo đặc trưng dùng chung cho pipeline lẫn giao diện."""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    COUNT_COLUMNS,
    DURATION_GROUPS,
    RATE_COLUMNS,
    VIRAL_ENGAGEMENT_QUANTILE,
    VIRAL_RULE,
    VIRAL_VIEWS_QUANTILE,
    duration_group_array,
)

FILL_ZERO_COLUMNS = ["likes", "comments", "shares", "saves", "hashtag_count", "music_is_trending"]

RAW_NUMERIC_COLUMNS = [
    "author_followers",
    "duration_sec",
    "music_is_trending",
    "hashtag_count",
    "avg_watch_time",
    "views",
    "likes",
    "comments",
    "shares",
    "saves",
]


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    names: list[str] = []
    for col in df.columns:
        key = re.sub(r"[^0-9a-z]+", "_", str(col).strip().lower()).strip("_")
        key = key or "unnamed"
        if key in seen:
            seen[key] += 1
            key = f"{key}_{seen[key]}"
        else:
            seen[key] = 0
        names.append(key)
    df = df.copy()
    df.columns = names
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["video_id"] = df["video_id"].astype("string")

    create_time = pd.to_datetime(df["create_time"], errors="coerce")
    if isinstance(create_time.dtype, pd.DatetimeTZDtype):
        create_time = create_time.dt.tz_convert(None)
    df["create_time"] = create_time

    for col in RAW_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["video_id", "create_time", "duration_sec", "views", "likes", "comments", "shares", "saves"]:
        if col in df.columns and df[col].isna().all():
            raise ValueError(f"cột bắt buộc '{col}' không có giá trị hợp lệ nào")

    return df


def read_source_bytes(file_name: str, payload: bytes) -> pd.DataFrame:
    suffix = Path(file_name).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig", low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(payload), encoding="latin-1", low_memory=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(io.BytesIO(payload))
    raise ValueError(f"định dạng '{suffix or file_name}' chưa hỗ trợ, hãy dùng .csv hoặc .parquet")


def build_curated(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Chuẩn hóa, làm sạch, tạo đặc trưng và nhãn viral; trả về (dữ liệu, tóm tắt)."""
    df = df.copy()
    n_input = len(df)

    df["video_id"] = df["video_id"].astype("string").str.strip()
    duplicated = df["video_id"].duplicated(keep="first")
    n_dup = int(duplicated.sum())
    df = df.loc[~duplicated].copy()

    invalid = (
        df["video_id"].isna()
        | df["video_id"].fillna("").eq("")
        | df["views"].isna()
        | (df["views"] <= 0)
        | df["duration_sec"].isna()
        | (df["duration_sec"] <= 0)
        | df["create_time"].isna()
    ).fillna(False)
    n_invalid = int(invalid.sum())
    df = df.loc[~invalid].copy()
    if df.empty:
        raise ValueError(
            "sau khi làm sạch không còn bản ghi nào — kiểm tra lại cột video_id, create_time, views, duration_sec"
        )

    if "category" not in df.columns:
        df["category"] = "Khác"
    df["category"] = df["category"].astype("string").fillna("Khác")
    if "author_id" in df.columns:
        df["author_id"] = df["author_id"].astype("string").fillna("unknown")
    if "author_followers" not in df.columns:
        df["author_followers"] = np.nan
    if "avg_watch_time" not in df.columns:
        df["avg_watch_time"] = np.nan

    missing_filled: dict[str, int] = {}
    for col in FILL_ZERO_COLUMNS:
        if col not in df.columns:
            df[col] = 0
        missing_filled[col] = int(df[col].isna().sum())
        df[col] = df[col].fillna(0)

    missing_filled["author_followers"] = int(df["author_followers"].isna().sum())
    df["author_followers"] = df["author_followers"].fillna(
        df["author_followers"].median()
    ).fillna(0)

    duration_group = pd.Series(
        duration_group_array(df["duration_sec"]),
        index=df.index,
        name="duration_group",
    )
    missing_filled["avg_watch_time"] = int(df["avg_watch_time"].isna().sum())
    group_median = df["avg_watch_time"].groupby(duration_group).transform("median")
    df["avg_watch_time"] = df["avg_watch_time"].fillna(group_median)
    df["avg_watch_time"] = df["avg_watch_time"].fillna(df["avg_watch_time"].median()).fillna(0.0)

    df["duration_sec"] = df["duration_sec"].round().clip(lower=1).astype("int32")
    for col in COUNT_COLUMNS:
        df[col] = df[col].clip(lower=0).round().astype("int64")
    df["author_followers"] = df["author_followers"].clip(lower=0).round().astype("int64")
    df["hashtag_count"] = df["hashtag_count"].clip(lower=0).round().astype("int32")
    df["music_is_trending"] = (df["music_is_trending"] > 0).astype("uint8")
    df["avg_watch_time"] = df["avg_watch_time"].clip(lower=0).astype("float64")

    winsor_bounds: dict[str, dict[str, float]] = {}
    for col in COUNT_COLUMNS:
        low, high = df[col].quantile([0.01, 0.99])
        winsor_bounds[col] = {"p01": float(low), "p99": float(high)}
        df[col] = df[col].clip(low, high).round().astype("int64")

    views = df["views"].astype("float64")
    df["like_rate"] = df["likes"] / views
    df["comment_rate"] = df["comments"] / views
    df["share_rate"] = df["shares"] / views
    df["save_rate"] = df["saves"] / views
    df["weighted_engagement_rate"] = (
        df["likes"] + 2.0 * df["comments"] + 3.0 * df["shares"] + 2.5 * df["saves"]
    ) / views
    df["completion_rate"] = (df["avg_watch_time"] / df["duration_sec"]).clip(0.0, 1.5)

    for col in RATE_COLUMNS:
        high = float(df[col].quantile(0.995))
        df[col] = df[col].clip(0.0, high)
    df["completion_rate"] = df["completion_rate"].clip(0.0, 1.5)

    df["post_hour"] = df["create_time"].dt.hour.astype("int8")
    df["day_of_week"] = df["create_time"].dt.dayofweek.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("uint8")
    df["duration_group"] = pd.Categorical(
        duration_group_array(df["duration_sec"]),
        categories=DURATION_GROUPS,
        ordered=True,
    )
    df["category"] = df["category"].astype("category")

    views_threshold = float(df["views"].quantile(VIRAL_VIEWS_QUANTILE))
    engagement_threshold = float(
        df["weighted_engagement_rate"].quantile(VIRAL_ENGAGEMENT_QUANTILE)
    )
    views_high = df["views"] >= views_threshold
    engagement_high = df["weighted_engagement_rate"] > engagement_threshold
    if VIRAL_RULE == "or":
        is_viral = views_high | engagement_high
    else:
        is_viral = views_high & engagement_high
    df["is_viral"] = is_viral.astype("uint8")

    df["create_time"] = df["create_time"].astype("datetime64[ms]")

    summary = {
        "input_rows": n_input,
        "output_rows": int(len(df)),
        "duplicates_removed": n_dup,
        "invalid_removed": n_invalid,
        "missing_filled": missing_filled,
        "winsor_bounds_counts": winsor_bounds,
        "viral_definition": {
            "views_quantile": VIRAL_VIEWS_QUANTILE,
            "views_threshold": int(views_threshold),
            "engagement_quantile": VIRAL_ENGAGEMENT_QUANTILE,
            "engagement_threshold": round(engagement_threshold, 6),
            "combine": VIRAL_RULE,
        },
        "viral_rate": round(float(df["is_viral"].mean()), 4),
        "category_counts": {str(k): int(v) for k, v in df["category"].value_counts().items()},
        "duration_group_counts": {
            str(k): int(v) for k, v in df["duration_group"].value_counts().sort_index().items()
        },
    }
    return df, summary
