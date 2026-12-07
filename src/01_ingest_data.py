"""Bước 1 — Nạp dữ liệu thô, chuẩn hóa lược đồ và ghi tầng RAW.

Nếu không truyền --input, sinh dữ liệu giả lập (mặc định 200.000 dòng).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CATEGORIES,
    DEFAULT_N_ROWS,
    INGEST_LOG_PATH,
    RANDOM_STATE,
    RAW_PATH,
    REQUIRED_COLUMNS,
    ROOT,
    enable_utf8_console,
    ensure_dirs,
    save_json,
)
from etl_core import coerce_types, normalize_column_names  # noqa: E402

DURATION_MEAN = {
    "Giải trí": 3.3,
    "Âm nhạc": 3.2,
    "Hài hước": 3.0,
    "Ẩm thực": 3.7,
    "Thể thao": 3.8,
    "Giáo dục": 4.2,
    "Thời trang": 3.3,
    "Du lịch": 3.9,
}

TRENDING_PROB = {
    "Giải trí": 0.42,
    "Âm nhạc": 0.62,
    "Hài hước": 0.45,
    "Ẩm thực": 0.25,
    "Thể thao": 0.22,
    "Giáo dục": 0.18,
    "Thời trang": 0.38,
    "Du lịch": 0.30,
}

CATEGORY_PROB = [0.18, 0.15, 0.16, 0.14, 0.10, 0.11, 0.09, 0.07]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic(n_rows: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Sinh dữ liệu giả lập có quan hệ hợp lý giữa đặc trưng và mức lan truyền."""
    rng = np.random.default_rng(seed)
    n = int(n_rows)

    category = rng.choice(CATEGORIES, size=n, p=CATEGORY_PROB)

    duration_sec = np.exp(
        np.array([DURATION_MEAN[c] for c in category]) + rng.normal(0.0, 0.45, n)
    )
    duration_sec = np.clip(np.rint(duration_sec), 5, 180).astype(np.int32)

    author_followers = np.clip(10 ** rng.normal(4.3, 1.5, n), 100, 5e7).astype(np.int64)

    music_is_trending = (
        rng.random(n) < np.array([TRENDING_PROB[c] for c in category])
    ).astype(np.uint8)

    hashtag_count = np.clip(rng.poisson(4.0, n), 0, 15).astype(np.int32)

    # "chất lượng" tiềm ẩn của video, tác động lên cả tương tác và lượt xem
    quality = rng.normal(0.0, 1.0, n)

    completion = (
        0.58
        + 0.16 * quality
        + 0.08 * music_is_trending
        - 0.0028 * (duration_sec - 30)
        + rng.normal(0.0, 0.09, n)
    )
    completion = np.clip(completion, 0.05, 1.0)
    avg_watch_time = duration_sec * completion * (1.0 + rng.normal(0.0, 0.03, n))

    like_rate = np.clip(
        0.02 + 0.30 * _sigmoid(0.9 * quality + 0.2 * music_is_trending - 1.4)
        + rng.normal(0.0, 0.01, n),
        0.001,
        1.0,
    )
    comment_rate = np.clip(
        0.0005 + 0.025 * _sigmoid(0.8 * quality - 1.8) + rng.normal(0.0, 0.0008, n),
        0.0,
        None,
    )
    share_rate = np.clip(
        0.0015 + 0.06 * _sigmoid(1.1 * quality + 0.6 * music_is_trending - 2.0)
        + rng.normal(0.0, 0.002, n),
        0.0,
        None,
    )
    save_rate = np.clip(
        0.001 + 0.05 * _sigmoid(0.9 * quality + 0.3 * (category == "Giáo dục") - 1.9)
        + rng.normal(0.0, 0.0015, n),
        0.0,
        None,
    )

    log_views = (
        5.6
        + 0.58 * np.log10(author_followers)
        + 1.15 * quality
        + 0.22 * music_is_trending
        + rng.normal(0.0, 0.5, n)
    )
    views = np.clip(np.rint(np.exp(log_views)), 1, None).astype(np.int64)

    likes = np.rint(views * like_rate).astype(np.int64)
    comments = np.rint(views * comment_rate).astype(np.int64)
    shares = np.rint(views * share_rate).astype(np.int64)
    saves = np.rint(views * save_rate).astype(np.int64)

    hours = np.arange(24)
    hour_weights = (
        0.35
        + 1.30 * np.exp(-0.5 * ((hours - 20) / 3.5) ** 2)
        + 0.50 * np.exp(-0.5 * ((hours - 12) / 2.5) ** 2)
        + 0.70 * np.exp(-0.5 * ((hours - 8) / 2.0) ** 2)
    )
    hour_weights = hour_weights / hour_weights.sum()
    post_hour = rng.choice(hours, n, p=hour_weights)
    days_offset = rng.integers(0, 365, n)
    create_time = (
        pd.Timestamp("2026-12-07")
        - pd.to_timedelta(days_offset, unit="D")
        + pd.to_timedelta(post_hour, unit="h")
        + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    )

    author_id = [f"u{i:06d}" for i in rng.integers(0, 300_000, n)]
    video_id = [
        str(v) for v in rng.integers(7_000_000_000_000_000_000, 8_000_000_000_000_000_000, n)
    ]

    df = pd.DataFrame(
        {
            "video_id": video_id,
            "author_id": author_id,
            "author_followers": author_followers,
            "create_time": create_time,
            "category": category,
            "duration_sec": duration_sec,
            "music_is_trending": music_is_trending,
            "hashtag_count": hashtag_count,
            "avg_watch_time": np.round(avg_watch_time, 2),
            "views": views,
            "likes": likes,
            "comments": comments,
            "shares": shares,
            "saves": saves,
        }
    )

    # Cài một ít giá trị thiếu để bước ETL có việc thực sự (không đụng cột bắt buộc).
    for column, ratio in (
        ("avg_watch_time", 0.004),
        ("hashtag_count", 0.003),
        ("music_is_trending", 0.003),
        ("likes", 0.002),
    ):
        df.loc[rng.random(n) < ratio, column] = np.nan

    # Thêm bản ghi trùng và không hợp lệ để minh họa bước làm sạch của ETL.
    n_dirty = min(max(10, n // 500), n)
    duplicates = df.sample(n=n_dirty, random_state=seed)
    invalid = df.sample(n=n_dirty, random_state=seed + 1).copy()
    invalid["video_id"] = [f"invalid_{i:06d}" for i in range(n_dirty)]
    invalid["views"] = 0
    invalid["duration_sec"] = 0
    invalid["create_time"] = pd.NaT
    df = pd.concat([df, duplicates, invalid], ignore_index=True)

    return df


def read_source(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise SystemExit(f"LỖI: định dạng '{suffix}' chưa hỗ trợ. Dùng .csv hoặc .parquet.")


def main() -> None:
    enable_utf8_console()
    parser = argparse.ArgumentParser(description="Bước 1: nạp dữ liệu thô TikTok")
    parser.add_argument("--input", type=str, default=None, help="Đường dẫn CSV/Parquet nguồn (bỏ trống để sinh dữ liệu giả lập)")
    parser.add_argument("--rows", type=int, default=DEFAULT_N_ROWS, help="Số dòng dữ liệu giả lập (mặc định 200.000)")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    ensure_dirs()
    started = time.perf_counter()

    if args.input:
        source = Path(args.input).expanduser().resolve()
        if not source.exists():
            raise SystemExit(f"LỖI: không tìm thấy file nguồn '{source}'.")
        df = read_source(source)
        source_label = str(source)
    else:
        df = generate_synthetic(args.rows, args.seed)
        source_label = f"generated:{args.rows} dòng, seed={args.seed}"

    df = normalize_column_names(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(
            "LỖI: file nguồn thiếu cột bắt buộc: " + ", ".join(missing)
        )

    try:
        df = coerce_types(df)
    except ValueError as exc:
        raise SystemExit(f"LỖI: {exc}. Kiểm tra lại file nguồn.")
    df.to_parquet(RAW_PATH, index=False)

    elapsed = time.perf_counter() - started
    size_mb = RAW_PATH.stat().st_size / (1024 * 1024)
    log = {
        "source": source_label,
        "output": str(RAW_PATH.relative_to(ROOT)),
        "rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "null_create_time": int(df["create_time"].isna().sum()),
        "file_size_mb": round(size_mb, 2),
        "runtime_seconds": round(elapsed, 2),
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    save_json(log, INGEST_LOG_PATH)

    print(f"Nguồn: {source_label}")
    print(f"Đã ghi {len(df):,} dòng × {df.shape[1]} cột -> {RAW_PATH.relative_to(ROOT)}")
    print(f"Dung lượng: {size_mb:.2f} MB · thời gian: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
