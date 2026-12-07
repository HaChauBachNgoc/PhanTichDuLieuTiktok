"""Bước 2 — Làm sạch, xử lý ngoại lai, tạo đặc trưng và nhãn viral."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CURATED_PATH,
    ETL_SUMMARY_PATH,
    RAW_PATH,
    ROOT,
    enable_utf8_console,
    ensure_dirs,
    save_json,
)
from etl_core import build_curated  # noqa: E402


def main() -> None:
    enable_utf8_console()
    ensure_dirs()
    started = time.perf_counter()

    if not RAW_PATH.exists():
        raise SystemExit("LỖI: chưa có data/raw/tiktok_raw.parquet. Chạy src/01_ingest_data.py trước.")

    raw = pd.read_parquet(RAW_PATH)
    try:
        df, core = build_curated(raw)
    except ValueError as exc:
        raise SystemExit(f"LỖI: {exc}")

    df.to_parquet(CURATED_PATH, index=False)

    elapsed = time.perf_counter() - started
    summary = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        **core,
        "runtime_seconds": round(elapsed, 2),
        "output": str(CURATED_PATH.relative_to(ROOT)),
    }
    save_json(summary, ETL_SUMMARY_PATH)

    viral = core["viral_definition"]
    print(
        f"Đầu vào {core['input_rows']:,} dòng → đầu ra {core['output_rows']:,} dòng "
        f"(trùng: {core['duplicates_removed']:,}, không hợp lệ: {core['invalid_removed']:,})"
    )
    print(
        f"Nhãn viral: views ≥ {viral['views_threshold']:,.0f} "
        f"{'VÀ' if viral['combine'] == 'and' else 'HOẶC'} engagement > {viral['engagement_threshold']:.4f} "
        f"→ {core['viral_rate']:.2%}"
    )
    print(f"Đã ghi {CURATED_PATH.relative_to(ROOT)} trong {elapsed:.2f}s")


if __name__ == "__main__":
    main()
