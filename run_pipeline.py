"""Chạy toàn bộ pipeline: nạp dữ liệu → ETL → EDA/kiểm định → huấn luyện."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def _enable_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def run_step(title: str, script: str, extra: list[str] | None = None) -> None:
    print(f"\n=== {title} ===", flush=True)
    command = [sys.executable, "-u", str(SRC / script), *(extra or [])]
    started = time.perf_counter()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    subprocess.run(command, check=True, cwd=ROOT, env=env)
    print(f"--- {title}: xong sau {time.perf_counter() - started:.1f}s", flush=True)


def main() -> None:
    _enable_utf8_console()
    parser = argparse.ArgumentParser(description="Chạy pipeline phân tích lan truyền TikTok")
    parser.add_argument("--rows", type=int, default=None, help="Số dòng dữ liệu giả lập (mặc định 200.000)")
    parser.add_argument("--input", type=str, default=None, help="File CSV/Parquet nguồn thay cho dữ liệu giả lập")
    args = parser.parse_args()

    ingest_args: list[str] = []
    if args.input:
        ingest_args += ["--input", args.input]
    if args.rows:
        ingest_args += ["--rows", str(args.rows)]

    started = time.perf_counter()
    run_step("Bước 1 — Nạp dữ liệu", "01_ingest_data.py", ingest_args)
    run_step("Bước 2 — ETL & đặc trưng", "02_etl_features.py")
    run_step("Bước 3 — EDA & kiểm định H1–H4", "03_eda_hypothesis.py")
    run_step("Bước 4 — Huấn luyện & đánh giá", "04_train_evaluate.py")

    print(f"\nHoàn tất sau {time.perf_counter() - started:.1f}s.")
    print("Chạy giao diện: python -m streamlit run app.py", flush=True)


if __name__ == "__main__":
    main()
