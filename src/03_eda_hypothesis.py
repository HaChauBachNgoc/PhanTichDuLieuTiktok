"""Bước 3 — Phân tích khám phá, vẽ biểu đồ tĩnh và kiểm định giả thuyết H1–H4."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CURATED_PATH,
    FIGURES_DIR,
    HYPOTHESIS_PATH,
    RANDOM_STATE,
    enable_utf8_console,
    ensure_dirs,
    save_json,
)
from hypotheses import run_hypothesis_tests  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)


def plot_view_distribution(df: pd.DataFrame) -> Path:
    path = FIGURES_DIR / "view_distribution.png"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    views = df["views"].clip(lower=1)
    bins = np.linspace(np.log10(views.min()), np.log10(views.max()), 60)
    non_viral = np.log10(df.loc[df["is_viral"] == 0, "views"].clip(lower=1))
    viral = np.log10(df.loc[df["is_viral"] == 1, "views"].clip(lower=1))
    ax.hist(non_viral, bins=bins, density=True, alpha=0.65, color="#94a3b8", label=f"Không viral (n={len(non_viral):,})")
    ax.hist(viral, bins=bins, density=True, alpha=0.75, color="#ef4444", label=f"Viral (n={len(viral):,})")
    ax.set_xlabel("log10(lượt xem)")
    ax.set_ylabel("Mật độ")
    ax.set_title("Phân phối lượt xem theo nhãn viral")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    path = FIGURES_DIR / "correlation_heatmap.png"
    corr_frame = pd.DataFrame(
        {
            "log_views": np.log10(df["views"].clip(lower=1)),
            "log_likes": np.log10(df["likes"].clip(lower=1)),
            "log_shares": np.log10(df["shares"].clip(lower=1)),
            "duration_sec": df["duration_sec"],
            "followers_log10": np.log10(df["author_followers"].clip(lower=1)),
            "hashtag_count": df["hashtag_count"],
            "share_rate": df["share_rate"],
            "save_rate": df["save_rate"],
            "comment_rate": df["comment_rate"],
            "completion_rate": df["completion_rate"],
            "weighted_engagement": df["weighted_engagement_rate"],
            "is_viral": df["is_viral"],
        }
    )
    if len(corr_frame) > 100_000:
        corr_frame = corr_frame.sample(100_000, random_state=RANDOM_STATE)
    corr = corr_frame.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5, color="#111827")
    ax.grid(False)
    ax.set_title("Ma trận tương quan Spearman giữa các đặc trưng")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_virality_drivers(df: pd.DataFrame) -> Path:
    path = FIGURES_DIR / "virality_drivers.png"
    metrics = [
        ("share_rate", "Tỷ lệ chia sẻ"),
        ("save_rate", "Tỷ lệ lưu"),
        ("comment_rate", "Tỷ lệ bình luận"),
        ("completion_rate", "Tỷ lệ xem hết"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.8))
    for ax, (column, title) in zip(axes, metrics):
        groups = [
            df.loc[df["is_viral"] == 0, column].to_numpy(),
            df.loc[df["is_viral"] == 1, column].to_numpy(),
        ]
        box = ax.boxplot(groups, patch_artist=True, showfliers=False, widths=0.55)
        for patch, color in zip(box["boxes"], ["#94a3b8", "#ef4444"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median in box["medians"]:
            median.set_color("#111827")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Không viral", "Viral"])
        ax.set_title(title)
        ax.set_ylabel("Giá trị tỷ lệ")
    fig.suptitle("Các chỉ số tương tác theo nhãn viral", fontsize=13)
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

    for plotter in (plot_view_distribution, plot_correlation_heatmap, plot_virality_drivers):
        path = plotter(df)
        print(f"Đã lưu biểu đồ: {path.name}")

    results = run_hypothesis_tests(df)
    save_json(results, HYPOTHESIS_PATH)

    print("\nKết quả kiểm định giả thuyết (alpha = 0.05):")
    for hypothesis in results["hypotheses"]:
        print(f"  {hypothesis['code']}: p = {hypothesis['p_display']:<8} → {hypothesis['conclusion']}")
    print(f"\nĐã ghi {HYPOTHESIS_PATH.relative_to(CURATED_PATH.parents[2])} "
          f"trong {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
