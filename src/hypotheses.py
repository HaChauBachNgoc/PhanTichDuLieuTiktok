"""Kiểm định giả thuyết H1–H4 dùng chung cho pipeline và giao diện."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, DURATION_GROUPS, format_p_value


def _finite(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _mwu(x: pd.Series, y: pd.Series, name: str, extra: dict | None = None) -> dict:
    try:
        statistic, p_value = stats.mannwhitneyu(
            x.dropna().to_numpy(), y.dropna().to_numpy(), alternative="two-sided"
        )
    except ValueError:
        statistic, p_value = float("nan"), 1.0
    result = {
        "name": name,
        "method": "Mann-Whitney U",
        "statistic": _finite(statistic),
        "p_value": _finite(p_value),
    }
    if extra:
        result.update(extra)
    return result


def _kruskal(groups: list[np.ndarray], name: str) -> dict:
    arrays = [np.asarray(g, dtype=float) for g in groups if len(g) > 0]
    try:
        statistic, p_value = stats.kruskal(*arrays)
    except ValueError:
        statistic, p_value = float("nan"), 1.0
    return {
        "name": name,
        "method": "Kruskal-Wallis",
        "statistic": _finite(statistic),
        "p_value": _finite(p_value),
    }


def _chi2(frame: pd.DataFrame, col_a: str, col_b: str, name: str) -> dict:
    table = pd.crosstab(frame[col_a], frame[col_b])
    try:
        statistic, p_value, dof, _ = stats.chi2_contingency(table)
        cramers_v = float(np.sqrt(statistic / (table.values.sum() * (min(table.shape) - 1))))
    except ValueError:
        statistic, p_value, dof, cramers_v = float("nan"), 1.0, 0, float("nan")
    return {
        "name": name,
        "method": "Chi-square",
        "statistic": _finite(statistic),
        "p_value": _finite(p_value),
        "dof": int(dof),
        "cramers_v": _finite(cramers_v),
    }


def _spearman(x: pd.Series, y: pd.Series, name: str) -> dict:
    result = stats.spearmanr(x, y, nan_policy="omit")
    return {
        "name": name,
        "method": "Spearman",
        "statistic": _finite(result.statistic),
        "p_value": _finite(result.pvalue),
    }


def _conclusion(p_value: float) -> str:
    if p_value < 0.001:
        return "Bác bỏ H0 (p < 0,001)"
    if p_value < ALPHA:
        return "Bác bỏ H0"
    return "Chưa đủ bằng chứng bác bỏ H0"


def _min_p(tests: list[dict]) -> float:
    ps = [t["p_value"] for t in tests if t.get("p_value") is not None]
    return float(min(ps)) if ps else 1.0


def _duration_groups(df: pd.DataFrame) -> list[str]:
    if hasattr(df["duration_group"], "cat"):
        return [str(group) for group in df["duration_group"].cat.categories]
    return DURATION_GROUPS


def run_hypothesis_tests(df: pd.DataFrame) -> dict:
    viral = df["is_viral"] == 1
    non_viral = df["is_viral"] == 0
    log_views = np.log10(df["views"].clip(lower=1))
    groups = _duration_groups(df)

    # H1 — video viral có share & completion cao hơn
    h1_tests = [
        _mwu(
            df.loc[viral, "share_rate"],
            df.loc[non_viral, "share_rate"],
            "Mann-Whitney U: share_rate (viral vs không viral)",
            {
                "median_viral": _finite(df.loc[viral, "share_rate"].median()),
                "median_non_viral": _finite(df.loc[non_viral, "share_rate"].median()),
            },
        ),
        _mwu(
            df.loc[viral, "completion_rate"],
            df.loc[non_viral, "completion_rate"],
            "Mann-Whitney U: completion_rate (viral vs không viral)",
            {
                "median_viral": _finite(df.loc[viral, "completion_rate"].median()),
                "median_non_viral": _finite(df.loc[non_viral, "completion_rate"].median()),
            },
        ),
        _spearman(df["share_rate"], log_views, "Spearman: share_rate vs log(lượt xem)"),
    ]
    h1_p = _min_p(h1_tests)

    # H2 — thời lượng ảnh hưởng completion & viral
    completion_groups = [
        df.loc[df["duration_group"] == group, "completion_rate"].to_numpy()
        for group in groups
    ]
    h2_tests = [
        _kruskal(completion_groups, "Kruskal-Wallis: completion_rate theo nhóm thời lượng"),
        _chi2(df, "duration_group", "is_viral", "Chi-square: nhóm thời lượng × is_viral"),
        _spearman(df["duration_sec"], df["completion_rate"], "Spearman: duration_sec vs completion_rate"),
    ]
    h2_p = _min_p(h2_tests)

    # H3 — nhạc trending liên quan viral
    h3_tests = [
        _chi2(df, "music_is_trending", "is_viral", "Chi-square: music_is_trending × is_viral"),
    ]
    h3_p = _min_p(h3_tests)

    # H4 — giờ đăng / cuối tuần liên quan hiệu suất lan truyền
    hour_groups = [
        group["log_views"].to_numpy()
        for _, group in df.assign(log_views=log_views).groupby("post_hour")
    ]
    h4_tests = [
        _mwu(
            log_views[df["is_weekend"] == 1],
            log_views[df["is_weekend"] == 0],
            "Mann-Whitney U: log(lượt xem) cuối tuần vs ngày thường",
        ),
        _kruskal(hour_groups, "Kruskal-Wallis: log(lượt xem) theo giờ đăng"),
        _chi2(df, "is_weekend", "is_viral", "Chi-square: cuối tuần × is_viral"),
    ]
    h4_p = _min_p(h4_tests)

    completion_medians = {
        group: round(float(df.loc[df["duration_group"] == group, "completion_rate"].median()), 4)
        for group in groups
    }
    viral_rate_trending = {
        str(flag): round(float(df.loc[df["music_is_trending"] == flag, "is_viral"].mean()), 4)
        for flag in (0, 1)
    }

    hypotheses = [
        {
            "code": "H1",
            "content": "Video viral có tỷ lệ chia sẻ và tỷ lệ xem hết cao hơn video không viral.",
            "method": "Mann-Whitney U; Spearman",
            "p_value": h1_p,
            "p_display": format_p_value(h1_p),
            "conclusion": _conclusion(h1_p),
            "interpretation": (
                f"Trung vị share_rate: viral {df.loc[viral, 'share_rate'].median():.2%} "
                f"vs không viral {df.loc[non_viral, 'share_rate'].median():.2%}; "
                f"completion_rate: {df.loc[viral, 'completion_rate'].median():.2%} "
                f"vs {df.loc[non_viral, 'completion_rate'].median():.2%}."
            ),
            "tests": h1_tests,
        },
        {
            "code": "H2",
            "content": "Thời lượng video ảnh hưởng đến tỷ lệ xem hết và khả năng viral.",
            "method": "Kruskal-Wallis; Chi-square",
            "p_value": h2_p,
            "p_display": format_p_value(h2_p),
            "conclusion": _conclusion(h2_p),
            "interpretation": "Trung vị completion_rate theo nhóm thời lượng: "
            + ", ".join(f"{k}: {v:.2%}" for k, v in completion_medians.items())
            + ".",
            "tests": h2_tests,
        },
        {
            "code": "H3",
            "content": "Việc sử dụng nhạc đang trending liên quan đến khả năng viral.",
            "method": "Chi-square",
            "p_value": h3_p,
            "p_display": format_p_value(h3_p),
            "conclusion": _conclusion(h3_p),
            "interpretation": (
                f"Tỷ lệ viral khi dùng nhạc trending: {viral_rate_trending.get('1', 0):.2%} "
                f"vs không dùng: {viral_rate_trending.get('0', 0):.2%}."
            ),
            "tests": h3_tests,
        },
        {
            "code": "H4",
            "content": "Giờ đăng và việc đăng vào cuối tuần liên quan đến hiệu suất lan truyền.",
            "method": "Mann-Whitney U; Kruskal-Wallis",
            "p_value": h4_p,
            "p_display": format_p_value(h4_p),
            "conclusion": _conclusion(h4_p),
            "interpretation": (
                f"Trung vị lượt xem cuối tuần: {df.loc[df['is_weekend'] == 1, 'views'].median():,.0f} "
                f"vs ngày thường: {df.loc[df['is_weekend'] == 0, 'views'].median():,.0f}."
            ),
            "tests": h4_tests,
        },
    ]

    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "alpha": ALPHA,
        "sample_size": int(len(df)),
        "viral_rate": round(float(df["is_viral"].mean()), 4),
        "hypotheses": hypotheses,
    }
