"""Giao diện Streamlit: tải dữ liệu, bộ lọc, KPI, khám phá, đánh giá mô hình và mô phỏng."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (PROJECT_ROOT, SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CURATED_PATH,
    DURATION_GROUPS,
    FEATURE_COLUMNS,
    HYPOTHESIS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    REQUIRED_COLUMNS,
    duration_group_of,
    load_json,
)
from etl_core import (  # noqa: E402
    build_curated,
    coerce_types,
    normalize_column_names,
    read_source_bytes,
)
from hypotheses import run_hypothesis_tests  # noqa: E402
from modeling import MIN_ROWS, train_and_evaluate  # noqa: E402

SOURCE_SAMPLE = "Dữ liệu mẫu (pipeline)"
SOURCE_UPLOAD = "Tải file lên"

st.set_page_config(
    page_title="Phân tích Lan truyền Nội dung TikTok",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_dataset(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_json_cached(path: str, mtime: float) -> dict:
    return load_json(Path(path))


@st.cache_resource(show_spinner=False)
def load_model(path: str, mtime: float):
    return joblib.load(path)


@st.cache_data(show_spinner="Đang làm sạch dữ liệu và tạo đặc trưng...")
def prepare_uploaded_dataset(file_bytes: bytes, file_name: str):
    raw = read_source_bytes(file_name, file_bytes)
    raw = normalize_column_names(raw)

    missing = [col for col in REQUIRED_COLUMNS if col not in raw.columns]
    if missing:
        raise ValueError("file thiếu cột bắt buộc: " + ", ".join(missing))

    raw = coerce_types(raw)
    df, summary = build_curated(raw)

    hypotheses_payload = None
    if len(df) >= 30 and df["is_viral"].nunique() == 2:
        try:
            hypotheses_payload = run_hypothesis_tests(df)
        except Exception:  # dữ liệu quá nhỏ có thể làm một số kiểm định lỗi
            hypotheses_payload = None
    return df, summary, hypotheses_payload


def ensure_upload_model(df: pd.DataFrame, dataset_id: str):
    state = st.session_state
    if state.get("upload_dataset_id") != dataset_id:
        state["upload_dataset_id"] = dataset_id
        state.pop("upload_model", None)
        state.pop("upload_model_error", None)
    if "upload_model" in state or "upload_model_error" in state:
        return state.get("upload_model"), state.get("upload_model_error")
    with st.spinner("Đang huấn luyện mô hình trên dữ liệu tải lên..."):
        try:
            state["upload_model"] = train_and_evaluate(df)
        except Exception as exc:
            state["upload_model_error"] = str(exc)
    return state.get("upload_model"), state.get("upload_model_error")


def build_upload_metrics(result: dict | None, summary: dict) -> dict | None:
    if result is None:
        return None
    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "random_state": result["random_state"],
        "decision_threshold": result["decision_threshold"],
        "dataset": result["dataset"],
        "viral_definition": summary["viral_definition"],
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "excluded": ["views", "weighted_engagement_rate"],
        },
        "models": result["models"],
        "best_model": result["best_model"],
        "feature_importance": result["feature_importance"],
    }


def sample_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "video_id": "7000000000000000001",
                "author_id": "u000123",
                "author_followers": 45_000,
                "create_time": "2026-11-01 19:30:00",
                "category": "Giải trí",
                "duration_sec": 21,
                "music_is_trending": 1,
                "hashtag_count": 4,
                "avg_watch_time": 14.5,
                "views": 82_000,
                "likes": 6_500,
                "comments": 310,
                "shares": 540,
                "saves": 260,
            },
            {
                "video_id": "7000000000000000002",
                "author_id": "u000456",
                "author_followers": 8_200,
                "create_time": "2026-11-02 12:10:00",
                "category": "Ẩm thực",
                "duration_sec": 45,
                "music_is_trending": 0,
                "hashtag_count": 2,
                "avg_watch_time": 19.0,
                "views": 15_400,
                "likes": 890,
                "comments": 42,
                "shares": 35,
                "saves": 58,
            },
        ]
    )


def fmt_int(value: float) -> str:
    return f"{int(value):,}".replace(",", ".")


def fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%".replace(".", ",")


def fmt_decimal(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def fmt_probability(value: float) -> str:
    if value < 0.001:
        return "<0,1%"
    if value < 0.10:
        return f"{value * 100:.2f}%".replace(".", ",")
    return f"{value * 100:.1f}%".replace(".", ",")


def style_tables(model_table: pd.DataFrame):
    def highlight(row: pd.Series) -> list[str]:
        if "· chọn" in str(row["Mô hình"]):
            return ["background-color: #fef3c7; font-weight: 600"] * len(row)
        return [""] * len(row)

    return model_table.style.apply(highlight, axis=1)


def render_kpis(frame: pd.DataFrame) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Số video", fmt_int(len(frame)))
    col2.metric("Tỷ lệ viral", fmt_pct(frame["is_viral"].mean()))
    col3.metric("Trung vị lượt xem", fmt_int(frame["views"].median()))
    col4.metric("Completion TB", fmt_pct(frame["completion_rate"].mean()))


def bar_chart(
    data: pd.DataFrame,
    x: str,
    title: str,
    x_title: str,
    tick_integer: bool = False,
) -> None:
    figure = px.bar(
        data,
        x=x,
        y="viral_rate",
        color="viral_rate",
        color_continuous_scale="Reds",
        text_auto=".1%",
        hover_data={"videos": ":,.0f"},
        labels={"viral_rate": "Tỷ lệ viral", x: x_title, "videos": "Số video"},
        title=title,
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        coloraxis_showscale=False,
        yaxis_tickformat=".0%",
        yaxis_range=[0, min(1.0, float(data["viral_rate"].max()) * 1.25 + 0.01)],
        margin=dict(t=60, b=10, l=10, r=10),
    )
    if tick_integer:
        figure.update_xaxes(dtick=1)
    st.plotly_chart(figure, width="stretch")


def render_upload_landing() -> None:
    with st.expander("Định dạng file yêu cầu", expanded=True):
        st.markdown(
            "- **Cột bắt buộc:** `" + "`, `".join(REQUIRED_COLUMNS) + "`\n"
            "- **Cột tùy chọn:** `author_id`, `author_followers`, `category`, "
            "`music_is_trending`, `hashtag_count`, `avg_watch_time`\n"
            "- `create_time` dạng `YYYY-MM-DD HH:MM:SS`; mỗi dòng là một video.\n"
            "- Không cần cột `is_viral`: nhãn viral được tính tự động từ phân phối "
            "lượt xem và tỷ lệ tương tác của chính file.\n"
            "- Hỗ trợ `.csv` (UTF-8) và `.parquet`, dung lượng tối đa 200 MB."
        )
        st.caption("Xem trước file mẫu (2 dòng):")
        st.dataframe(sample_template(), hide_index=True, width="stretch")


def main() -> None:
    st.title("Phân tích Lan truyền Nội dung TikTok")
    st.caption("Đánh giá yếu tố lan truyền và dự đoán khả năng viral từ dữ liệu video")

    with st.sidebar:
        st.header("Nguồn dữ liệu")
        source = st.radio(
            "Chọn nguồn dữ liệu",
            [SOURCE_SAMPLE, SOURCE_UPLOAD],
            label_visibility="collapsed",
        )

    df = None
    summary = None
    hypotheses_payload = None
    metrics_payload = None
    model = None
    model_error = None
    dataset_id = None
    dataset_label = ""

    if source == SOURCE_SAMPLE:
        if not CURATED_PATH.exists():
            st.error("Chưa tìm thấy dữ liệu chuẩn `data/curated/fact_tiktok_videos.parquet`.")
            st.info(
                "Hãy chạy pipeline trước:\n\n"
                "```bash\npython run_pipeline.py\n```\n\n"
                "hoặc chọn **Tải file lên** để phân tích dữ liệu của bạn."
            )
            st.stop()

        df = load_dataset(str(CURATED_PATH), CURATED_PATH.stat().st_mtime)
        dataset_label = "dữ liệu mẫu từ pipeline"
        if METRICS_PATH.exists():
            metrics_payload = load_json_cached(str(METRICS_PATH), METRICS_PATH.stat().st_mtime)
        if HYPOTHESIS_PATH.exists():
            hypotheses_payload = load_json_cached(
                str(HYPOTHESIS_PATH), HYPOTHESIS_PATH.stat().st_mtime
            )
        if MODEL_PATH.exists():
            model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

    else:
        st.subheader("Tải dữ liệu của bạn")
        header_col, download_col = st.columns([3, 1])
        with header_col:
            st.caption(
                "Chọn file CSV/Parquet chứa dữ liệu video TikTok. "
                "Kết quả KPI, biểu đồ, kiểm định giả thuyết và mô hình sẽ được tính lại trên file này."
            )
        with download_col:
            st.download_button(
                "Tải file mẫu (CSV)",
                sample_template().to_csv(index=False).encode("utf-8-sig"),
                "mau_du_lieu_tiktok.csv",
                "text/csv",
                width="stretch",
            )

        uploaded = st.file_uploader(
            "Chọn file dữ liệu",
            type=["csv", "parquet", "pq"],
            help="Cột bắt buộc: " + ", ".join(REQUIRED_COLUMNS),
        )

        if uploaded is None:
            render_upload_landing()
            st.stop()

        file_bytes = uploaded.getvalue()
        dataset_id = hashlib.sha1(file_bytes).hexdigest()
        try:
            df, summary, hypotheses_payload = prepare_uploaded_dataset(file_bytes, uploaded.name)
        except ValueError as exc:
            st.error(f"Không đọc được file: {exc}")
            st.stop()
        except Exception as exc:
            st.error(f"Lỗi khi xử lý file: {exc}")
            st.stop()

        dataset_label = f"file {uploaded.name}"
        st.success(f"Đã nạp **{fmt_int(len(df))}** video hợp lệ từ `{uploaded.name}`.")

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Dòng đọc vào", fmt_int(summary["input_rows"]))
        q2.metric("Video hợp lệ", fmt_int(summary["output_rows"]))
        q3.metric("Trùng lặp đã bỏ", fmt_int(summary["duplicates_removed"]))
        q4.metric("Không hợp lệ đã bỏ", fmt_int(summary["invalid_removed"]))

        with st.expander("Chi tiết làm sạch và ngưỡng viral"):
            filled = summary["missing_filled"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Cột": column, "Giá trị thiếu đã điền": count}
                        for column, count in filled.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            definition = summary["viral_definition"]
            st.markdown(
                f"- Ngưỡng lượt xem (P{int(definition['views_quantile'] * 100)}): "
                f"**{fmt_int(definition['views_threshold'])}**\n"
                f"- Ngưỡng weighted engagement (trung vị): "
                f"**{fmt_decimal(definition['engagement_threshold'], 4)}**\n"
                f"- Cách kết hợp: **{definition['combine'].upper()}**\n"
                f"- Tỷ lệ viral của file: **{fmt_pct(summary['viral_rate'])}**"
            )

        if len(df) < 30:
            st.warning(
                "Dữ liệu hợp lệ dưới 30 video nên biểu đồ và kiểm định chỉ mang tính minh họa."
            )

    df = df.copy()
    df["category"] = df["category"].astype(str)
    df["duration_group"] = df["duration_group"].astype(str)

    with st.sidebar:
        st.divider()
        st.header("Bộ lọc")
        st.caption(f"Nguồn: {dataset_label}")
        all_categories = sorted(df["category"].unique())
        selected_categories = st.multiselect(
            "Chủ đề", all_categories, default=all_categories
        )
        selected_groups = st.multiselect(
            "Nhóm thời lượng", DURATION_GROUPS, default=DURATION_GROUPS
        )
        only_trending = st.checkbox("Chỉ nhạc đang trending", value=False)
        min_views = st.number_input(
            "Lượt xem tối thiểu",
            min_value=0,
            max_value=int(df["views"].max()),
            value=0,
            step=1000,
        )
        st.caption(f"Tổng dữ liệu: {fmt_int(len(df))} video")

    mask = (
        df["category"].isin(selected_categories)
        & df["duration_group"].isin(selected_groups)
        & (df["views"] >= min_views)
    )
    if only_trending:
        mask &= df["music_is_trending"] == 1
    filtered = df.loc[mask]

    if filtered.empty:
        st.warning("Không có video nào khớp bộ lọc. Hãy nới điều kiện lọc ở thanh bên.")
        st.stop()

    render_kpis(filtered)

    if source == SOURCE_UPLOAD:
        model_result, model_error = ensure_upload_model(df, dataset_id)
        metrics_payload = build_upload_metrics(model_result, summary)
        model = model_result["best_pipeline"] if model_result else None

    tab_explore, tab_model, tab_sim = st.tabs(
        ["Khám phá dữ liệu", "Đánh giá mô hình", "Mô phỏng dự đoán"]
    )

    with tab_explore:
        left, right = st.columns(2)

        category_stats = (
            filtered.groupby("category")
            .agg(viral_rate=("is_viral", "mean"), videos=("is_viral", "size"))
            .reset_index()
            .sort_values("viral_rate", ascending=False)
        )
        with left:
            bar_chart(
                category_stats,
                x="category",
                title="Tỷ lệ viral theo chủ đề",
                x_title="Chủ đề",
            )

        duration_stats = (
            filtered.groupby("duration_group")
            .agg(viral_rate=("is_viral", "mean"), videos=("is_viral", "size"))
            .reindex(DURATION_GROUPS)
            .dropna(subset=["viral_rate"])
            .reset_index()
        )
        with right:
            bar_chart(
                duration_stats,
                x="duration_group",
                title="Tỷ lệ viral theo nhóm thời lượng",
                x_title="Nhóm thời lượng",
            )

        hour_stats = (
            filtered.groupby("post_hour")
            .agg(viral_rate=("is_viral", "mean"), videos=("is_viral", "size"))
            .reset_index()
        )
        bar_chart(
            hour_stats,
            x="post_hour",
            title="Tỷ lệ viral theo giờ đăng",
            x_title="Giờ đăng",
            tick_integer=True,
        )
        st.caption(
            "Đồ thị phản ánh dữ liệu sau khi lọc. Tương quan không đồng nghĩa với nhân quả."
        )

    with tab_model:
        if metrics_payload is None:
            if source == SOURCE_UPLOAD:
                if model_error:
                    st.warning(f"Không huấn luyện được mô hình trên dữ liệu này: {model_error}.")
                else:
                    st.info(
                        f"Cần ít nhất {MIN_ROWS} video hợp lệ với đủ hai lớp viral/không viral "
                        "để huấn luyện mô hình."
                    )
            else:
                st.info(
                    "Chưa có kết quả huấn luyện. Chạy `python src/04_train_evaluate.py` "
                    "hoặc `python run_pipeline.py` để tạo `outputs/models/metrics.json`."
                )
        else:
            st.subheader("So sánh mô hình")
            model_table = pd.DataFrame(
                [
                    {
                        "Mô hình": f"{model['name']}" + (" · chọn" if model["selected"] else ""),
                        "ROC-AUC": fmt_decimal(model["roc_auc"]),
                        "F1": fmt_decimal(model["f1"]),
                        "Precision": fmt_decimal(model["precision"]),
                        "Recall": fmt_decimal(model["recall"]),
                    }
                    for model in metrics_payload["models"]
                ]
            )
            st.dataframe(
                style_tables(model_table),
                hide_index=True,
                width="stretch",
            )
            dataset = metrics_payload["dataset"]
            context = " · huấn luyện trên file tải lên" if source == SOURCE_UPLOAD else ""
            st.caption(
                f"Mô hình chọn: **{metrics_payload['best_model']}** · "
                f"{fmt_int(dataset['rows'])} video · "
                f"tỷ lệ dương {fmt_pct(dataset['positive_rate'])} · "
                f"train/test {fmt_int(dataset['train_rows'])}/{fmt_int(dataset['test_rows'])} · "
                f"random_state = {metrics_payload['random_state']}{context}"
            )
            if metrics_payload["models"] and max(
                m["roc_auc"] for m in metrics_payload["models"]
            ) < 0.70:
                st.warning(
                    "ROC-AUC của mô hình tốt nhất dưới 0,70. Cần giải thích trong báo cáo (MT-02)."
                )

            st.subheader("Kiểm định giả thuyết")
            if hypotheses_payload is None:
                if source == SOURCE_UPLOAD:
                    st.info(
                        "Chưa đủ dữ liệu để kiểm định (cần ít nhất 30 video và đủ hai nhóm viral/không viral)."
                    )
                else:
                    st.info(
                        "Chưa có kết quả kiểm định. Chạy `python src/03_eda_hypothesis.py` "
                        "để tạo `hypothesis_results.json`."
                    )
            else:
                hypothesis_table = pd.DataFrame(
                    [
                        {
                            "Giả thuyết": item["code"],
                            "Nội dung": item["content"],
                            "p-value": item["p_display"],
                            "Kết luận": item["conclusion"],
                        }
                        for item in hypotheses_payload["hypotheses"]
                    ]
                )
                st.dataframe(
                    hypothesis_table, hide_index=True, width="stretch"
                )
                with st.expander("Chi tiết kiểm định và diễn giải"):
                    for item in hypotheses_payload["hypotheses"]:
                        st.markdown(f"**{item['code']}** — {item['interpretation']}")
                        detail = pd.DataFrame(
                            [
                                {
                                    "Phép kiểm định": test["name"],
                                    "Thống kê": (
                                        fmt_decimal(test["statistic"])
                                        if test.get("statistic") is not None
                                        else "–"
                                    ),
                                    "p-value": (
                                        f"{test['p_value']:.2e}".replace(".", ",")
                                        if test.get("p_value") is not None
                                        else "–"
                                    ),
                                }
                                for test in item["tests"]
                            ]
                        )
                        st.dataframe(detail, hide_index=True, width="stretch")

            st.subheader("Độ quan trọng đặc trưng")
            importance = pd.DataFrame(metrics_payload["feature_importance"]).sort_values(
                "importance"
            )
            importance_figure = px.bar(
                importance,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="Blues",
                text_auto=".2f",
                labels={"importance": "Độ quan trọng (chuẩn hóa)", "feature": "Đặc trưng"},
                title=f"Độ quan trọng đặc trưng — {metrics_payload['best_model']}",
            )
            importance_figure.update_layout(
                coloraxis_showscale=False, margin=dict(t=60, b=10, l=10, r=10)
            )
            st.plotly_chart(importance_figure, width="stretch")
            excluded = ", ".join(metrics_payload["features"]["excluded"])
            st.caption(
                f"Không đưa `{excluded}` vào X để tránh rò rỉ nhãn (BR-04)."
            )

    with tab_sim:
        if model is None:
            if source == SOURCE_UPLOAD:
                reason = f": {model_error}" if model_error else "."
                st.warning(f"Chưa có mô hình cho dữ liệu tải lên{reason}")
            else:
                st.info(
                    "Chưa có file mô hình `outputs/models/viral_predictor.pkl`. "
                    "Chạy `python src/04_train_evaluate.py` hoặc `python run_pipeline.py` trước."
                )
        else:
            st.subheader("Thông số video dự kiến")
            categories = sorted(df["category"].unique()) or ["Khác"]

            row1 = st.columns(3)
            category = row1[0].selectbox("Chủ đề", categories)
            duration = row1[1].slider("Thời lượng (giây)", 5, 180, 20)
            followers = row1[2].number_input(
                "Số người theo dõi", min_value=0, value=50_000, step=1_000
            )

            row2 = st.columns(3)
            hashtags = row2[0].number_input("Số hashtag", min_value=0, max_value=30, value=3, step=1)
            watch_time = row2[1].number_input(
                "Thời gian xem TB (giây)", min_value=0.0, value=12.0, step=0.5
            )
            share_pct = row2[2].number_input(
                "Tỷ lệ chia sẻ (%)", min_value=0.0, max_value=100.0, value=1.0, step=0.1
            )

            row3 = st.columns(2)
            trending = row3[0].checkbox("Dùng nhạc trending", value=True)
            weekend = row3[1].checkbox("Đăng cuối tuần", value=False)
            post_hour = st.slider("Giờ đăng", 0, 23, 19)

            with st.expander("Tham số nâng cao (tỷ lệ lưu / bình luận)"):
                save_pct = st.number_input(
                    "Tỷ lệ lưu (%)", min_value=0.0, max_value=100.0, value=0.6, step=0.1
                )
                comment_pct = st.number_input(
                    "Tỷ lệ bình luận (%)", min_value=0.0, max_value=100.0, value=0.15, step=0.05
                )

            duration_value = float(duration)
            watch_effective = min(float(watch_time), duration_value * 1.5)
            if float(watch_time) > duration_value * 1.5:
                st.caption(
                    f"Thời gian xem được giới hạn còn {fmt_decimal(watch_effective, 1)} giây "
                    f"(tối đa 1,5× thời lượng)."
                )
            completion_rate = float(
                np.clip(watch_effective / duration_value, 0.0, 1.5)
            )

            input_row = pd.DataFrame(
                [
                    {
                        "duration_sec": duration_value,
                        "author_followers": float(followers),
                        "hashtag_count": float(hashtags),
                        "avg_watch_time": watch_effective,
                        "completion_rate": completion_rate,
                        "share_rate": share_pct / 100.0,
                        "save_rate": save_pct / 100.0,
                        "comment_rate": comment_pct / 100.0,
                        "post_hour": float(post_hour),
                        "day_of_week": 5.0 if weekend else 3.0,
                        "is_weekend": 1.0 if weekend else 0.0,
                        "music_is_trending": 1.0 if trending else 0.0,
                        "category": category,
                        "duration_group": duration_group_of(duration_value),
                    }
                ]
            )[FEATURE_COLUMNS]

            probability = float(model.predict_proba(input_row)[0, 1])

            st.divider()
            result_col, gauge_col = st.columns([1, 2])
            result_col.metric("Xác suất lan truyền dự đoán", fmt_probability(probability))
            if probability < 0.10:
                level, render = "Thấp", st.info
            elif probability < 0.35:
                level, render = "Trung bình", st.info
            elif probability < 0.70:
                level, render = "Khá cao", st.success
            else:
                level, render = "Cao", st.success
            with gauge_col:
                render(f"Mức đánh giá: **{level}**")
                st.progress(min(max(probability, 0.0), 1.0))

            st.caption(
                "Đây là ước lượng tương đối từ mô hình, không phải cam kết kết quả."
            )
            if metrics_payload:
                best = next(
                    (m for m in metrics_payload["models"] if m["selected"]),
                    metrics_payload["models"][0],
                )
                st.caption(
                    f"Tham chiếu: mô hình {best['name']} · ROC-AUC {fmt_decimal(best['roc_auc'])} "
                    f"· F1 {fmt_decimal(best['f1'])}."
                )
            if source == SOURCE_UPLOAD:
                st.caption(
                    "Mô hình được huấn luyện lại trên file bạn tải lên, "
                    "nên kết quả chỉ có ý nghĩa với phân phối dữ liệu của file đó."
                )
            st.caption(
                "Dữ liệu mô phỏng chỉ phục vụ học thuật, không thay thế kết luận trên dữ liệu thật."
            )


if __name__ == "__main__":
    main()
