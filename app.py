import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---------------------------------------------------------
# 1. 페이지 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="StreamIQ AI | OTT 콘텐츠 전략 & AI 추천 스튜디오",
    page_icon="▶",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PLOTLY_CFG = {"displayModeBar": False, "responsive": True}


# ---------------------------------------------------------
# 2. 시네마 다크 미니멀 디자인 CSS (config.toml 없이도 100% 다크 가독성 보장)
# ---------------------------------------------------------
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        html, body, [class*="css"] {
            font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
            color: #F8FAFC;
        }

        /* 앱 전체 및 상단 툴바 배경 다크 강제 */
        .stApp {
            background-color: #0B0D13 !important;
            color: #F8FAFC !important;
        }
        header[data-testid="stHeader"] {
            background-color: #0B0D13 !important;
            border-bottom: 1px solid #161B26;
        }
        header[data-testid="stHeader"] * {
            color: #CBD5E1 !important;
        }

        /* 상단 헤더 잘림 방지를 위한 충분한 여백 */
        .block-container {
            max-width: 1160px;
            padding-top: 3.8rem;
            padding-bottom: 3rem;
        }

        /* 다크 카드 컨테이너 */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #141821 !important;
            border: 1px solid #232938 !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        }

        /* 모든 위젯 라벨·캡션·토글·라디오 글자색 밝게 고정 */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        div[role="radiogroup"] label p,
        div[data-testid="stToggle"] p,
        [data-testid="stCaptionContainer"] p,
        .stMarkdown p {
            color: #CBD5E1 !important;
        }

        /* Selectbox / TextInput 다크 스타일 통일 */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: #1A202C !important;
            border: 1px solid #2E374B !important;
            border-radius: 10px !important;
            color: #F8FAFC !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input,
        div[data-baseweb="input"] input {
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
        }
        div[data-baseweb="select"] svg {
            fill: #94A3B8 !important;
        }
        /* 드롭다운 메뉴 목록 다크 처리 */
        ul[data-baseweb="menu"],
        div[data-baseweb="popover"] > div {
            background-color: #1A202C !important;
            color: #F8FAFC !important;
            border: 1px solid #2E374B !important;
        }
        ul[data-baseweb="menu"] li {
            color: #E2E8F0 !important;
        }
        ul[data-baseweb="menu"] li:hover {
            background-color: #263043 !important;
        }

        /* 버튼 / 다운로드 버튼 다크 스타일 */
        .stButton > button,
        .stDownloadButton > button {
            background-color: #1E2534 !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: all 0.15s ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: #E50914 !important;
            border-color: #E50914 !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button {
            background-color: #E50914 !important;
            border-color: #E50914 !important;
            color: #FFFFFF !important;
        }
        .stFormSubmitButton > button:hover {
            background-color: #C20710 !important;
            border-color: #C20710 !important;
        }

        /* 상단 브랜드 바 */
        .sq-topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 1.3rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid #232938;
        }
        .sq-brand {
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #F8FAFC;
        }
        .sq-brand span {
            color: #E50914;
        }
        .sq-sub {
            font-size: 0.88rem;
            color: #94A3B8;
            margin-top: 2px;
        }
        .sq-badges {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .sq-pill {
            background: #141821;
            border: 1px solid #262E40;
            border-radius: 999px;
            padding: 5px 13px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #CBD5E1;
        }
        .sq-pill b {
            color: #F8FAFC;
        }
        .sq-pill-red b {
            color: #FF4D57;
        }

        /* 세그먼트형 탭 디자인 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #141821;
            border: 1px solid #232938;
            padding: 5px;
            border-radius: 12px;
            border-bottom: 1px solid #232938;
            margin-bottom: 1.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 40px;
            border-radius: 9px;
            padding: 0 18px;
            font-size: 0.9rem;
            font-weight: 600;
            border: none !important;
            background-color: transparent;
        }
        .stTabs [data-baseweb="tab"] p {
            color: #94A3B8 !important;
            font-weight: 600 !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #E50914 !important;
        }
        .stTabs [aria-selected="true"] p {
            color: #FFFFFF !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* 섹션 제목 */
        .sq-title {
            font-size: 1.04rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }
        .sq-desc {
            font-size: 0.84rem;
            color: #94A3B8;
            margin-bottom: 0.95rem;
        }

        /* 작품 추천 카드 */
        .sq-card {
            background: #1A202C;
            border: 1px solid #2A3244;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.8rem;
            min-height: 178px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .sq-card-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 6px;
        }
        .sq-tag {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 3px 8px;
            border-radius: 6px;
            background: rgba(229, 9, 20, 0.16);
            color: #FF6B73;
            letter-spacing: 0.02em;
        }
        .sq-match {
            font-size: 0.76rem;
            font-weight: 700;
            color: #34D399;
        }
        .sq-card-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 4px;
            line-height: 1.3;
        }
        .sq-card-meta {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-bottom: 8px;
        }
        .sq-card-plot {
            font-size: 0.82rem;
            color: #CBD5E1;
            line-height: 1.45;
        }

        /* 기획 점수 히어로 */
        .sq-score-num {
            font-size: 2.3rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #F8FAFC;
            line-height: 1.15;
            margin: 6px 0;
        }
        .sq-badge-good {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 8px;
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .sq-badge-mid {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 8px;
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .sq-badge-high {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 8px;
            background: rgba(229, 9, 20, 0.18);
            color: #FF6B73;
            font-size: 0.82rem;
            font-weight: 700;
        }

        /* Metric 숫자 정리 */
        [data-testid="stMetricValue"] {
            font-size: 1.5rem !important;
            font-weight: 700 !important;
            color: #F8FAFC !important;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.8rem !important;
            color: #94A3B8 !important;
            font-weight: 600 !important;
        }

        /* 라디오 버튼 필 스타일 */
        div[role="radiogroup"] {
            gap: 8px;
        }
        div[role="radiogroup"] label {
            background: #1A202C !important;
            border: 1px solid #2E374B !important;
            border-radius: 10px;
            padding: 6px 14px;
            font-weight: 600;
            font-size: 0.86rem;
        }

        /* 사이드바 다크 처리 */
        section[data-testid="stSidebar"] {
            background-color: #10131B !important;
            border-right: 1px solid #232938;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()


# ---------------------------------------------------------
# 3. 비밀번호 인증 ("kmis")
# ---------------------------------------------------------
def check_password() -> bool:
    if st.session_state.get("authenticated", False):
        return True

    st.markdown("<div style='height: 60px;'></div>", unsafe_allow_html=True)
    _, col_mid, _ = st.columns([1, 1.3, 1])
    with col_mid:
        with st.container(border=True):
            st.markdown(
                """
                <div style='text-align:center; padding: 10px 0 18px 0;'>
                    <div style='font-size:1.75rem; font-weight:800; letter-spacing:-0.03em; color:#F8FAFC;'>
                        StreamIQ <span style='color:#E50914;'>AI</span>
                    </div>
                    <div style='font-size:0.86rem; color:#94A3B8; margin-top:4px;'>
                        OTT 콘텐츠 전략 분석 & AI 추천 스튜디오
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.form("login_form"):
                pw = st.text_input("비밀번호", type="password", placeholder="접속 코드를 입력하세요")
                submitted = st.form_submit_button("입장하기", use_container_width=True, type="primary")
                if submitted:
                    if pw == "kmis":
                        st.session_state["authenticated"] = True
                        st.rerun()
                    else:
                        st.error("비밀번호가 올바르지 않습니다.")
    return False


if not check_password():
    st.stop()


# ---------------------------------------------------------
# 4. 데이터 로드 & 전처리 (이상치·쉼표 정제 포함)
# ---------------------------------------------------------
REQUIRED_COLS = ["type", "title", "country", "date_added", "release_year", "rating", "duration", "listed_in", "description"]

RATING_GROUP_MAP = {
    "TV-MA": "성인 (18+)", "R": "성인 (18+)", "NC-17": "성인 (18+)",
    "TV-14": "청소년 (14+)", "PG-13": "청소년 (14+)",
    "TV-PG": "가족 (PG)", "PG": "가족 (PG)",
    "TV-Y7": "어린이·전체", "TV-Y7-FV": "어린이·전체", "TV-Y": "어린이·전체", "TV-G": "어린이·전체", "G": "어린이·전체",
    "NR": "등급 미지정", "UR": "등급 미지정",
}


def parse_clean_tokens(val) -> list:
    if pd.isna(val):
        return []
    tokens = []
    for part in str(val).split(","):
        cleaned = part.strip().strip(",").strip()
        if cleaned and cleaned != "Unknown":
            tokens.append(cleaned)
    return tokens


def preprocess_netflix(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    # 데이터 밀림 오류 자동 보정 (예: rating에 '74 min'이 들어간 레코드)
    mask_shift = df["duration"].isna() & df["rating"].fillna("").str.contains("min", case=False)
    df.loc[mask_shift, "duration"] = df.loc[mask_shift, "rating"]
    df.loc[mask_shift, "rating"] = "NR"

    df["director"] = df["director"].fillna("정보 없음")
    df["cast"] = df["cast"].fillna("정보 없음")
    df["country"] = df["country"].fillna("Unknown")
    df["rating"] = df["rating"].fillna("NR").astype(str).str.strip()
    df["duration"] = df["duration"].fillna("Unknown")
    df["listed_in"] = df["listed_in"].fillna("")
    df["description"] = df["description"].fillna("")

    df["country_list"] = df["country"].apply(parse_clean_tokens)
    df["genre_list"] = df["listed_in"].apply(parse_clean_tokens)

    df["date_added_dt"] = pd.to_datetime(df["date_added"].astype(str).str.strip(), errors="coerce")
    df["added_year"] = df["date_added_dt"].dt.year
    df["added_month"] = df["date_added_dt"].dt.month
    df["primary_country"] = df["country_list"].apply(lambda lst: lst[0] if lst else "Unknown")
    df["primary_genre"] = df["genre_list"].apply(lambda lst: lst[0] if lst else "Etc")
    df["duration_num"] = df["duration"].str.extract(r"(\d+)").astype(float)
    df["age_group"] = df["rating"].map(RATING_GROUP_MAP).fillna("기타")
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="넷플릭스 카탈로그 데이터를 불러오는 중입니다...")
def load_local_data(filepath: str) -> pd.DataFrame:
    return preprocess_netflix(pd.read_csv(filepath))


# ---------------------------------------------------------
# 5. NLP AI 추천 엔진 (TF-IDF + 코사인 유사도)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="AI 콘텐츠 추천 엔진을 구축하는 중입니다...")
def build_nlp_engines(df: pd.DataFrame):
    meta_corpus = (
        (df["listed_in"] + " ") * 2
        + (df["type"] + " ")
        + df["primary_country"].replace("Unknown", "") + " "
        + df["director"].replace("정보 없음", "") + " "
        + df["cast"].replace("정보 없음", "").apply(lambda s: " ".join(s.split(",")[:4])) + " "
        + (df["description"] + " ") * 2
    )
    vec_meta = TfidfVectorizer(stop_words="english", max_features=7000, ngram_range=(1, 2))
    mat_meta = vec_meta.fit_transform(meta_corpus)

    plot_corpus = (
        df["title"].fillna("") + " "
        + df["listed_in"] + " "
        + df["primary_country"].replace("Unknown", "") + " "
        + (df["description"] + " ") * 3
    )
    vec_plot = TfidfVectorizer(stop_words="english", max_features=8000, ngram_range=(1, 2))
    mat_plot = vec_plot.fit_transform(plot_corpus)

    return vec_meta, mat_meta, vec_plot, mat_plot


def recommend_by_title(df, mat_meta, title_name: str, same_type_only: bool, top_k: int = 6):
    idx = df.index[df["title"] == title_name][0]
    sims = linear_kernel(mat_meta[idx], mat_meta).flatten()
    sims[idx] = -1.0

    if same_type_only:
        target_type = df.loc[idx, "type"]
        sims = np.where(df["type"].values == target_type, sims, -1.0)

    top_idx = sims.argsort()[::-1][:top_k]
    res = df.iloc[top_idx].copy()
    res["sim_pct"] = (sims[top_idx] * 100).clip(0, 99.9)
    return df.loc[idx], res


def recommend_by_query(df, vec_plot, mat_plot, query_text: str, filter_type: str, top_k: int = 6):
    q_vec = vec_plot.transform([query_text])
    sims = linear_kernel(q_vec, mat_plot).flatten()
    if filter_type != "전체":
        sims = np.where(df["type"].values == filter_type, sims, -1.0)
    top_idx = sims.argsort()[::-1][:top_k]
    res = df.iloc[top_idx].copy()
    res["sim_pct"] = (sims[top_idx] * 100).clip(0, 99.9)
    return res


def render_title_cards(rec_df: pd.DataFrame):
    cols = st.columns(3, gap="medium")
    for idx, (_, row) in enumerate(rec_df.iterrows()):
        plot_txt = row["description"]
        if len(plot_txt) > 130:
            plot_txt = plot_txt[:127] + "..."
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class="sq-card">
                    <div>
                        <div class="sq-card-top">
                            <span class="sq-tag">{row['type']} · {row['rating']}</span>
                            <span class="sq-match">AI 매칭 {row['sim_pct']:.1f}%</span>
                        </div>
                        <div class="sq-card-title">{row['title']}</div>
                        <div class="sq-card-meta">{row['primary_country']} · {int(row['release_year'])} · {row['duration']}</div>
                        <div class="sq-card-plot">{plot_txt}</div>
                    </div>
                    <div style="font-size:0.74rem; color:#94A3B8; margin-top:10px; border-top:1px solid #262E40; padding-top:7px;">
                        {row['listed_in']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_greenlight_html(ctype, country, genre, rating, score, verdict, best_month, comp_df):
    rows_html = "".join(
        f"<tr><td>{r['title']}</td><td>{r['primary_country']}</td><td>{int(r['release_year'])}</td><td>{r['duration']}</td></tr>"
        for _, r in comp_df.iterrows()
    )
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>StreamIQ AI 신작 기획 검토 리포트</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#0B0D13; color:#F8FAFC; max-width:740px; margin:40px auto; padding:24px; }}
.card {{ background:#141821; border:1px solid #232938; border-radius:14px; padding:22px; margin-bottom:18px; }}
h1 {{ margin:0 0 6px 0; font-size:22px; }} .red {{ color:#E50914; }} .sub {{ color:#94A3B8; font-size:13px; }}
.score {{ font-size:32px; font-weight:800; color:#34D399; margin:10px 0; }}
table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
th, td {{ text-align:left; padding:9px 6px; border-bottom:1px solid #232938; }} th {{ color:#94A3B8; }}
</style></head><body>
<h1>StreamIQ <span class="red">AI</span> 신작 기획 검토 리포트</h1>
<div class="sub">Netflix 글로벌 카탈로그 빅데이터 기반 편성·경쟁 분석</div>
<div class="card" style="margin-top:20px;">
  <div class="sub">AI 블루오션 · 편성 매력도 점수</div>
  <div class="score">{score:.0f} / 100점 ({verdict})</div>
  <div class="sub">기획 스펙: {ctype} · {country} · {genre} · {rating} | 추천 공개 시기: {best_month}월</div>
</div>
<div class="card">
  <strong>주요 경쟁 유사작 TOP 3</strong>
  <table><tr><th>작품명</th><th>국가</th><th>공개연도</th><th>분량</th></tr>{rows_html}</table>
</div></body></html>"""


# ---------------------------------------------------------
# 6. 사이드바 (최소 설정)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 설정")
    with st.expander("데이터 교체 (선택)"):
        uploaded_file = st.file_uploader("netflix_titles.csv 업로드", type=["csv"])

    df = None
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        missing = [c for c in REQUIRED_COLS if c not in raw_df.columns]
        if missing:
            st.error(f"필수 컬럼 누락: {missing}")
            st.stop()
        df = preprocess_netflix(raw_df)
    elif os.path.exists("netflix_titles.csv"):
        df = load_local_data("netflix_titles.csv")
    else:
        st.warning("`netflix_titles.csv` 파일을 저장소에 올리거나 업로드해 주세요.")
        st.stop()

    st.caption(f"연동 카탈로그: {len(df):,}편")
    if st.button("로그아웃", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()

vec_meta, mat_meta, vec_plot, mat_plot = build_nlp_engines(df)

movie_cnt = int((df["type"] == "Movie").sum())
tv_cnt = int((df["type"] == "TV Show").sum())
all_country_series = df["country_list"].explode().dropna()
country_cnt = int(all_country_series.nunique())


# ---------------------------------------------------------
# 7. 상단 미니멀 브랜드 헤더
# ---------------------------------------------------------
st.markdown(
    f"""
    <div class="sq-topbar">
        <div>
            <div class="sq-brand">StreamIQ <span>AI</span></div>
            <div class="sq-sub">글로벌 OTT 카탈로그 분석 · NLP 콘텐츠 추천 · 신작 편성 의사결정 스튜디오</div>
        </div>
        <div class="sq-badges">
            <span class="sq-pill sq-pill-red">전체 카탈로그 <b>{len(df):,}편</b></span>
            <span class="sq-pill">영화 <b>{movie_cnt:,}</b> · 시리즈 <b>{tv_cnt:,}</b></span>
            <span class="sq-pill">참여 국가 <b>{country_cnt}개국</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 8. 메인 4개 탭
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "AI 콘텐츠 추천",
    "신작 기획 시뮬레이터",
    "글로벌 블루오션",
    "카탈로그 트렌드",
])


# =========================================================
# TAB 1: NLP AI 콘텐츠 추천 엔진
# =========================================================
with tab1:
    rec_mode = st.radio(
        "추천 방식",
        ["작품 기반 유사작 추천", "키워드 · 시놉시스 검색"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if rec_mode == "작품 기반 유사작 추천":
        with st.container(border=True):
            st.markdown('<div class="sq-title">기준 작품 선택</div>', unsafe_allow_html=True)
            st.markdown('<div class="sq-desc">장르·줄거리·감독·출연진·국가를 종합 벡터화(TF-IDF)해 가장 유사한 작품을 찾습니다.</div>', unsafe_allow_html=True)

            all_titles = sorted(df["title"].unique().tolist())
            default_idx = all_titles.index("Squid Game") if "Squid Game" in all_titles else 0

            c1, c2 = st.columns([2.2, 1.0], gap="medium")
            with c1:
                selected_title = st.selectbox("작품명 검색 및 선택", all_titles, index=default_idx, label_visibility="collapsed")
            with c2:
                same_type = st.toggle("같은 포맷(영화/시리즈)만 추천", value=True)

            base_item, rec_df = recommend_by_title(df, mat_meta, selected_title, same_type_only=same_type, top_k=6)

            st.markdown(
                f"""
                <div style="background:#0F131C; border:1px solid #262E40; border-left:3px solid #E50914;
                            border-radius:10px; padding:12px 16px; margin-top:8px;">
                    <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC;">
                        {base_item['title']}
                        <span style="font-size:0.8rem; color:#94A3B8; font-weight:500;">
                            · {base_item['type']} · {base_item['primary_country']} · {int(base_item['release_year'])} · {base_item['duration']} · {base_item['rating']}
                        </span>
                    </div>
                    <div style="font-size:0.84rem; color:#CBD5E1; margin-top:5px;">{base_item['description']}</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:6px;">장르: {base_item['listed_in']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="sq-title" style="margin-bottom:10px;">AI 추천 유사 작품 TOP 6</div>', unsafe_allow_html=True)
        render_title_cards(rec_df)

    else:
        with st.container(border=True):
            st.markdown('<div class="sq-title">키워드 · 줄거리 기반 AI 탐색</div>', unsafe_allow_html=True)
            st.markdown('<div class="sq-desc">원하는 스토리 키워드나 영문 시놉시스를 입력하면 NLP 모델이 가장 가까운 작품을 찾아줍니다.</div>', unsafe_allow_html=True)

            q_col1, q_col2 = st.columns([2.4, 1.0], gap="medium")
            with q_col1:
                query_text = st.text_input(
                    "키워드 입력",
                    value="survival game debt cash prize thriller",
                    placeholder="예: time travel detective mystery, zombie historical korea...",
                    label_visibility="collapsed",
                )
            with q_col2:
                filter_type = st.selectbox("포맷 필터", ["전체", "Movie", "TV Show"], label_visibility="collapsed")

        if query_text.strip():
            rec_q = recommend_by_query(df, vec_plot, mat_plot, query_text, filter_type, top_k=6)
            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="sq-title" style="margin-bottom:10px;">시놉시스 매칭 결과 TOP 6</div>', unsafe_allow_html=True)
            render_title_cards(rec_q)


# =========================================================
# TAB 2: AI 신작 기획(Greenlight) 시뮬레이터 (포맷별 장르·등급 동적 연동)
# =========================================================
with tab2:
    top_countries = all_country_series.value_counts().head(25).index.tolist()

    g_left, g_right = st.columns([1.0, 1.4], gap="large")

    with g_left:
        with st.container(border=True):
            st.markdown('<div class="sq-title">신작 기획안 입력</div>', unsafe_allow_html=True)
            st.markdown('<div class="sq-desc">기획 중인 오리지널·수급작의 조건을 입력하면 시장 포화도와 최적 편성 시기를 진단합니다.</div>', unsafe_allow_html=True)

            p_type = st.radio("포맷", ["TV Show", "Movie"], horizontal=True)

            # 선택한 포맷(TV Show / Movie)에 존재하는 장르·등급만 동적으로 표시
            sub_type = df[df["type"] == p_type]
            format_genres = sub_type["genre_list"].explode().dropna().value_counts().head(20).index.tolist()
            format_ratings = (
                ["TV-MA", "TV-14", "TV-PG", "TV-Y7", "TV-Y", "TV-G"]
                if p_type == "TV Show"
                else ["R", "PG-13", "TV-MA", "TV-14", "PG", "G"]
            )

            kr_idx = top_countries.index("South Korea") if "South Korea" in top_countries else 0
            p_country = st.selectbox("제작 · 타깃 국가", top_countries, index=kr_idx)
            p_genre = st.selectbox("핵심 장르", format_genres, index=0)
            p_rating = st.selectbox("목표 시청 등급", format_ratings, index=0)
            p_pitch = st.text_input(
                "핵심 키워드 / 시놉시스 (선택, 영문)",
                value="crime mystery detective suspense",
                placeholder="경쟁작 매칭 정확도를 높여줍니다",
            )

    # 시장 포화도 · 성장성 · 블루오션 점수 계산 (정확한 토큰 매칭)
    mask_country = sub_type["country_list"].apply(lambda lst: p_country in lst)
    mask_genre = sub_type["genre_list"].apply(lambda lst: p_genre in lst)
    combo_df = sub_type[mask_country & mask_genre]

    country_total = max(1, int(mask_country.sum()))
    genre_total = max(1, int(mask_genre.sum()))
    combo_cnt = len(combo_df)

    # 국가 내 해당 장르 점유율 vs 글로벌 평균 점유율
    local_share = combo_cnt / country_total
    global_share = genre_total / max(1, len(sub_type))
    scarcity_ratio = max(0.0, min(1.5, (global_share - local_share) / (global_share + 1e-6) + 0.5))

    # 최근 성장 모멘텀 (2019~2021 vs 2016~2018)
    recent_g = sub_type[sub_type["added_year"].isin([2019, 2020, 2021]) & mask_genre]
    prev_g = sub_type[sub_type["added_year"].isin([2016, 2017, 2018]) & mask_genre]
    growth_factor = min(1.5, (len(recent_g) + 5) / (len(prev_g) + 5) / 1.8)

    blue_ocean_score = float(np.clip(45 + scarcity_ratio * 28 + growth_factor * 20, 18, 96))

    if blue_ocean_score >= 72:
        v_cls, v_label = "sq-badge-good", "블루오션 유망 · 적극 편성 권장"
        v_msg = f"{p_country} 내 {p_genre} 공급 비중({local_share*100:.1f}%)이 글로벌 평균({global_share*100:.1f}%) 대비 낮아 차별화 여지가 큽니다."
    elif blue_ocean_score >= 52:
        v_cls, v_label = "sq-badge-mid", "균형 시장 · 차별화 전략 필요"
        v_msg = f"{p_country} 내 {p_genre} 비중({local_share*100:.1f}%)은 안정적 수요 구간입니다. 캐스팅·스토리 차별화가 핵심입니다."
    else:
        v_cls, v_label = "sq-badge-high", "레드오션 주의 · 경쟁 포화"
        v_msg = f"{p_country} 내 {p_genre} 공급 비중({local_share*100:.1f}%)이 글로벌 평균({global_share*100:.1f}%)보다 높아 경쟁이 치열합니다."

    # 월별 편성 시즌 분석
    month_src = sub_type[mask_genre] if genre_total >= 20 else sub_type
    m_counts = month_src["added_month"].value_counts().reindex(range(1, 13), fill_value=0)
    peak_month = int(m_counts.idxmax())
    quiet_month = int(m_counts.idxmin())

    # 경쟁 유사작 TOP 3
    query_str = f"{p_genre} {p_country} {p_pitch}"
    comp_top3 = recommend_by_query(df, vec_plot, mat_plot, query_str, filter_type=p_type, top_k=3)

    with g_right:
        with st.container(border=True):
            st.markdown('<div style="font-size:0.82rem; color:#94A3B8; font-weight:600;">AI 블루오션 · 편성 매력도 점수</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="sq-score-num">{blue_ocean_score:.0f} <span style="font-size:1.1rem; color:#94A3B8;">/ 100점</span></div>
                <div class="{v_cls}">{v_label}</div>
                <div style="font-size:0.86rem; color:#CBD5E1; margin:10px 0 14px 0;">{v_msg}</div>
                """,
                unsafe_allow_html=True,
            )

            km1, km2, km3 = st.columns(3)
            km1.metric("동일 조건 기존작", f"{combo_cnt:,}편")
            km2.metric("장르 성수기 편성월", f"{peak_month}월")
            km3.metric("경쟁 회피 틈새월", f"{quiet_month}월")

            fig_m = go.Figure(
                go.Bar(
                    x=[f"{m}월" for m in range(1, 13)],
                    y=m_counts.values,
                    marker_color=["#E50914" if m == peak_month else ("#10B981" if m == quiet_month else "#334155") for m in range(1, 13)],
                    text=m_counts.values,
                    textposition="outside",
                    textfont=dict(color="#E2E8F0", size=11),
                    cliponaxis=False,
                )
            )
            fig_m.update_layout(
                template="plotly_dark",
                font=dict(color="#E2E8F0"),
                title=dict(text=f"{p_genre} 월별 신규 공개 패턴 (빨강: 최다 / 초록: 틈새)", font=dict(size=13, color="#E2E8F0"), x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=265,
                margin=dict(t=42, b=10, l=10, r=10),
                yaxis=dict(
                    range=[0, max(m_counts.values) * 1.28 + 1],
                    showgrid=True,
                    gridcolor="#1E2534",
                    tickfont=dict(color="#94A3B8", size=11),
                    title="",
                ),
                xaxis=dict(tickangle=0, tickfont=dict(size=11, color="#CBD5E1")),
                showlegend=False,
            )
            st.plotly_chart(fig_m, use_container_width=True, config=PLOTLY_CFG)

            report_html = build_greenlight_html(p_type, p_country, p_genre, p_rating, blue_ocean_score, v_label, quiet_month, comp_top3)
            st.download_button(
                "신작 기획 검토 리포트 다운로드 (.html)",
                data=report_html,
                file_name=f"StreamIQ_Greenlight_{p_country.replace(' ', '_')}.html",
                mime="text/html",
                use_container_width=True,
            )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="sq-title">기존 카탈로그 내 핵심 경쟁 유사작 TOP 3</div>', unsafe_allow_html=True)
        st.markdown('<div class="sq-desc">기획안과 장르·국가·키워드가 가장 겹치는 기존 넷플릭스 작품입니다.</div>', unsafe_allow_html=True)
        render_title_cards(comp_top3)


# =========================================================
# TAB 3: 글로벌 블루오션 & 국가별 장르 전략
# =========================================================
with tab3:
    country_counts = all_country_series.value_counts().reset_index()
    country_counts.columns = ["country", "count"]

    with st.container(border=True):
        st.markdown('<div class="sq-title">글로벌 콘텐츠 공급 지도</div>', unsafe_allow_html=True)
        st.markdown('<div class="sq-desc">국가별 넷플릭스 카탈로그 제작·수급 규모를 한눈에 비교합니다.</div>', unsafe_allow_html=True)

        fig_world = px.choropleth(
            country_counts,
            locations="country",
            locationmode="country names",
            color="count",
            color_continuous_scale=[[0, "#1E2534"], [0.25, "#7F1D1D"], [0.6, "#DC2626"], [1.0, "#FF4D57"]],
            hover_name="country",
            hover_data={"count": ":,", "country": False},
            labels={"count": "작품 수"},
        )
        fig_world.update_geos(
            showframe=False,
            showcoastlines=True,
            coastlinecolor="#262E40",
            projection_type="natural earth",
            bgcolor="rgba(0,0,0,0)",
            landcolor="#181D29",
            lakecolor="#0B0D13",
        )
        fig_world.update_layout(
            template="plotly_dark",
            font=dict(color="#E2E8F0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(t=4, b=4, l=0, r=0),
            coloraxis_colorbar=dict(title="작품 수", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#CBD5E1")),
        )
        st.plotly_chart(fig_world, use_container_width=True, config=PLOTLY_CFG)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        major_countries = country_counts.head(20)["country"].tolist()
        kr_pos = major_countries.index("South Korea") if "South Korea" in major_countries else 0

        h1, h2 = st.columns([2.2, 1.0])
        with h1:
            st.markdown('<div class="sq-title">국가별 장르 특화 vs 블루오션(미개척) 갭 분석</div>', unsafe_allow_html=True)
            st.markdown('<div class="sq-desc">선택 국가의 장르 비중과 글로벌 평균의 차이(%p)를 계산해 강점 장르와 공백 장르를 도출합니다.</div>', unsafe_allow_html=True)
        with h2:
            target_c = st.selectbox("분석 국가 선택", major_countries, index=kr_pos, label_visibility="collapsed")

        global_genres = df["genre_list"].explode().dropna().value_counts(normalize=True) * 100
        c_sub = df[df["country_list"].apply(lambda lst: target_c in lst)]
        local_genres = c_sub["genre_list"].explode().dropna().value_counts(normalize=True) * 100

        top14_g = global_genres.head(14).index
        gap_df = pd.DataFrame({
            "장르": top14_g,
            "글로벌 비중": [global_genres.get(g, 0.0) for g in top14_g],
            "국가 비중": [local_genres.get(g, 0.0) for g in top14_g],
        })
        gap_df["격차(%p)"] = gap_df["국가 비중"] - gap_df["글로벌 비중"]
        gap_df = gap_df.sort_values("격차(%p)", ascending=True)

        fig_gap = go.Figure(
            go.Bar(
                x=gap_df["격차(%p)"],
                y=gap_df["장르"],
                orientation="h",
                marker_color=["#E50914" if v >= 0 else "#38BDF8" for v in gap_df["격차(%p)"]],
                text=[f"{v:+.1f}%p" for v in gap_df["격차(%p)"]],
                textposition="outside",
                textfont=dict(color="#E2E8F0", size=11),
                cliponaxis=False,
            )
        )
        max_abs = max(5.0, float(gap_df["격차(%p)"].abs().max()) * 1.32)
        fig_gap.update_layout(
            template="plotly_dark",
            font=dict(color="#E2E8F0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=420,
            margin=dict(t=12, b=10, l=10, r=48),
            xaxis=dict(
                range=[-max_abs, max_abs],
                zeroline=True,
                zerolinecolor="#475569",
                showgrid=True,
                gridcolor="#1E2534",
                tickfont=dict(color="#94A3B8", size=11),
                title="글로벌 평균 대비 비중 격차 (%p)  |  파랑: 블루오션(공급 부족) · 빨강: 특화 장르",
                title_font=dict(size=11, color="#CBD5E1"),
            ),
            yaxis=dict(title="", tickfont=dict(size=11, color="#E2E8F0")),
        )
        st.plotly_chart(fig_gap, use_container_width=True, config=PLOTLY_CFG)


# =========================================================
# TAB 4: 카탈로그 트렌드 & 편성 인텔리전스
# =========================================================
with tab4:
    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        with st.container(border=True):
            st.markdown('<div class="sq-title">연도별 영화 vs 시리즈 수급 추이 (2015~2021)</div>', unsafe_allow_html=True)
            st.markdown('<div class="sq-desc">넷플릭스 카탈로그 확장 속도와 포맷 비중 변화를 확인합니다.</div>', unsafe_allow_html=True)

            yr_df = (
                df[df["added_year"].between(2015, 2021)]
                .groupby(["added_year", "type"])
                .size()
                .reset_index(name="count")
            )
            yr_df["added_year"] = yr_df["added_year"].astype(int).astype(str)
            fig_yr = px.line(
                yr_df,
                x="added_year",
                y="count",
                color="type",
                markers=True,
                color_discrete_map={"Movie": "#E50914", "TV Show": "#38BDF8"},
                labels={"added_year": "등록 연도", "count": "신규 등록 수", "type": "포맷"},
            )
            fig_yr.update_traces(line=dict(width=3), marker=dict(size=8))
            fig_yr.update_layout(
                template="plotly_dark",
                font=dict(color="#E2E8F0"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(t=12, b=10, l=10, r=14),
                xaxis=dict(tickangle=0, showgrid=False, title="", tickfont=dict(color="#CBD5E1")),
                yaxis=dict(showgrid=True, gridcolor="#1E2534", title="작품 수", tickfont=dict(color="#94A3B8")),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="", font=dict(color="#E2E8F0")),
            )
            st.plotly_chart(fig_yr, use_container_width=True, config=PLOTLY_CFG)

    with c_right:
        with st.container(border=True):
            st.markdown('<div class="sq-title">시청 등급(타깃 연령층) 포트폴리오</div>', unsafe_allow_html=True)
            st.markdown('<div class="sq-desc">성인·청소년·가족·어린이 타깃별 카탈로그 비중입니다.</div>', unsafe_allow_html=True)

            age_df = df["age_group"].value_counts().reset_index()
            age_df.columns = ["연령대", "작품 수"]
            fig_age = px.pie(
                age_df,
                names="연령대",
                values="작품 수",
                hole=0.58,
                color_discrete_sequence=["#E50914", "#F97316", "#38BDF8", "#10B981", "#64748B"],
            )
            fig_age.update_traces(textposition="inside", textinfo="percent+label", textfont=dict(size=11, color="#FFFFFF"))
            fig_age.update_layout(
                template="plotly_dark",
                font=dict(color="#E2E8F0"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(t=12, b=12, l=10, r=10),
                showlegend=False,
            )
            st.plotly_chart(fig_age, use_container_width=True, config=PLOTLY_CFG)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="sq-title">영화 러닝타임 & 시리즈 시즌 수 분포</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2, gap="large")

        with d1:
            mov_dur = df[(df["type"] == "Movie") & (df["duration_num"].between(30, 200))]["duration_num"]
            fig_md = px.histogram(mov_dur, nbins=28, color_discrete_sequence=["#E50914"])
            fig_md.update_layout(
                template="plotly_dark",
                font=dict(color="#E2E8F0"),
                title=dict(text=f"영화 러닝타임 분포 (중앙값 {mov_dur.median():.0f}분)", font=dict(size=13, color="#E2E8F0"), x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=265,
                margin=dict(t=38, b=10, l=10, r=10),
                xaxis=dict(title="러닝타임 (분)", tickangle=0, tickfont=dict(color="#CBD5E1")),
                yaxis=dict(title="영화 수", showgrid=True, gridcolor="#1E2534", tickfont=dict(color="#94A3B8")),
                showlegend=False,
            )
            st.plotly_chart(fig_md, use_container_width=True, config=PLOTLY_CFG)

        with d2:
            tv_dur = df[df["type"] == "TV Show"]["duration_num"].dropna().clip(upper=6).astype(int)
            tv_cnts = tv_dur.value_counts().sort_index()
            labels_s = [f"{i}시즌" if i < 6 else "6시즌+" for i in tv_cnts.index]
            fig_tv = go.Figure(
                go.Bar(
                    x=labels_s,
                    y=tv_cnts.values,
                    marker_color="#38BDF8",
                    text=tv_cnts.values,
                    textposition="outside",
                    textfont=dict(color="#E2E8F0", size=11),
                    cliponaxis=False,
                )
            )
            fig_tv.update_layout(
                template="plotly_dark",
                font=dict(color="#E2E8F0"),
                title=dict(text=f"시리즈 시즌 수 분포 (단일 시즌 비중 {(tv_dur==1).mean()*100:.1f}%)", font=dict(size=13, color="#E2E8F0"), x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=265,
                margin=dict(t=38, b=10, l=10, r=10),
                xaxis=dict(title="", tickangle=0, tickfont=dict(color="#CBD5E1")),
                yaxis=dict(range=[0, tv_cnts.max() * 1.28], title="시리즈 수", showgrid=True, gridcolor="#1E2534", tickfont=dict(color="#94A3B8")),
                showlegend=False,
            )
            st.plotly_chart(fig_tv, use_container_width=True, config=PLOTLY_CFG)
