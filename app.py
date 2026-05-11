"""
제주 갯녹음 복원 시뮬레이션 시스템
Jeju Ecklonia / Seaweed Spore Settlement & Growth Simulator

실행: streamlit run app.py
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="제주 갯녹음 복원 시뮬레이터",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.metric-card {
    background:#f0f7f4; border-radius:10px; padding:14px 16px;
    border-left:4px solid #2d7a3f; margin-bottom:8px;
}
.score-badge {
    display:inline-block; padding:4px 12px; border-radius:20px;
    font-weight:600; font-size:13px;
}
.score-good  { background:#d4edda; color:#155724; }
.score-mid   { background:#fff3cd; color:#856404; }
.score-low   { background:#f8d7da; color:#721c24; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  DATA MODELS
# ─────────────────────────────────────────────────────────────
SPECIES_PARAMS = {
    "미역 (Undaria pinnatifida)": {
        "ph_opt": 8.1, "ph_tol": 0.5,
        "temp_opt": 13, "temp_tol": 5,
        "light_opt": 220, "light_tol": 120,
        "sal_opt": 33.5, "sal_tol": 2.5,
        "do_min": 5.0,
        "germ_base": 0.78, "settle_base": 0.68, "grow_base": 1.85,
        "color": "#2d7a3f",
    },
    "감태 (Ecklonia cava)": {
        "ph_opt": 8.2, "ph_tol": 0.5,
        "temp_opt": 16, "temp_tol": 6,
        "light_opt": 180, "light_tol": 100,
        "sal_opt": 33.8, "sal_tol": 2.5,
        "do_min": 5.5,
        "germ_base": 0.72, "settle_base": 0.62, "grow_base": 1.55,
        "color": "#4a7c59",
    },
    "다시마 (Saccharina japonica)": {
        "ph_opt": 8.0, "ph_tol": 0.4,
        "temp_opt": 11, "temp_tol": 4,
        "light_opt": 130, "light_tol": 80,
        "sal_opt": 34.0, "sal_tol": 2.0,
        "do_min": 6.0,
        "germ_base": 0.82, "settle_base": 0.72, "grow_base": 2.20,
        "color": "#5c8a6b",
    },
    "모자반 (Sargassum fusiforme)": {
        "ph_opt": 8.1, "ph_tol": 0.6,
        "temp_opt": 21, "temp_tol": 7,
        "light_opt": 280, "light_tol": 150,
        "sal_opt": 33.0, "sal_tol": 3.0,
        "do_min": 4.0,
        "germ_base": 0.67, "settle_base": 0.57, "grow_base": 1.25,
        "color": "#7a9c6e",
    },
}

SURFACE_PARAMS = {
    "현무암 (Basalt)":        {"roughness": 0.72, "hydrophilicity": 0.62, "porosity": 0.48, "biofilm": 0.55, "settle_mult": 1.15, "grow_mult": 1.10},
    "콘크리트 (Concrete)":    {"roughness": 0.55, "hydrophilicity": 0.45, "porosity": 0.35, "biofilm": 0.42, "settle_mult": 0.88, "grow_mult": 0.90},
    "알긴산 코팅 (Alginate)": {"roughness": 0.40, "hydrophilicity": 0.88, "porosity": 0.65, "biofilm": 0.78, "settle_mult": 1.38, "grow_mult": 1.42},
    "키토산 코팅 (Chitosan)": {"roughness": 0.45, "hydrophilicity": 0.82, "porosity": 0.58, "biofilm": 0.72, "settle_mult": 1.28, "grow_mult": 1.35},
    "다공성 세라믹":           {"roughness": 0.82, "hydrophilicity": 0.70, "porosity": 0.80, "biofilm": 0.60, "settle_mult": 1.22, "grow_mult": 1.18},
    "PVC (대조군)":           {"roughness": 0.15, "hydrophilicity": 0.18, "porosity": 0.05, "biofilm": 0.12, "settle_mult": 0.45, "grow_mult": 0.50},
}

REGIONS = {
    "북촌 (제주시 동부)": {"ph": 8.1, "temp": 16.0, "light": 250, "sal": 33.8, "do": 6.8, "N": 12, "P": 0.8,  "flow": 15},
    "신창 (제주시 서부)": {"ph": 7.9, "temp": 19.0, "light": 180, "sal": 33.2, "do": 6.2, "N": 18, "P": 1.1,  "flow": 22},
    "사계 (서귀포 서부)": {"ph": 8.0, "temp": 17.0, "light": 220, "sal": 33.5, "do": 6.5, "N": 15, "P": 0.9,  "flow": 18},
    "온평 (서귀포 동부)": {"ph": 8.2, "temp": 15.0, "light": 280, "sal": 34.0, "do": 7.1, "N": 10, "P": 0.7,  "flow": 12},
}

# ─────────────────────────────────────────────────────────────
#  CORE ALGORITHM  (논문 기반 가중치)
# ─────────────────────────────────────────────────────────────
def gauss_score(value, optimum, tolerance):
    """Gaussian response curve: 1.0 at optimum, decays with tolerance width."""
    return float(np.exp(-0.5 * ((value - optimum) / tolerance) ** 2))

def do_score(do_val, do_min):
    """DO below minimum → steep penalty."""
    if do_val >= do_min:
        return min(1.0, 0.8 + 0.2 * (do_val - do_min) / 3)
    return max(0.0, do_val / do_min)

def nutrient_score(n, p):
    """Hump-shaped: too little or too much N/P reduces growth."""
    n_score = gauss_score(n,  15, 14)
    p_score = gauss_score(p,  1.0, 1.5)
    return 0.6 * n_score + 0.4 * p_score

def flow_score(flow):
    """Moderate flow (5–25 cm/s) optimal for spore attachment."""
    return gauss_score(flow, 12, 16)

def calculate_scores(env: dict, species_key: str, surface_key: str) -> dict:
    """
    Main scoring function.
    Returns: germination_rate, settlement_rate, growth_rate_mm_day, restoration_index
    """
    sp = SPECIES_PARAMS[species_key]
    su = SURFACE_PARAMS[surface_key]

    # Individual environmental factor scores (0–1)
    f_ph    = gauss_score(env["ph"],    sp["ph_opt"],    sp["ph_tol"])
    f_temp  = gauss_score(env["temp"],  sp["temp_opt"],  sp["temp_tol"])
    f_light = gauss_score(env["light"], sp["light_opt"], sp["light_tol"])
    f_sal   = gauss_score(env["sal"],   sp["sal_opt"],   sp["sal_tol"])
    f_do    = do_score(env["do"], sp["do_min"])
    f_nut   = nutrient_score(env["N"], env["P"])
    f_flow  = flow_score(env["flow"])

    # Weighted composite (weights from literature review)
    env_score = (
        f_ph    * 0.22 +
        f_temp  * 0.20 +
        f_light * 0.18 +
        f_sal   * 0.12 +
        f_do    * 0.12 +
        f_nut   * 0.10 +
        f_flow  * 0.06
    )

    # Final rates
    germ_rate   = min(0.98, sp["germ_base"]   * env_score)
    settle_rate = min(0.95, sp["settle_base"] * env_score * su["settle_mult"])
    grow_rate   = sp["grow_base"] * env_score * su["grow_mult"]

    restoration_idx = round(
        (settle_rate * 0.50 + germ_rate * 0.30 + min(1.0, grow_rate / 3) * 0.20) * 100
    )

    return {
        "germination_rate": round(germ_rate * 100, 1),
        "settlement_rate":  round(settle_rate * 100, 1),
        "growth_rate_mm":   round(grow_rate, 3),
        "restoration_idx":  restoration_idx,
        "env_score":        round(env_score * 100, 1),
        "factors": {
            "pH 적합도":    round(f_ph   * 100, 1),
            "수온 적합도":  round(f_temp  * 100, 1),
            "광량 적합도":  round(f_light * 100, 1),
            "염분 적합도":  round(f_sal   * 100, 1),
            "DO 적합도":    round(f_do   * 100, 1),
            "영양염 적합도":round(f_nut  * 100, 1),
            "유속 적합도":  round(f_flow * 100, 1),
        }
    }

def simulate_time_series(env, species_key, surface_key, days=90, n_spores=1000):
    """
    Simulate spore population dynamics over time.
    Returns DataFrame with daily metrics.
    """
    sc = calculate_scores(env, species_key, surface_key)
    sp = SPECIES_PARAMS[species_key]
    su = SURFACE_PARAMS[surface_key]

    free      = np.zeros(days)
    settling  = np.zeros(days)
    settled   = np.zeros(days)
    dead      = np.zeros(days)
    total_len = np.zeros(days)  # mean thallus length (mm)

    free[0] = n_spores
    settle_prob_base = sc["settlement_rate"] / 100 / 14  # daily probability
    germinate_prob   = sc["germination_rate"] / 100

    rng = np.random.default_rng(42)

    for d in range(1, days):
        # Spores settle from free pool
        new_settling = rng.binomial(int(free[d-1]), min(0.99, settle_prob_base * (1 + d/60)))
        # Germination from settling pool
        new_settled  = rng.binomial(int(settling[d-1]), germinate_prob * 0.12)
        # Dead from settling (attachment failure)
        new_dead     = rng.binomial(int(settling[d-1] - new_settled), 0.08)

        free[d]     = max(0, free[d-1] - new_settling)
        settling[d] = max(0, settling[d-1] + new_settling - new_settled - new_dead)
        settled[d]  = settled[d-1] + new_settled
        dead[d]     = dead[d-1] + new_dead

        # Growth of settled individuals (logistic)
        k = 150  # carrying capacity mm
        if settled[d] > 0:
            total_len[d] = k / (1 + (k / max(0.1, total_len[d-1] + 0.01) - 1) * np.exp(-sc["growth_rate_mm"] * 0.08))
        total_len[d] = max(total_len[d], total_len[d-1])

    df = pd.DataFrame({
        "Day": range(days),
        "자유 포자": free.astype(int),
        "정착 중": settling.astype(int),
        "정착 완료": settled.astype(int),
        "사망": dead.astype(int),
        "평균 엽장(mm)": np.round(total_len, 2),
        "정착률(%)": np.round(settled / n_spores * 100, 1),
    })
    return df


# ─────────────────────────────────────────────────────────────
#  SIDEBAR — CONTROLS
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌊 갯녹음 복원 시뮬레이터")
    st.markdown("*제주 해역 해조류 포자 정착 예측 시스템*")
    st.divider()

    # Region preset
    region_sel = st.selectbox("📍 제주 해역 선택", list(REGIONS.keys()))
    region_data = REGIONS[region_sel]
    if st.button("해역 데이터 적용", type="secondary"):
        st.session_state.update(region_data)

    st.divider()

    # Species & surface
    species_sel = st.selectbox("🌿 해조류 종", list(SPECIES_PARAMS.keys()))
    surface_sel = st.selectbox("🪨 기질(표면 소재)", list(SURFACE_PARAMS.keys()))

    st.divider()
    st.markdown("**🔧 환경 변수 설정**")

    ph    = st.slider("pH",                    min_value=7.0,  max_value=9.0,  value=region_data["ph"],   step=0.1)
    temp  = st.slider("수온 (°C)",             min_value=5.0,  max_value=32.0, value=float(region_data["temp"]),  step=0.5)
    light = st.slider("광량 (μmol/m²/s)",      min_value=20,   max_value=600,  value=region_data["light"], step=10)
    sal   = st.slider("염분 (PSU)",            min_value=27.0, max_value=38.0, value=region_data["sal"],  step=0.1)
    do    = st.slider("용존산소 DO (mg/L)",    min_value=2.0,  max_value=14.0, value=region_data["do"],   step=0.1)
    N     = st.slider("질소 농도 (μM)",        min_value=1,    max_value=80,   value=region_data["N"],    step=1)
    P     = st.slider("인 농도 (μM)",          min_value=0.1,  max_value=6.0,  value=region_data["P"],    step=0.1)
    flow  = st.slider("유속 (cm/s)",           min_value=0,    max_value=80,   value=region_data["flow"], step=1)

    st.divider()
    sim_days   = st.select_slider("시뮬레이션 기간", [14, 30, 60, 90], value=60)
    n_spores   = st.select_slider("초기 포자 수",  [200, 500, 1000, 2000], value=1000)
    run_sim    = st.button("▶ 시뮬레이션 실행", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────
#  COMPUTE
# ─────────────────────────────────────────────────────────────
env = {"ph": ph, "temp": temp, "light": light, "sal": sal, "do": do, "N": N, "P": P, "flow": flow}
sc = calculate_scores(env, species_sel, surface_sel)

# ─────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────
st.title("제주 갯녹음 복원 시뮬레이션 시스템")
st.markdown(f"**선택 해역:** {region_sel} &nbsp;|&nbsp; **해조류:** {species_sel.split('(')[0].strip()} &nbsp;|&nbsp; **기질:** {surface_sel}")

# KPI row
c1, c2, c3, c4, c5 = st.columns(5)
ri = sc["restoration_idx"]
badge = "🟢" if ri >= 70 else "🟡" if ri >= 45 else "🔴"
c1.metric("포자 정착률",       f"{sc['settlement_rate']}%",   delta=f"기질 보정 포함")
c2.metric("발아율",            f"{sc['germination_rate']}%")
c3.metric("초기 성장률",       f"{sc['growth_rate_mm']} mm/d")
c4.metric("환경 종합 점수",    f"{sc['env_score']}%")
c5.metric("복원 가능성 지수",  f"{badge} {ri}/100")

st.divider()

# ─────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 시간별 성장 시뮬레이션",
    "🔥 환경 조건 히트맵",
    "🌐 해역별 비교",
    "🪨 기질별 비교",
    "📊 환경 인자 분석",
])

# ─── TAB 1: Time series ───────────────────────────────────────
with tab1:
    if run_sim:
        with st.spinner("시뮬레이션 계산 중..."):
            df = simulate_time_series(env, species_sel, surface_sel, sim_days, n_spores)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            # Spore dynamics
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=df["Day"], y=df["자유 포자"],   name="자유 포자",   fill="tozeroy", line=dict(color="#4fc3f7", width=1.5)))
            fig1.add_trace(go.Scatter(x=df["Day"], y=df["정착 완료"],   name="정착 완료",   fill="tozeroy", line=dict(color="#4aad62", width=2)))
            fig1.add_trace(go.Scatter(x=df["Day"], y=df["정착 중"],     name="정착 중",     line=dict(color="#e8853c", width=1.5, dash="dot")))
            fig1.add_trace(go.Scatter(x=df["Day"], y=df["사망"],        name="사망",        line=dict(color="#e83c3c", width=1, dash="dash")))
            fig1.update_layout(
                title="포자 집단 동태 시뮬레이션",
                xaxis_title="경과 일수 (Day)", yaxis_title="포자 수 (개)",
                legend=dict(orientation="h", y=-0.25), height=380,
                margin=dict(l=50, r=20, t=50, b=60),
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col_b:
            # Growth curve
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=df["Day"], y=df["평균 엽장(mm)"],
                fill="tozeroy", line=dict(color=SPECIES_PARAMS[species_sel]["color"], width=2)))
            fig2.update_layout(
                title="평균 엽장 성장 곡선",
                xaxis_title="Day", yaxis_title="엽장 (mm)",
                height=380, margin=dict(l=50, r=20, t=50, b=60),
                showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Settlement % chart
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=df["Day"][::5], y=df["정착률(%)"][::5],
            marker_color=df["정착률(%)"][::5],
            marker_colorscale="Greens", 
        ))
        fig3.add_hline(y=sc["settlement_rate"], line_dash="dash", line_color="red",
                       annotation_text=f"예측 최종 정착률: {sc['settlement_rate']}%")
        fig3.update_layout(
            title="일별 누적 정착률 (%)",
            xaxis_title="Day", yaxis_title="정착률 (%)",
            height=260, margin=dict(l=50, r=20, t=50, b=40),
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.download_button(
            "📥 시뮬레이션 데이터 다운로드 (CSV)",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"jeju_sim_{region_sel[:2]}_{species_sel[:2]}_{sim_days}d.csv",
            mime="text/csv",
        )
    else:
        st.info("사이드바에서 파라미터를 설정하고 **▶ 시뮬레이션 실행** 버튼을 누르세요.")

# ─── TAB 2: Heatmap ──────────────────────────────────────────
with tab2:
    st.markdown("pH × 수온 조합별 포자 정착률 예측 히트맵")
    ph_range   = np.arange(7.0, 9.1, 0.2)
    temp_range = np.arange(6, 29, 2)
    heatmap_data = np.zeros((len(temp_range), len(ph_range)))
    for i, t in enumerate(temp_range):
        for j, p in enumerate(ph_range):
            e2 = {**env, "ph": p, "temp": t}
            s2 = calculate_scores(e2, species_sel, surface_sel)
            heatmap_data[i, j] = s2["settlement_rate"]

    fig_hm = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        x=[f"{p:.1f}" for p in ph_range],
        y=[f"{t}°C" for t in temp_range],
        colorscale="Greens",
        colorbar=dict(title="정착률(%)"),
        hovertemplate="pH: %{x}<br>수온: %{y}<br>정착률: %{z:.1f}%<extra></extra>",
    ))
    # Mark current
    ph_idx   = int(np.argmin(np.abs(ph_range - ph)))
    temp_idx = int(np.argmin(np.abs(temp_range - temp)))
    fig_hm.add_trace(go.Scatter(
        x=[f"{ph_range[ph_idx]:.1f}"], y=[f"{temp_range[temp_idx]}°C"],
        mode="markers+text", text=["▲ 현재"], textposition="top center",
        marker=dict(symbol="star", size=14, color="red"),
        showlegend=False,
    ))
    fig_hm.update_layout(
        title=f"{species_sel.split('(')[0].strip()} — pH × 수온 정착률 히트맵 ({surface_sel})",
        xaxis_title="pH", yaxis_title="수온 (°C)",
        height=460, margin=dict(l=60, r=20, t=60, b=60),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # Secondary: light × salinity heatmap
    light_range = np.arange(20, 550, 40)
    sal_range   = np.arange(29, 37, 0.5)
    hm2 = np.zeros((len(sal_range), len(light_range)))
    for i, s in enumerate(sal_range):
        for j, l in enumerate(light_range):
            e3 = {**env, "sal": s, "light": l}
            hm2[i, j] = calculate_scores(e3, species_sel, surface_sel)["settlement_rate"]
    fig_hm2 = go.Figure(data=go.Heatmap(
        z=hm2,
        x=[str(int(l)) for l in light_range],
        y=[f"{s:.1f}" for s in sal_range],
        colorscale="Blues", colorbar=dict(title="정착률(%)"),
        hovertemplate="광량: %{x} μmol<br>염분: %{y} PSU<br>정착률: %{z:.1f}%<extra></extra>",
    ))
    fig_hm2.update_layout(
        title="광량 × 염분 정착률 히트맵",
        xaxis_title="광량 (μmol/m²/s)", yaxis_title="염분 (PSU)",
        height=380, margin=dict(l=60, r=20, t=60, b=60),
    )
    st.plotly_chart(fig_hm2, use_container_width=True)

# ─── TAB 3: Region comparison ─────────────────────────────────
with tab3:
    rows = []
    for rname, renv in REGIONS.items():
        s = calculate_scores(renv, species_sel, surface_sel)
        rows.append({
            "해역": rname.split("(")[0].strip(),
            "pH": renv["ph"],
            "수온(°C)": renv["temp"],
            "광량": renv["light"],
            "염분(PSU)": renv["sal"],
            "DO(mg/L)": renv["do"],
            "발아율(%)": s["germination_rate"],
            "정착률(%)": s["settlement_rate"],
            "성장률(mm/d)": s["growth_rate_mm"],
            "복원지수": s["restoration_idx"],
        })
    df_r = pd.DataFrame(rows)
    st.dataframe(df_r.set_index("해역"), use_container_width=True)

    fig_r = make_subplots(
        rows=1, cols=3,
        subplot_titles=("포자 정착률 (%)", "발아율 (%)", "복원 가능성 지수"),
        shared_yaxes=False,
    )
    colors = ["#2d7a3f", "#4aad62", "#78c985", "#aadead"]
    for i, metric in enumerate(["정착률(%)", "발아율(%)", "복원지수"]):
        key = {"정착률(%)": "정착률(%)", "발아율(%)": "발아율(%)", "복원지수": "복원지수"}[metric]
        col_key = {"정착률(%)": "정착률(%)", "발아율(%)": "발아율(%)", "복원지수": "복원지수"}.get(metric, metric)
        actual_key = ["정착률(%)", "발아율(%)", "복원지수"][i]
        fig_r.add_trace(
            go.Bar(x=df_r["해역"], y=df_r[actual_key], marker_color=colors, showlegend=False),
            row=1, col=i+1,
        )
    fig_r.update_layout(height=380, margin=dict(l=40, r=20, t=60, b=40))
    st.plotly_chart(fig_r, use_container_width=True)

    # Radar comparison
    factors_list = ["pH", "수온(°C)", "광량", "염분(PSU)", "DO(mg/L)"]
    fig_radar = go.Figure()
    for _, row in df_r.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=[row[f] for f in factors_list] + [row[factors_list[0]]],
            theta=factors_list + [factors_list[0]],
            name=row["해역"], fill="toself", opacity=0.5,
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        title="해역별 환경 요인 레이더 차트",
        height=420,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ─── TAB 4: Surface comparison ────────────────────────────────
with tab4:
    surf_rows = []
    for sname, sp_params in SURFACE_PARAMS.items():
        s = calculate_scores(env, species_sel, sname)
        surf_rows.append({
            "기질": sname,
            "거칠기": round(sp_params["roughness"] * 100),
            "친수성": round(sp_params["hydrophilicity"] * 100),
            "다공성": round(sp_params["porosity"] * 100),
            "바이오필름": round(sp_params["biofilm"] * 100),
            "정착률(%)": s["settlement_rate"],
            "성장률(mm/d)": s["growth_rate_mm"],
            "복원지수": s["restoration_idx"],
        })
    df_s = pd.DataFrame(surf_rows).set_index("기질")
    st.dataframe(df_s, use_container_width=True)

    fig_s = go.Figure()
    fig_s.add_trace(go.Bar(
        x=df_s.index, y=df_s["정착률(%)"],
        name="정착률(%)", marker_color="#4aad62",
        yaxis="y",
    ))
    fig_s.add_trace(go.Scatter(
        x=df_s.index, y=df_s["성장률(mm/d)"],
        name="성장률(mm/d)", line=dict(color="#e8853c", width=2.5),
        mode="lines+markers", yaxis="y2",
    ))
    fig_s.update_layout(
        title="기질별 정착률 및 성장률 비교",
        yaxis=dict(title="정착률 (%)"),
        yaxis2=dict(title="성장률 (mm/day)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.25),
        height=420, barmode="group",
        margin=dict(l=50, r=50, t=60, b=60),
    )
    st.plotly_chart(fig_s, use_container_width=True)

    # Spider chart of surface properties
    fig_spider = go.Figure()
    cats = ["거칠기", "친수성", "다공성", "바이오필름"]
    for sname in list(SURFACE_PARAMS.keys()):
        row = df_s.loc[sname]
        fig_spider.add_trace(go.Scatterpolar(
            r=[row[c] for c in cats] + [row[cats[0]]],
            theta=cats + [cats[0]],
            name=sname, fill="toself", opacity=0.45,
        ))
    fig_spider.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="기질 물성 비교 (레이더)",
        height=440,
    )
    st.plotly_chart(fig_spider, use_container_width=True)

# ─── TAB 5: Factor analysis ───────────────────────────────────
with tab5:
    st.markdown(f"### 환경 인자별 적합도 분석 — {species_sel.split('(')[0].strip()}")
    factors = sc["factors"]

    # Bar chart of factors
    fig_f = go.Figure(go.Bar(
        x=list(factors.values()),
        y=list(factors.keys()),
        orientation="h",
        marker=dict(
            color=list(factors.values()),
            colorscale="RdYlGn",
            cmin=0, cmax=100,
            colorbar=dict(title="적합도(%)"),
        ),
        text=[f"{v}%" for v in factors.values()],
        textposition="outside",
    ))
    fig_f.add_vline(x=70, line_dash="dash", line_color="green",
                    annotation_text="기준선 70%")
    fig_f.update_layout(
        title="현재 환경 조건 인자별 적합도",
        xaxis_title="적합도 (%)", xaxis_range=[0, 115],
        height=360, margin=dict(l=100, r=60, t=50, b=40),
    )
    st.plotly_chart(fig_f, use_container_width=True)

    # Sensitivity analysis: vary each factor ±20%
    st.markdown("#### 민감도 분석 — 각 변수 ±20% 변화 시 정착률 변동")
    base_settle = sc["settlement_rate"]
    sens_data = []
    sens_map = {"ph": "pH", "temp": "수온", "light": "광량",
                "sal": "염분", "do": "DO", "N": "질소", "P": "인", "flow": "유속"}
    for key, label in sens_map.items():
        lo = {**env, key: env[key] * 0.8}
        hi = {**env, key: env[key] * 1.2}
        sens_data.append({
            "변수": label,
            "-20%": round(calculate_scores(lo, species_sel, surface_sel)["settlement_rate"] - base_settle, 1),
            "+20%": round(calculate_scores(hi, species_sel, surface_sel)["settlement_rate"] - base_settle, 1),
        })
    df_sens = pd.DataFrame(sens_data)
    fig_sens = go.Figure()
    fig_sens.add_trace(go.Bar(x=df_sens["변수"], y=df_sens["-20%"], name="-20%", marker_color="#e83c3c"))
    fig_sens.add_trace(go.Bar(x=df_sens["변수"], y=df_sens["+20%"], name="+20%", marker_color="#4aad62"))
    fig_sens.update_layout(
        title="변수 민감도 분석 (정착률 변화 %p)",
        yaxis_title="정착률 변화 (%p)", barmode="group",
        height=340, margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(fig_sens, use_container_width=True)
    st.dataframe(df_sens.set_index("변수"), use_container_width=True)

# ─────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<small>
📚 참고: 제주 해역 해조류 군집 연구 | 해조류 포자 pH/염분 영향 연구 | 갯녹음 복원 연구 | 공공데이터포털 제주 해양환경 데이터<br>
⚠️ 본 시뮬레이션은 문헌 기반 파라미터를 사용하며, 실제 현장 데이터와 병행 사용을 권장합니다.
</small>
""", unsafe_allow_html=True)
