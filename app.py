from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp


st.set_page_config(
    page_title="ŞarjAtlas | Ankara Karar Laboratuvarı",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@dataclass(frozen=True)
class Scenario:
    name: str
    traffic: float
    poi: float
    income: float
    note: str


SCENARIOS = {
    "Normal gün": Scenario("Normal gün", 1.00, 1.00, 1.00, "Dengeli günlük talep"),
    "Kış akşamı": Scenario("Kış akşamı", 1.18, 1.05, 1.04, "Soğuk hava ve akşam trafiği baskısı"),
    "Büyük etkinlik": Scenario("Büyük etkinlik", 1.10, 1.38, 1.00, "Merkez ve ilgi noktalarında talep sıçraması"),
    "Toplu taşıma kesintisi": Scenario(
        "Toplu taşıma kesintisi", 1.32, 1.08, 1.00, "Özel araç kullanımında geçici artış"
    ),
}


@st.cache_data
def demo_data() -> pd.DataFrame:
    rows = [
        ("Kızılay", 39.9208, 32.8541, 96, 99, 84, 42, 90, 82, 8.8, 10, 210),
        ("Söğütözü", 39.9108, 32.8098, 88, 89, 94, 54, 82, 91, 7.5, 12, 230),
        ("Bilkent", 39.8686, 32.7486, 66, 74, 91, 88, 78, 86, 6.9, 10, 185),
        ("Çayyolu", 39.8820, 32.6883, 71, 70, 95, 78, 75, 83, 6.4, 10, 178),
        ("Ümitköy", 39.8962, 32.7018, 74, 72, 92, 74, 76, 81, 6.1, 8, 162),
        ("Batıkent", 39.9685, 32.7308, 83, 88, 69, 63, 84, 72, 5.7, 8, 154),
        ("Eryaman", 39.9704, 32.6128, 81, 85, 73, 71, 80, 77, 5.4, 8, 150),
        ("Etimesgut", 39.9489, 32.6698, 78, 86, 67, 61, 82, 70, 5.1, 8, 146),
        ("Keçiören", 39.9801, 32.8663, 86, 98, 56, 49, 87, 64, 5.8, 8, 152),
        ("Mamak", 39.9320, 32.9080, 76, 91, 49, 58, 79, 61, 4.7, 6, 128),
        ("Yenimahalle", 39.9654, 32.8054, 79, 90, 61, 66, 85, 69, 5.3, 8, 148),
        ("Gölbaşı", 39.7904, 32.8081, 62, 52, 71, 84, 67, 78, 4.5, 6, 112),
        ("İncek", 39.8150, 32.7310, 57, 45, 89, 81, 64, 79, 4.8, 6, 118),
        ("Pursaklar", 40.0380, 32.8960, 69, 73, 57, 56, 74, 65, 4.4, 6, 116),
        ("Sincan", 39.9668, 32.5847, 75, 89, 53, 52, 77, 59, 4.9, 6, 122),
        ("Akyurt", 40.1300, 33.0860, 48, 34, 52, 79, 58, 68, 3.6, 4, 86),
        ("Kahramankazan", 40.2051, 32.6818, 52, 38, 58, 83, 61, 71, 3.9, 4, 92),
        ("Elmadağ", 39.9200, 33.2300, 45, 43, 46, 67, 55, 57, 3.4, 4, 80),
        ("Polatlı", 39.5842, 32.1472, 59, 55, 48, 72, 63, 60, 4.1, 4, 96),
        ("Beypazarı", 40.1681, 31.9210, 42, 37, 44, 76, 51, 62, 3.2, 4, 76),
    ]
    cols = [
        "region", "lat", "lon", "traffic", "population", "income", "grid_capacity",
        "accessibility", "poi_density", "land_cost_mtry", "chargers", "site_capacity"
    ]
    return pd.DataFrame(rows, columns=cols)


def normalize(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    return (series - series.min()) / span if span else pd.Series(0.0, index=series.index)


def forecast_demand(df: pd.DataFrame, scenario: Scenario, growth: int) -> pd.Series:
    base = (
        0.34 * df["traffic"] * scenario.traffic
        + 0.28 * df["population"]
        + 0.16 * df["income"] * scenario.income
        + 0.22 * df["poi_density"] * scenario.poi
    )
    return (base * (1 + growth / 100)).round(1)


def topsis(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    matrix = pd.DataFrame(
        {
            "accessibility": df["accessibility"],
            "grid_capacity": df["grid_capacity"],
            "low_land_cost": 100 - normalize(df["land_cost_mtry"]) * 100,
            "traffic": df["traffic"],
        }
    ).astype(float)
    denom = np.sqrt((matrix**2).sum(axis=0)).replace(0, 1)
    weighted = matrix.div(denom, axis=1).mul(pd.Series(weights), axis=1)
    best, worst = weighted.max(), weighted.min()
    d_best = np.sqrt(((weighted - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - worst) ** 2).sum(axis=1))
    return (d_worst / (d_best + d_worst)).fillna(0)


def distance_matrix(df: pd.DataFrame) -> np.ndarray:
    lat = np.radians(df["lat"].to_numpy())
    lon = np.radians(df["lon"].to_numpy())
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def optimize_sites(
    df: pd.DataFrame,
    budget: float,
    radius: float,
    grid_limit: float,
    min_sites: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    n = len(df)
    coverage = (distance_matrix(df) <= radius).astype(float)
    demand = df["demand"].to_numpy()
    quality = df["topsis"].to_numpy()

    # Variables: x_j = open site, y_i = demand zone covered.
    c = np.r_[-0.08 * demand.sum() * quality, -demand]
    constraints = []
    lb, ub = [], []

    for i in range(n):
        row = np.zeros(2 * n)
        row[:n] = -coverage[i]
        row[n + i] = 1
        constraints.append(row)
        lb.append(-np.inf)
        ub.append(0)

    budget_row = np.r_[df["land_cost_mtry"].to_numpy(), np.zeros(n)]
    constraints.append(budget_row)
    lb.append(-np.inf)
    ub.append(budget)

    grid_row = np.r_[df["chargers"].to_numpy(), np.zeros(n)]
    constraints.append(grid_row)
    lb.append(-np.inf)
    ub.append(grid_limit)

    count_row = np.r_[np.ones(n), np.zeros(n)]
    constraints.append(count_row)
    lb.append(min_sites)
    ub.append(np.inf)

    result = milp(
        c=c,
        integrality=np.ones(2 * n),
        bounds=Bounds(np.zeros(2 * n), np.ones(2 * n)),
        constraints=LinearConstraint(np.array(constraints), np.array(lb), np.array(ub)),
        options={"time_limit": 8},
    )
    if result.success:
        x = result.x[:n] > 0.5
        y = result.x[n:] > 0.5
        return x, y, "Optimal çözüm bulundu"
    return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), "Bu kısıtlarla uygulanabilir çözüm yok"


def map_view(df: pd.DataFrame) -> pdk.Deck:
    view = df.copy()
    view["color"] = view["selected"].map({True: [42, 211, 162, 230], False: [103, 119, 145, 145]})
    view["radius"] = np.where(view["selected"], 9000, 4500)
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=view,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="radius",
        pickable=True,
        stroked=True,
        get_line_color=[240, 253, 250],
        line_width_min_pixels=1,
    )
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=39.93, longitude=32.82, zoom=8.2, pitch=28),
        map_style=None,
        tooltip={"html": "<b>{region}</b><br/>Talep: {demand}<br/>TOPSIS: {topsis_label}<br/>Maliyet: {land_cost_mtry} M₺"},
    )


st.markdown(
    """
    <style>
    .stApp {background: radial-gradient(circle at 80% 0%, #13213a 0%, #08111f 42%, #060b14 100%);}
    [data-testid="stSidebar"] {background: #08101c; border-right: 1px solid #1c304a;}
    .hero {padding: 1.2rem 0 .7rem 0;}
    .eyebrow {color:#42d3a2; font-size:.78rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase;}
    .hero h1 {font-size:3rem; line-height:1; margin:.45rem 0; color:#f5f8ff;}
    .hero p {color:#a9b7cc; max-width:760px; font-size:1.02rem;}
    .pill {display:inline-block; padding:.25rem .6rem; border:1px solid #27435f; border-radius:99px; color:#a8bad0; margin:.15rem; font-size:.78rem;}
    [data-testid="stMetric"] {background:#0d192a; border:1px solid #1f344d; padding:1rem; border-radius:14px;}
    [data-testid="stMetricValue"] {color:#ecfff8;}
    div[data-testid="stExpander"] {border:1px solid #1f344d; border-radius:14px; background:#0b1524;}
    .insight {border-left:3px solid #42d3a2; background:#0d192a; padding:1rem 1.1rem; border-radius:0 12px 12px 0; color:#c8d5e5;}
    .demo-note {font-size:.8rem; color:#8294aa;}
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown("## ⚡ Senaryo konsolu")
    scenario_name = st.selectbox("Talep senaryosu", list(SCENARIOS), index=0)
    scenario = SCENARIOS[scenario_name]
    st.caption(scenario.note)
    growth = st.slider("EA talep büyümesi (%)", 0, 80, 25, 5)
    budget = st.slider("Yatırım bütçesi (M₺)", 12.0, 55.0, 29.0, 1.0)
    radius = st.slider("Hizmet yarıçapı (km)", 3.0, 25.0, 10.0, 1.0)
    grid_limit = st.slider("Toplam şarj ünitesi limiti", 12, 70, 42, 2)
    min_sites = st.slider("En az istasyon", 1, 6, 3)

    st.markdown("### Karar öncelikleri")
    w_access = st.slider("Erişilebilirlik", 0, 100, 35)
    w_grid = st.slider("Şebeke kapasitesi", 0, 100, 30)
    w_cost = st.slider("Düşük arazi maliyeti", 0, 100, 20)
    w_traffic = st.slider("Trafik yoğunluğu", 0, 100, 15)
    raw_weights = np.array([w_access, w_grid, w_cost, w_traffic], dtype=float)
    if raw_weights.sum() == 0:
        raw_weights[:] = 1
    raw_weights /= raw_weights.sum()
    weights = dict(zip(["accessibility", "grid_capacity", "low_land_cost", "traffic"], raw_weights))
    st.caption("Ağırlıklar otomatik olarak %100'e normalize edilir.")


df = demo_data()
df["demand"] = forecast_demand(df, scenario, growth)
df["topsis"] = topsis(df, weights)
df["topsis_label"] = df["topsis"].map(lambda x: f"{x:.3f}")
selected, covered, status = optimize_sites(df, budget, radius, grid_limit, min_sites)
df["selected"] = selected
df["covered"] = covered

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Ankara • Elektrikli ulaşım karar destek sistemi</div>
      <h1>ŞarjAtlas</h1>
      <p>Bütçeyi, şebeke kapasitesini ve kent önceliklerini değiştir. Sistem talebi tahmin etsin,
      aday bölgeleri puanlasın ve yatırım portföyünü matematiksel olarak oluştursun.</p>
      <span class="pill">Talep tahmini</span><span class="pill">TOPSIS</span>
      <span class="pill">MILP optimizasyonu</span><span class="pill">What-if analizi</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not selected.any():
    st.error(f"{status}. Bütçeyi veya şarj ünitesi limitini artırmayı deneyin.")
    st.stop()

total_demand = df["demand"].sum()
covered_demand = df.loc[df["covered"], "demand"].sum()
coverage_pct = 100 * covered_demand / total_demand
used_budget = df.loc[df["selected"], "land_cost_mtry"].sum()
used_chargers = int(df.loc[df["selected"], "chargers"].sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Önerilen istasyon", int(selected.sum()))
m2.metric("Talep kapsama", f"%{coverage_pct:.1f}")
m3.metric("Kullanılan bütçe", f"{used_budget:.1f} M₺", f"{budget-used_budget:.1f} M₺ boşluk")
m4.metric("Şarj ünitesi", used_chargers, f"limit {grid_limit}")

tab_map, tab_rank, tab_compare, tab_method = st.tabs(
    ["🗺️ Yatırım haritası", "🏁 Aday sıralaması", "🧪 Stres testi", "🔎 Modelin içi"]
)

with tab_map:
    left, right = st.columns([1.55, 1])
    with left:
        st.pydeck_chart(map_view(df), width="stretch")
        st.caption("Yeşil noktalar modelin açmayı önerdiği istasyonlardır. Noktaların üzerine gelerek ayrıntıları görebilirsiniz.")
    with right:
        st.markdown("### Önerilen yatırım portföyü")
        chosen = df.loc[df["selected"]].sort_values("topsis", ascending=False).copy()
        chosen["Neden seçildi?"] = chosen.apply(
            lambda r: (
                "yüksek erişilebilirlik" if r["accessibility"] >= 80 else
                "güçlü şebeke" if r["grid_capacity"] >= 75 else
                "bölgesel kapsama"
            ), axis=1
        )
        display = chosen[["region", "demand", "topsis", "land_cost_mtry", "chargers", "Neden seçildi?"]].rename(
            columns={"region": "Bölge", "demand": "Talep", "topsis": "TOPSIS", "land_cost_mtry": "Maliyet", "chargers": "Ünite"}
        )
        st.dataframe(display, hide_index=True, width="stretch", column_config={"TOPSIS": st.column_config.NumberColumn(format="%.3f")})
        top = chosen.iloc[0]
        st.markdown(
            f"<div class='insight'><b>Karar notu:</b> {top['region']}, seçilen bölgeler içinde "
            f"en yüksek TOPSIS puanına ({top['topsis']:.3f}) sahip. Portföy yalnızca puana göre değil, "
            "diğer talep noktalarını kapsama etkisine göre birlikte optimize edildi.</div>",
            unsafe_allow_html=True,
        )

with tab_rank:
    ranked = df.sort_values("topsis", ascending=False).reset_index(drop=True)
    ranked["Sıra"] = ranked.index + 1
    ranked["Karar"] = np.where(ranked["selected"], "AÇ", "BEKLET")
    st.bar_chart(ranked.set_index("region")["topsis"], color="#42d3a2", horizontal=True)
    st.dataframe(
        ranked[["Sıra", "region", "topsis", "demand", "grid_capacity", "land_cost_mtry", "Karar"]].rename(
            columns={"region": "Bölge", "topsis": "TOPSIS", "demand": "Tahmini talep", "grid_capacity": "Şebeke", "land_cost_mtry": "Maliyet (M₺)"}
        ),
        hide_index=True,
        width="stretch",
        column_config={"TOPSIS": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")},
    )

with tab_compare:
    st.markdown("### Senaryo değişince plan ne kadar dayanıklı?")
    comparison = []
    for name, item in SCENARIOS.items():
        temp = demo_data()
        temp["demand"] = forecast_demand(temp, item, growth)
        temp["topsis"] = topsis(temp, weights)
        sx, sy, _ = optimize_sites(temp, budget, radius, grid_limit, min_sites)
        pct = 100 * temp.loc[sy, "demand"].sum() / temp["demand"].sum() if sx.any() else 0
        comparison.append({"Senaryo": name, "Kapsama (%)": round(pct, 1), "İstasyon": int(sx.sum()), "Portföy": ", ".join(temp.loc[sx, "region"])})
    comp = pd.DataFrame(comparison)
    st.line_chart(comp.set_index("Senaryo")["Kapsama (%)"], color="#42d3a2")
    st.dataframe(comp, hide_index=True, width="stretch")
    spread = comp["Kapsama (%)"].max() - comp["Kapsama (%)"].min()
    st.info(f"Dayanıklılık göstergesi: Senaryolar arasındaki kapsama farkı {spread:.1f} yüzde puan.")

with tab_method:
    st.markdown("### Tek ekranda üç yöntem")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1 · Talep tahmini**\n\nTrafik, nüfus, gelir ve ilgi noktası yoğunluğu senaryoya göre bir talep endeksine dönüştürülür.")
    c2.markdown("**2 · Çok kriterli sıralama**\n\nErişilebilirlik, şebeke, maliyet ve trafik kriterleri normalize edilerek TOPSIS yakınlık puanı üretilir.")
    c3.markdown("**3 · Matematiksel seçim**\n\nİkili karar değişkenli MILP; bütçe ve şebeke limitleri altında kapsanan talebi ve bölge kalitesini maksimize eder.")
    with st.expander("Optimizasyon modelini göster"):
        st.latex(r"\max \; \sum_i d_i y_i + \lambda \sum_j q_j x_j")
        st.latex(r"y_i \leq \sum_j a_{ij}x_j \quad \forall i")
        st.latex(r"\sum_j c_jx_j \leq B, \quad \sum_j u_jx_j \leq G, \quad x_j,y_i\in\{0,1\}")
        st.caption("d: talep, q: TOPSIS puanı, a: kapsama ilişkisi, c: maliyet, u: ünite sayısı, B: bütçe, G: şebeke/ünite limiti")
    st.warning("Bu sürüm yöntem gösterimi için sentetik demo verisi kullanır. Akademik sonuç üretmeden önce resmi/verifiye veri setleriyle değiştirilmelidir.")

export = df.loc[df["selected"], ["region", "lat", "lon", "demand", "topsis", "land_cost_mtry", "chargers"]].copy()
export["scenario"] = scenario_name
csv_buffer = io.StringIO()
export.to_csv(csv_buffer, index=False)
st.download_button(
    "⬇️ Seçilen portföyü CSV indir",
    csv_buffer.getvalue().encode("utf-8-sig"),
    file_name="sarjatlas_yatirim_portfoyu.csv",
    mime="text/csv",
)
st.markdown("<p class='demo-note'>ŞarjAtlas · TÜBİTAK 2209-A proje fikri için karar destek prototipi · Demo veri</p>", unsafe_allow_html=True)
