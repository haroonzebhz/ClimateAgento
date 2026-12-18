"""ClimateScope-AI: free-first climate intelligence prototype.
Run: streamlit run app.py

Uses public NASA APIs. Daily NASA POWER data are not instantaneous satellite
measurements. Anomalies are statistical indicators, not proof of climate change.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, TypedDict
import math
import io
import re
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_NAME = "ClimateScope-AI"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
EONET_URL = "https://eonet.gsfc.nasa.gov/api/v3/events"
GIBS_WMS_URL = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
TIMEOUT = 40
PARAMETERS = "T2M,PRECTOTCORR,RH2M,WS10M"
VARIABLES = {
    "T2M": ("Air temperature", "°C", "higher"),
    "PRECTOTCORR": ("Precipitation", "mm/day", "lower"),
    "RH2M": ("Relative humidity", "%", "higher"),
    "WS10M": ("Wind speed", "m/s", "higher"),
}

st.set_page_config(page_title=APP_NAME, page_icon="🌍", layout="wide")

# Small, transparent knowledge base. For a research-grade deployment, expand
# this with reviewed local adaptation plans, IPCC chapters and metadata.
KNOWLEDGE = [
    {"topic":"Heat adaptation", "text":"Heat risk can be reduced through heat-health action plans, public cooling spaces, shade trees, cool roofs, drinking-water access, heat alerts and protection for outdoor workers. Prioritize older adults, children, people with existing health needs and communities with limited cooling access. Evaluate local heat exposure and vulnerability before choosing interventions.", "source":"WHO heat and health: https://www.who.int/news-room/fact-sheets/detail/climate-change-heat-and-health"},
    {"topic":"Urban flooding", "text":"Urban flood adaptation can include restoring wetlands, protecting floodplains, improving drainage maintenance, permeable surfaces, rain gardens, early-warning communication and risk-informed land-use planning. Flood risk depends on rainfall, river levels, terrain, drainage, soil saturation and exposure; rainfall data alone cannot predict a flood.", "source":"IPCC Sixth Assessment: https://www.ipcc.ch/assessment-report/ar6/"},
    {"topic":"Drought and water security", "text":"Drought resilience can include water-use efficiency, leakage reduction, rainwater harvesting where suitable, watershed restoration, drought-tolerant crop varieties, soil-moisture conservation and locally agreed water plans. Assess rainfall over multiple seasons alongside soil moisture, streamflow, groundwater and agricultural impacts.", "source":"FAO climate-smart agriculture: https://www.fao.org/climate-smart-agriculture/en/"},
    {"topic":"Agriculture and changing rainfall", "text":"Climate-resilient agriculture can use locally tested crop calendars, diversified crops, soil cover, efficient irrigation, weather-informed planting and extension services. Recommendations must be adapted to local soils, crops, water availability and farmer needs; a global gridded dataset is not a farm-level measurement.", "source":"FAO climate-smart agriculture: https://www.fao.org/climate-smart-agriculture/en/"},
    {"topic":"Wildfire and ecosystems", "text":"Ecosystem resilience measures include protecting native vegetation, restoring degraded landscapes, managing fuel loads through locally approved ecological practices, monitoring vegetation stress and communicating smoke risks. Satellite event detections can be incomplete and should be checked against local authorities.", "source":"NASA Earth Observatory: https://earthobservatory.nasa.gov/"},
    {"topic":"Climate data interpretation", "text":"Weather describes short-term atmospheric conditions while climate describes long-term patterns and statistics. A short period or isolated extreme does not establish a climate trend. Use consistent datasets, a clearly stated baseline, seasonal comparisons, quality checks and uncertainty. Attribution of a specific event requires formal scientific analysis.", "source":"NASA Climate: https://climate.nasa.gov/"},
    {"topic":"Climate monitoring and uncertainty", "text":"Earth-observation products differ in spatial resolution, temporal coverage, latency, uncertainty and measured variables. Some NASA POWER meteorological data are model and assimilation products rather than direct local station observations. Display units, source, dates, missing values and caveats alongside results.", "source":"NASA POWER documentation: https://power.larc.nasa.gov/docs/"},
]

@st.cache_resource
def rag_index():
    docs = [f"{d['topic']}. {d['text']}" for d in KNOWLEDGE]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform(docs)
    return vec, matrix

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    vec, matrix = rag_index()
    scores = cosine_similarity(vec.transform([query]), matrix).ravel()
    ids = np.argsort(scores)[::-1][:k]
    return [{**KNOWLEDGE[i], "score": float(scores[i])} for i in ids if scores[i] > 0]

# KAG: explicit, inspectable concept relationships (not a trained knowledge graph).
GRAPH = {
    "temperature": ["heat exposure", "urban heat island", "seasonal baseline"],
    "precipitation": ["drought", "flooding", "water security", "crop calendar"],
    "drought": ["rainfall deficit", "soil moisture", "agriculture"],
    "flood": ["heavy rainfall", "drainage", "floodplain exposure"],
    "wildfire": ["vegetation stress", "dry conditions", "smoke exposure"],
    "humidity": ["heat stress", "evapotranspiration"],
    "wind": ["storm conditions", "wind exposure"],
}

def graph_context(question: str) -> list[str]:
    q = question.lower()
    return [f"{node} → {neighbor}" for node, neighbors in GRAPH.items() if node in q
            for neighbor in neighbors]


def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Simple beginner-friendly text chunker for uploaded reference documents."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        # Prefer ending at a sentence/space boundary when practical.
        if end < len(clean):
            boundary = clean.rfind(". ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def read_uploaded_reference(uploaded_file) -> list[dict[str, str]]:
    """Extract text from TXT/MD/PDF uploads; preserve a simple source label."""
    name = uploaded_file.name
    raw = uploaded_file.getvalue()
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError(f"{name} is larger than the 10 MB per-file limit.")
    pages = []
    suffix = name.lower().rsplit(".", 1)[-1]
    if suffix in ("txt", "md"):
        pages.append((raw.decode("utf-8", errors="replace"), name))
    elif suffix == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            for page_number, page in enumerate(reader.pages, start=1):
                pages.append((page.extract_text() or "", f"{name}, page {page_number}"))
        except Exception as exc:
            raise ValueError(f"Could not read {name}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported file type for {name}. Use PDF, TXT or MD.")
    result = []
    for page_text, source in pages:
        for index, chunk in enumerate(split_into_chunks(page_text)):
            result.append({
                "topic": f"Uploaded reference: {name}",
                "text": chunk,
                "source": source,
                "chunk": str(index + 1),
            })
    return result


def retrieve_with_uploads(query: str, uploaded_docs: list[dict[str, str]], k: int = 5):
    """Retrieve from built-in climate notes plus user-uploaded references."""
    docs = [
        {"topic": d["topic"], "text": d["text"], "source": d["source"]}
        for d in KNOWLEDGE
    ] + uploaded_docs
    if not docs:
        return []
    corpus = [f"{d['topic']}. {d['text']}" for d in docs]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    order = np.argsort(scores)[::-1][:k]
    return [{**docs[i], "score": float(scores[i])} for i in order if scores[i] > 0]


class ClimateAgentState(TypedDict, total=False):
    question: str
    data_summary: str
    event_summary: str
    research_docs: list[dict[str, Any]]
    graph_links: list[str]
    adaptation_summary: str
    final_report: str


def run_langgraph_agents(question: str, climate_df: pd.DataFrame,
                         event_df: pd.DataFrame, uploaded_docs: list[dict[str, str]]):
    """Run a transparent, sequential specialist-agent workflow with LangGraph."""
    from langgraph.graph import StateGraph, START, END
    def data_agent(state: ClimateAgentState):
        if climate_df.empty:
            summary = "No climate observations available."
        else:
            parts = [f"{len(climate_df)} daily records available."]
            for code, (label, unit, _) in VARIABLES.items():
                if code in climate_df and climate_df[code].notna().any():
                    parts.append(f"{label}: mean {climate_df[code].mean():.2f} {unit}.")
            summary = " ".join(parts)
        return {"data_summary": summary}

    def event_agent(state: ClimateAgentState):
        summary = (
            f"{len(event_df)} EONET event records match the selected event search."
            if not event_df.empty else
            "No matching geolocated EONET event records were found."
        )
        return {"event_summary": summary}

    def research_agent(state: ClimateAgentState):
        docs = retrieve_with_uploads(state["question"], uploaded_docs, 5)
        return {"research_docs": docs, "graph_links": graph_context(state["question"])}

    def adaptation_agent(state: ClimateAgentState):
        docs = state.get("research_docs", [])
        evidence_lines = [
            f"- {d['topic']}: {d['text']} Source: {d['source']}"
            for d in docs
        ]
        report = (
            "This is a screening-level interpretation, not a forecast or causal attribution.\\n\\n"
            f"Climate observations: {state.get('data_summary', 'Unavailable')}\\n\\n"
            f"Environmental events: {state.get('event_summary', 'Unavailable')}\\n\\n"
            "Relevant retrieved evidence:\\n"
            + ("\n".join(evidence_lines) if evidence_lines else
               "No close evidence match was found. Try a more specific question or upload a reference document.")
            + "\\n\\nPossible next step: verify the observation with local station records, "
              "a multi-year seasonal baseline, and relevant local adaptation plans before acting."
        )
        return {"adaptation_summary": report, "final_report": report}

    graph = StateGraph(ClimateAgentState)
    graph.add_node("climate_data_agent", data_agent)
    graph.add_node("event_monitor_agent", event_agent)
    graph.add_node("research_rag_agent", research_agent)
    graph.add_node("adaptation_coordinator", adaptation_agent)
    graph.add_edge(START, "climate_data_agent")
    graph.add_edge("climate_data_agent", "event_monitor_agent")
    graph.add_edge("event_monitor_agent", "research_rag_agent")
    graph.add_edge("research_rag_agent", "adaptation_coordinator")
    graph.add_edge("adaptation_coordinator", END)
    workflow = graph.compile()
    return workflow.invoke({"question": question})

@st.cache_data(ttl=3600, show_spinner=False)
def power_daily(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {"parameters": PARAMETERS, "community": "AG", "longitude": lon,
              "latitude": lat, "start": start, "end": end, "format": "JSON",
              "time-standard": "UTC"}
    r = requests.get(POWER_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    payload = r.json()
    values = payload.get("properties", {}).get("parameter", {})
    if not values:
        raise ValueError("NASA POWER returned no observations. Try another date range or location.")
    df = pd.DataFrame({k: pd.Series(v) for k, v in values.items()}).reset_index(names="date")
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce").replace(-999, np.nan)
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

@st.cache_data(ttl=3600, show_spinner=False)

@st.cache_data(ttl=3600, show_spinner=False)
def gibs_true_color(image_day: date):
    """Fetch the latest available MODIS Terra true-colour image."""
    from datetime import timedelta

    for offset in range(15):
        requested_day = image_day - timedelta(days=offset)

        params = {
            "SERVICE": "WMS",
            "REQUEST": "GetMap",
            "VERSION": "1.1.1",
            "LAYERS": "MODIS_Terra_CorrectedReflectance_TrueColor",
            "STYLES": "",
            "FORMAT": "image/png",
            "SRS": "EPSG:4326",
            "BBOX": "-180,-90,180,90",
            "WIDTH": "1200",
            "HEIGHT": "600",
            "TIME": requested_day.isoformat(),
        }

        response = requests.get(
            GIBS_WMS_URL,
            params=params,
            timeout=TIMEOUT
        )
        response.raise_for_status()

        content_type = response.headers.get(
            "content-type", ""
        ).lower()

        if content_type.startswith("image/"):
            return response.content, requested_day

    raise ValueError(
        "No usable satellite image was returned "
        "for the selected date or the previous 14 days."
    )


#def gibs_true_color(image_day: date) -> bytes:
    #"""Fetch global MODIS Terra true-colour imagery from NASA GIBS WMS."""
    #params = {"SERVICE":"WMS", "REQUEST":"GetMap", "VERSION":"1.1.1",
              #"LAYERS":"MODIS_Terra_CorrectedReflectance_TrueColor", "STYLES":"",
              #"FORMAT":"image/jpeg", "SRS":"EPSG:4326", "BBOX":"-180,-90,180,90",
              #"WIDTH":"1200", "HEIGHT":"600", "TIME":image_day.isoformat()}
    #response = requests.get(GIBS_WMS_URL, params=params, timeout=TIMEOUT)
    #response.raise_for_status()
    #if "image" not in response.headers.get("content-type", "").lower():
       # raise ValueError("NASA GIBS did not return an image for this date/product.")
    #return response.content

@st.cache_data(ttl=1800, show_spinner=False)
def eonet_events(days: int = 365, limit: int = 500) -> list[dict[str, Any]]:
    r = requests.get(EONET_URL, params={"status":"open", "days":days, "limit":limit}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json().get("events", [])

def add_seasonal_anomalies(current: pd.DataFrame, historical: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    """Compare each observation with historical values within +/- window DOY.
    Circular day-of-year distance avoids a discontinuity at New Year.
    """
    out = current.copy()
    hist = historical.copy()
    hist["doy"] = hist["date"].dt.dayofyear
    out["doy"] = out["date"].dt.dayofyear
    for col in VARIABLES:
        if col not in hist or col not in out:
            continue
        baseline_mean, baseline_std, baseline_n, anomaly, zscore = [], [], [], [], []
        h = hist[["doy", col]].dropna()
        for _, row in out.iterrows():
            doy = int(row["doy"])
            distance = np.minimum(np.abs(h["doy"] - doy), 366 - np.abs(h["doy"] - doy))
            sample = h.loc[distance <= window, col]
            mean = sample.mean() if len(sample) else np.nan
            std = sample.std(ddof=1) if len(sample) > 1 else np.nan
            val = row[col]
            baseline_mean.append(mean)
            baseline_std.append(std)
            baseline_n.append(int(sample.count()))
            anomaly.append(val - mean if pd.notna(val) and pd.notna(mean) else np.nan)
            zscore.append((val - mean) / std if pd.notna(val) and pd.notna(mean) and pd.notna(std) and std > 0 else np.nan)
        out[f"{col}_baseline"] = baseline_mean
        out[f"{col}_baseline_std"] = baseline_std
        out[f"{col}_baseline_n"] = baseline_n
        out[f"{col}_anomaly"] = anomaly
        out[f"{col}_z"] = zscore
    return out.drop(columns=["doy"])

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * radius * math.asin(math.sqrt(a))

def event_coordinates(event: dict[str, Any]):
    if not event.get("geometry"):
        return None
    geom = event["geometry"][-1]
    coords = geom.get("coordinates")
    if not coords:
        return None
    # EONET GeoJSON coordinates are longitude, latitude. For polygons use
    # the mean of the outer ring as a rough display/proximity representative.
    if geom.get("type") == "Point" and len(coords) >= 2:
        return float(coords[1]), float(coords[0])
    if geom.get("type") == "Polygon" and coords and coords[0]:
        ring = coords[0]
        return float(np.mean([p[1] for p in ring])), float(np.mean([p[0] for p in ring]))
    return None

def investigate_events(events: list[dict[str, Any]], lat: float, lon: float, radius_km: int) -> pd.DataFrame:
    rows = []
    for e in events:
        loc = event_coordinates(e)
        dist = haversine_km(lat, lon, *loc) if loc else np.nan
        cats = ", ".join(c.get("title", "") for c in e.get("categories", []))
        geom_date = e.get("geometry", [{}])[-1].get("date", "") if e.get("geometry") else ""
        rows.append({"Event":e.get("title", "Untitled"), "Category":cats,
                     "Latest geometry date":geom_date, "Distance (km)":round(dist, 1) if pd.notna(dist) else np.nan,
                     "Description":e.get("description") or "No description supplied.",
                     "Event page":e.get("link", "")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df[df["Distance (km)"].isna() | (df["Distance (km)"] <= radius_km)].sort_values("Distance (km)", na_position="last")

def adaptation_insights(anomaly_df: pd.DataFrame, events_df: pd.DataFrame) -> list[dict[str, str]]:
    insights = []
    if not anomaly_df.empty:
        for code, (label, unit, _) in VARIABLES.items():
            zcol, acol = f"{code}_z", f"{code}_anomaly"
            if zcol not in anomaly_df:
                continue
            valid = anomaly_df.dropna(subset=[zcol])
            if valid.empty:
                continue
            unusual = valid.loc[valid[zcol].abs().idxmax()]
            z = float(unusual[zcol]); a = float(unusual[acol])
            if abs(z) >= 2:
                direction = "above" if z > 0 else "below"
                if code == "T2M" and z > 0:
                    action = "Review local heat-health plans, shade and cooling access, drinking-water access, and protections for people working outdoors."
                    evidence = retrieve("heat adaptation and high temperature exposure")
                elif code == "PRECTOTCORR" and z < 0:
                    action = "Review seasonal water availability, leakage reduction, soil-moisture monitoring and locally appropriate drought plans."
                    evidence = retrieve("drought water security adaptation and rainfall deficit")
                elif code == "PRECTOTCORR" and z > 0:
                    action = "Review drainage maintenance, floodplain exposure and local rainfall/river warning information; rainfall alone is not a flood forecast."
                    evidence = retrieve("urban flooding adaptation and heavy precipitation")
                else:
                    action = "Check the observation against local records and monitor related variables before deciding on an intervention."
                    evidence = retrieve(label + " climate monitoring adaptation")
                insights.append({"title":f"Unusual {label.lower()} observation",
                    "finding":f"Largest seasonal standardized departure: {a:+.2f} {unit} ({z:+.2f} standard deviations) on {unusual['date'].date()}, relative to the selected historical period.",
                    "action":action, "source":evidence[0]["source"] if evidence else "NASA POWER documentation: https://power.larc.nasa.gov/docs/"})
    if events_df is not None and not events_df.empty:
        insights.append({"title":"Environmental event context",
            "finding":f"NASA EONET returned {len(events_df)} open event records within the selected search radius or without usable coordinates.",
            "action":"Open individual event records and compare their dates and locations with local observations. Confirm any hazard information with the responsible local authority.",
            "source":"NASA EONET API: https://eonet.gsfc.nasa.gov/docs/v3"})
    if not insights:
        insights.append({"title":"No strong statistical anomaly detected",
            "finding":"The selected observations did not contain a seasonal z-score of magnitude 2 or greater, or there were too few historical samples.",
            "action":"Continue monitoring and use multi-year, quality-controlled observations. Lack of a detected anomaly does not mean there is no climate risk.",
            "source":"NASA POWER documentation: https://power.larc.nasa.gov/docs/"})
    return insights

# ----------------------------- Sidebar -------------------------------------
st.title("🌍 ClimateScope-AI")
st.caption("Free-first climate intelligence • NASA data • seasonal anomaly detection • historical comparison • evidence-led adaptation")
with st.sidebar:
    st.header("Study area")
    place = st.text_input("Location name", "Rawalpindi, Pakistan")
    lat = st.number_input("Latitude", -90.0, 90.0, 33.5651, 0.0001, format="%.4f")
    lon = st.number_input("Longitude", -180.0, 180.0, 73.0169, 0.0001, format="%.4f")
    st.caption("POWER grid data are not a street-level weather-station reading.")
    st.divider()
    end_default = date.today() - timedelta(days=3)
    end_date = st.date_input("Analysis end date", value=end_default, max_value=end_default)
    period = st.selectbox("Recent analysis window", [30, 90, 180, 365], index=1, format_func=lambda x:f"Last {x} days")
    baseline_start, baseline_end = st.slider("Historical baseline years", 1981, 2024, (2001, 2020))
    radius = st.select_slider("Event search radius", options=[100, 250, 500, 1000, 2000], value=500, format_func=lambda x:f"{x:,} km")
    refresh = st.button("Refresh NASA data", type="primary", use_container_width=True)
    st.caption("Data are cached to reduce repeat API requests. Use refresh to request the selected data again.")

analysis_start = end_date - timedelta(days=period-1)
hist_start = date(baseline_start, 1, 1)
hist_end = date(baseline_end, 12, 31)
if baseline_end >= analysis_start.year:
    st.error("Choose a historical baseline that ends before the analysis period.")
    st.stop()

# Clear Streamlit cache only when explicitly requested.
if refresh:
    power_daily.clear()
    eonet_events.clear()

with st.spinner("Loading NASA POWER observations and NASA EONET event metadata…"):
    try:
        current = power_daily(float(lat), float(lon), analysis_start.strftime("%Y%m%d"), end_date.strftime("%Y%m%d"))
        historical = power_daily(float(lat), float(lon), hist_start.strftime("%Y%m%d"), hist_end.strftime("%Y%m%d"))
        events = eonet_events()
    except Exception as exc:
        st.error(f"Could not retrieve data: {exc}")
        st.info("Check your internet connection, coordinates, date range, or NASA service availability. Then try Refresh NASA data.")
        st.stop()

if current.empty or historical.empty:
    st.warning("NASA returned insufficient data for this selection.")
    st.stop()

analysis = add_seasonal_anomalies(current, historical)
events_near = investigate_events(events, float(lat), float(lon), int(radius))
insights = adaptation_insights(analysis, events_near)

# ----------------------------- Dashboard ----------------------------------
st.subheader(f"Climate intelligence dashboard — {place}")
st.caption(f"{lat:.4f}, {lon:.4f} • Analysis: {analysis_start} to {end_date} • Baseline: {baseline_start}–{baseline_end}")
latest = current.iloc[-1]
cols = st.columns(4)
for col, code in zip(cols, ["T2M", "PRECTOTCORR", "RH2M", "WS10M"]):
    label, unit, _ = VARIABLES[code]
    value = latest.get(code, np.nan)
    col.metric(label, f"{value:.1f} {unit}" if pd.notna(value) else "N/A")

monitor_tab, anomaly_tab, event_tab, imagery_tab, adaptation_tab, assistant_tab, about_tab = st.tabs([
    "📊 Monitor", "📉 Anomalies & baseline", "🌪️ Event investigation", "🛰️ Satellite imagery", "🌱 Adaptation insights", "🤖 Research assistant", "ℹ️ Method & sources"])

with monitor_tab:
    st.subheader("Recent climate indicators")
    choices = st.multiselect("Indicators to plot", list(VARIABLES), default=["T2M", "PRECTOTCORR"], format_func=lambda c:f"{VARIABLES[c][0]} ({VARIABLES[c][1]})")
    if choices:
        plot = current[["date"] + choices].melt("date", var_name="Variable", value_name="Value")
        plot["Variable"] = plot["Variable"].map({k:f"{v[0]} ({v[1]})" for k,v in VARIABLES.items()})
        st.plotly_chart(px.line(plot, x="date", y="Value", color="Variable", title="Daily NASA POWER observations"), use_container_width=True)
    st.info("These are daily gridded meteorological estimates/analysis-ready data, not instantaneous satellite images or a local station feed.")
    st.download_button("Download recent observations CSV", current.to_csv(index=False).encode(), "recent_climate_observations.csv", "text/csv")

with anomaly_tab:
    st.subheader("Seasonal baseline comparison")
    st.write(f"Each day is compared with historical observations within ±15 calendar days, using {baseline_start}–{baseline_end} as the reference period.")
    code = st.selectbox("Indicator", list(VARIABLES), format_func=lambda c:f"{VARIABLES[c][0]} ({VARIABLES[c][1]})", key="anomaly_variable")
    label, unit, _ = VARIABLES[code]
    baseline_col, anomaly_col, z_col = f"{code}_baseline", f"{code}_anomaly", f"{code}_z"
    chart = analysis[["date", code, baseline_col]].rename(columns={code:"Observed", baseline_col:"Seasonal baseline"}).melt("date", var_name="Series", value_name="Value")
    st.plotly_chart(px.line(chart, x="date", y="Value", color="Series", title=f"{label}: observed versus seasonal baseline"), use_container_width=True)
    a = analysis[["date", anomaly_col, z_col]].dropna()
    if not a.empty:
        st.plotly_chart(px.bar(a, x="date", y=anomaly_col, title=f"Departure from baseline ({unit})"), use_container_width=True)
        flags = analysis.dropna(subset=[z_col]).copy()
        flags["Flag"] = np.where(flags[z_col].abs() >= 2, "Unusual (|z| ≥ 2)", "Within 2 standard deviations")
        st.dataframe(flags[["date", code, baseline_col, anomaly_col, z_col, f"{code}_baseline_n", "Flag"]].sort_values(z_col, key=lambda s:s.abs(), ascending=False), use_container_width=True)
        count = int((a[z_col].abs() >= 2).sum())
        st.metric("Observations with |z-score| ≥ 2", count)
    else:
        st.warning("Not enough historical variability data to calculate standardized anomalies.")
    st.caption("A z-score is a statistical screening tool. The ±2 threshold is a simple flag, not a formal climate-extreme definition or attribution result.")
    st.download_button("Download anomaly analysis CSV", analysis.to_csv(index=False).encode(), "climate_anomaly_analysis.csv", "text/csv")

with event_tab:
    st.subheader("NASA EONET environmental event investigation")
    st.write(f"Showing open event records within approximately {radius:,} km of the selected point, plus records without usable coordinates.")
    if events_near.empty:
        st.info("No matching open EONET records were returned for this search.")
    else:
        display = events_near.drop(columns=["Description"])
        st.dataframe(display, use_container_width=True, column_config={"Event page":st.column_config.LinkColumn("Event page")})
        chosen = st.selectbox("Investigate an event", events_near["Event"].tolist())
        selected = events_near[events_near["Event"] == chosen].iloc[0]
        st.markdown(f"**Category:** {selected['Category'] or 'Not specified'}")
        st.write(selected["Description"])
        if selected["Event page"]:
            st.markdown(f"[Open NASA EONET event record]({selected['Event page']})")
    st.caption("Distance for polygon events is approximated using the mean of the outer-ring coordinates. EONET is a curated global event feed, not a complete local hazard service or warning system.")
    st.download_button("Download event investigation CSV", events_near.to_csv(index=False).encode(), "nearby_environmental_events.csv", "text/csv")

with imagery_tab:
    
with imagery_tab:
    st.subheader("NASA satellite imagery")

    st.write(
        "Explore NASA MODIS Terra true-colour satellite imagery."
    )

    image_day = st.date_input(
        "Select satellite image date",
        value=date.today() - timedelta(days=10),
        max_value=date.today(),
        key="gibs_day"
    )

    try:
        with st.spinner(
            "Loading satellite imagery from NASA GIBS..."
        ):
            image_bytes, actual_day = gibs_true_color(image_day)

        st.image(
            image_bytes,
            caption=(
                f"NASA MODIS Terra True Colour | "
                f"Available image date: {actual_day}"
            ),
            use_container_width=True
        )

        st.success(
            f"Satellite imagery successfully loaded: {actual_day}"
        )

    except Exception as exc:
        st.error(f"NASA imagery could not be loaded: {exc}")

    st.markdown(
        "[Explore more satellite imagery in NASA Worldview]"
        "(https://worldview.earthdata.nasa.gov/)"
    )

    # st.subheader("NASA GIBS satellite imagery")
    # image_day = st.date_input("Satellite image date", value=date.today()-timedelta(days=5), max_value=date.today(), key="gibs_day")
    # st.caption("MODIS Terra true-colour imagery. The most recent available image depends on satellite acquisition and processing latency.")
    # if st.button("Load NASA satellite image"):
    #     try:
    #         with st.spinner("Requesting imagery from NASA GIBS…"):
    #             image_bytes = gibs_true_color(image_day)
    #         st.image(image_bytes, caption=f"NASA GIBS MODIS Terra true colour — {image_day}", use_container_width=True)
    #     except Exception as exc:
    #         st.warning(f"Imagery unavailable for this date/product: {exc}")
    #         st.markdown("[Explore NASA Worldview](https://worldview.earthdata.nasa.gov/)")
    # else:
    #     st.markdown("[Explore NASA Worldview](https://worldview.earthdata.nasa.gov/)")

with adaptation_tab:
    st.subheader("Evidence-backed adaptation insights")
    st.write("These are screening suggestions linked to retrieved scientific guidance. They are not an engineering design, official warning or site-specific risk assessment.")
    for item in insights:
        with st.container(border=True):
            st.markdown(f"**{item['title']}**")
            st.write(item["finding"])
            st.markdown("**Possible adaptation action**")
            st.write(item["action"])
            st.caption("Evidence: " + item["source"])
    st.markdown("#### Retrieved knowledge base")
    for doc in retrieve("climate adaptation for heat rainfall drought flood agriculture", 5):
        with st.expander(doc["topic"]):
            st.write(doc["text"])
            st.write("Source:", doc["source"])

with assistant_tab:
    st.subheader("Climate research assistant — local RAG + LangGraph agents")
    st.write(
        "Ask a question and optionally upload trusted climate reports. "
        "The app extracts text, splits it into chunks, retrieves relevant passages, "
        "and passes the evidence through specialist agents."
    )
    uploads = st.file_uploader(
        "Add reference documents (optional)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Use public scientific reports, local adaptation plans or research notes. Maximum 10 MB per file.",
    )
    uploaded_docs = []
    if uploads:
        for uploaded in uploads:
            try:
                uploaded_docs.extend(read_uploaded_reference(uploaded))
            except Exception as exc:
                st.warning(str(exc))
        st.success(f"Prepared {len(uploaded_docs)} searchable text chunks from your uploaded documents.")
    question = st.text_area(
        "Ask a climate question",
        placeholder="Example: What evidence should a city review before planning for extreme heat?",
        height=90,
        key="agent_question",
    )
    if st.button("Run climate research agents", type="primary", key="run_langgraph"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                from langgraph.graph import StateGraph, START, END
                with st.spinner("LangGraph is coordinating the climate, event, research and adaptation agents…"):
                    result = run_langgraph_agents(question, current, events_near, uploaded_docs)
                st.session_state["climate_agent_result"] = result
                st.session_state["climate_agent_error"] = None
            except ImportError:
                st.session_state["climate_agent_error"] = (
                    "LangGraph is not installed. Run: pip install -r requirements.txt"
                )
            except Exception as exc:
                st.session_state["climate_agent_error"] = str(exc)

    if st.session_state.get("climate_agent_error"):
        st.error(st.session_state["climate_agent_error"])
    result = st.session_state.get("climate_agent_result")
    if result:
        st.markdown("### Coordinated evidence report")
        st.write(result.get("final_report", "No report was produced."))
        with st.expander("Agent outputs and retrieved evidence", expanded=True):
            st.markdown("**Climate Data Agent**")
            st.write(result.get("data_summary", ""))
            st.markdown("**Event Monitoring Agent**")
            st.write(result.get("event_summary", ""))
            st.markdown("**RAG Research Agent — retrieved passages**")
            docs = result.get("research_docs", [])
            if docs:
                for doc in docs:
                    st.markdown(f"**{doc['topic']}** (relevance score: {doc['score']:.3f})")
                    st.write(doc["text"])
                    st.caption("Source: " + doc["source"])
            else:
                st.info("No relevant passages found in the built-in or uploaded knowledge sources.")
            st.markdown("**KAG related concepts**")
            links = result.get("graph_links", [])
            st.write(" · ".join(links) if links else "No direct concept-graph matches.")
            st.markdown("**Adaptation Coordinator**")
            st.write(result.get("adaptation_summary", ""))
        st.download_button(
            "Download evidence report",
            data=result.get("final_report", "").encode("utf-8"),
            file_name="climatescope_evidence_report.txt",
            mime="text/plain",
        )
    st.info(
        "Privacy note: uploaded documents are processed in this Streamlit session and are not "
        "added to a permanent database by this prototype. Do not upload confidential or personal documents."
    )

with about_tab:
    st.subheader("How the intelligence pipeline works")
    st.markdown("""
    **1. Data ingestion:** NASA POWER daily time series, NASA EONET event metadata and NASA GIBS satellite imagery are retrieved through public APIs.

    **2. Historical baseline:** the selected historical years are fetched for the same coordinates. Each recent daily value is compared with historical values in a ±15-day seasonal window.

    **3. Anomaly detection:** the app calculates departure from the seasonal mean and a standardized z-score. A magnitude of 2 or more is flagged for review.

    **4. Event investigation:** EONET event locations are compared with the selected coordinate using approximate great-circle distance.

    **5. RAG:** TF-IDF retrieval selects relevant passages from a small, curated climate knowledge base.

    **6. CAG:** Streamlit's resource cache keeps the fitted retrieval index available between reruns. This is a lightweight cache-augmented design, not a full enterprise CAG system.

    **7. KAG:** a small explicit concept graph connects climate variables to related risks and adaptation topics.

    **8. LangGraph multi-agent workflow:** Climate Data, Event Monitoring, RAG Research and Adaptation Coordinator nodes pass structured outputs through a transparent workflow. Agents do not autonomously make emergency decisions.
    """)
    st.markdown("### RAG and agent workflow")
    st.markdown("- Built-in climate knowledge is indexed locally with TF-IDF retrieval.")
    st.markdown("- Upload PDF, TXT or Markdown references to add temporary, session-level evidence.")
    st.markdown("- Uploaded text is chunked with overlap; the most relevant chunks are returned with source labels.")
    st.markdown("- LangGraph coordinates the specialist nodes; this is a deterministic workflow, not an unrestricted autonomous agent.")
    st.markdown("### Primary sources")
    st.markdown("- [NASA POWER daily API documentation](https://power.larc.nasa.gov/docs/services/api/temporal/daily/)")
    st.markdown("- [NASA POWER methodology and data availability](https://power.larc.nasa.gov/docs/methodology/)")
    st.markdown("- [NASA EONET API v3 documentation](https://eonet.gsfc.nasa.gov/docs/v3)")
    st.markdown("- [NASA Earthdata / GIBS](https://www.earthdata.nasa.gov/data/tools/gibs)")
    st.markdown("- [NASA Climate](https://climate.nasa.gov/)")
    st.markdown("- [IPCC assessment reports](https://www.ipcc.ch/assessment-report/ar6/)")
    st.markdown("### Limitations and responsible use")
    st.warning("NASA POWER meteorological variables are gridded data products and are not all direct satellite measurements. The current anomaly method is a screening approach. EONET events may be global or incompletely geolocated. Adaptation suggestions are general and must be checked against local evidence and authorities. Do not use this prototype for emergency decisions or to claim that a specific event was caused by climate change.")

st.divider()
st.caption("ClimateScope-AI • Free-first educational prototype • Local TF-IDF RAG • LangGraph workflow • Data providers retain their own terms and service availability.")
