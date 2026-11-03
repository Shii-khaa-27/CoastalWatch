"""
app.py  —  FINAL VERSION
Home page: upload CSV or Excel (.xlsx/.xls) → Groq analyses → KPIs displayed.
"""
import streamlit as st
import pandas as pd

from core.detector  import detect, _key, GROQ_OK
from core.processor import parse, read_tabular_file, get_stats, param_status
from core.theme     import apply_ocean_theme, render_large_table, kpi_box

st.set_page_config(
    page_title="CoastalWatch", page_icon="🌊", layout="wide"
)
apply_ocean_theme()

# ── hero ───────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='background:linear-gradient(135deg,rgba(7,34,66,0.95),rgba(14,88,128,0.92),rgba(11,102,85,0.90));"
    "border:1.5px solid rgba(56,189,248,0.42);box-shadow:0 8px 32px rgba(0,0,0,0.38);"
    "border-radius:16px;padding:2.2rem 2.8rem;margin-bottom:1.6rem;color:white'>"
    "<h1 style='margin:0;font-size:2.85rem;font-weight:800;letter-spacing:-0.02em;font-family:Outfit,sans-serif'>🌊 CoastalWatch</h1>"
    "<div style='font-size:1.32rem;font-weight:700;color:#7dd3fc;margin-top:0.55rem;margin-bottom:0.45rem'>"
    "AI-Powered Marine, Estuarine &amp; Coastal Water Quality Intelligence Platform"
    "</div>"
    "<div style='font-size:1.14rem;line-height:1.75;color:#e0f2fe;width:100%;max-width:none;font-weight:400'>"
    "Upload multi-region monitoring datasets (<code>.csv</code>, <code>.xlsx</code>, or <code>.xls</code>) to automatically classify "
    "physicochemical and nutrient parameters against WHO/EPA marine thresholds, uncover long-term spatiotemporal "
    "trends and ecological risks, generate monthly <strong>OLS + Random Forest + ARIMA</strong> ensemble forecasts, "
    "and explore global station health on an interactive choropleth map."
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

# ── API key status ─────────────────────────────────────────────────────────────
api_key = _key()
if not GROQ_OK:
    st.error("❌ `groq` not installed. Run: `python -m pip install groq`")
elif not api_key:
    st.warning(
        "⚠️ **GROQ_API_KEY not set.**  \n"
        "The app will still work using smart domain-rule detection.  \n"
        "To enable Groq AI commentary: add your key to `.streamlit/secrets.toml`:  \n"
        "```\nGROQ_API_KEY = \"gsk_your_key_here\"\n```  \n"
        "Get a free key at https://console.groq.com"
    )
else:
    st.success(f"✅ Groq API ready ({api_key[:8]}…)")

# ── upload ─────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload your water quality dataset (CSV or Excel)",
    type=["csv", "xlsx", "xls"],
    help="Supports .csv, .xlsx, and .xls — column names are detected automatically."
)

if uploaded is None:
    st.info("👆 Upload a CSV or Excel (`.xlsx` / `.xls`) file to get started.")
    with st.expander("What formats are supported?"):
        st.markdown("""
        - Any water quality / ocean / coastal monitoring **CSV (`.csv`)** or **Excel (`.xlsx`, `.xls`)** file
        - Column names are detected automatically — no renaming needed
        - Supports: DO, pH, BOD, ammonia, turbidity, salinity, nutrients, bacteria, CCME WQI, etc.
        - Supports multi-country datasets and waterbody / depth layers (Coastal, Estuarine, River, Surface, etc.)
        - Date formats: DD-MM-YYYY, YYYY-MM-DD, MM/DD/YYYY, etc.
        """)
    st.stop()

# ── Excel sheet selector (if multi-sheet workbook) ─────────────────────────────
selected_sheet = 0
if uploaded.name.lower().endswith((".xlsx", ".xls")):
    try:
        uploaded.seek(0)
        xls = pd.ExcelFile(uploaded)
        if len(xls.sheet_names) > 1:
            selected_sheet = st.selectbox("📄 Select Excel sheet", xls.sheet_names)
    except Exception as e:
        st.error(f"❌ Could not read Excel workbook: {e}")
        st.stop()

# ── detect + parse ─────────────────────────────────────────────────────────────
file_sig = f"{uploaded.name}_{uploaded.size}_{selected_sheet}"
force_reanalyse = st.button("🔄 Re-analyse Dataset", help="Force re-detection of schema and refresh cache")

if force_reanalyse or st.session_state.get("_loaded_file_sig") != file_sig or "df" not in st.session_state:
    with st.spinner("🤖 AI is analysing your dataset…"):
        try:
            raw_df = read_tabular_file(uploaded, sheet_name=selected_sheet)

            if raw_df.empty:
                st.error("❌ Uploaded file is empty.")
                st.stop()

            schema = detect(raw_df, force_refresh=force_reanalyse)
            df = parse(raw_df, schema)

            st.session_state["df"]               = df
            st.session_state["schema"]           = schema
            st.session_state["_loaded_file_sig"] = file_sig
            for k in list(st.session_state.keys()):
                if k.startswith("fc_") or k in ["marine_analysis", "forecast_analysis", "selected_country"]:
                    del st.session_state[k]

        except ValueError as e:
            st.error(f"❌ {e}")
            st.stop()
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")
            import traceback
            st.code(traceback.format_exc())
            st.stop()

df     = st.session_state["df"]
schema = st.session_state["schema"]

# Always ensure detected_location & dataset_summary reflect all countries in df
if "country" in df.columns:
    all_c_list = [str(c).strip() for c in df["country"].dropna().unique() if str(c).strip() not in ["Unknown", "Unspecified", ""]]
    if all_c_list:
        schema["detected_location"] = ", ".join(all_c_list)
        cur_sum = str(schema.get("dataset_summary") or "")
        if len(all_c_list) > 1 and sum(1 for c in all_c_list if c.lower() in cur_sum.lower()) < 2:
            w_list = [str(w).strip() for w in df["waterbody_type"].dropna().unique()[:6]] if "waterbody_type" in df.columns else []
            p_list = [m.get("label", k) for k, m in schema.get("metrics", {}).items()]
            schema["dataset_summary"] = (
                f"Comprehensive coastal and aquatic water quality dataset comprising {len(df):,} records across "
                f"{df['location'].nunique():,} monitoring stations in {len(all_c_list)} countries ({', '.join(all_c_list)})"
                f"{' spanning ' + ', '.join(w_list) + ' waterbodies' if w_list else ''}. "
                f"Tracks {len(p_list)} key physicochemical and nutrient indicators ({', '.join(p_list)})."
            )

# ── status badges ──────────────────────────────────────────────────────────────
conf   = schema.get("confidence", 0)
is_llm = schema.get("_llm", False)
color  = "#22c55e" if conf > 0.8 else ("#f59e0b" if conf > 0.5 else "#ef4444")
method = "🤖 Groq LLM" if is_llm else "🧠 Smart Rules"

c1, c2, c3 = st.columns([1.1, 1.1, 1.8])
c1.markdown(
    f"<div style='background:{color}22;border:1.5px solid {color}66;color:{color};"
    f"padding:10px 18px;border-radius:12px;font-size:1.05rem;font-weight:700;text-align:center'>"
    f"{method} · Confidence {conf*100:.0f}%</div>",
    unsafe_allow_html=True,
)
c2.markdown(
    f"<div style='background:rgba(34,197,94,0.16);border:1.5px solid rgba(34,197,94,0.45);color:#4ade80;"
    f"padding:10px 18px;border-radius:12px;font-size:1.05rem;font-weight:700;text-align:center'>"
    f"✅ {len(df):,} rows loaded</div>",
    unsafe_allow_html=True,
)
c3.markdown(
    f"<div style='background:rgba(56,189,248,0.16);border:1.5px solid rgba(56,189,248,0.45);color:#7dd3fc;"
    f"padding:10px 18px;border-radius:12px;font-size:1.05rem;font-weight:700;text-align:center'>"
    f"📍 Countries / Regions: {schema.get('detected_location', 'Unknown')}</div>",
    unsafe_allow_html=True,
)

# ── dataset summary + KPIs + Key Concerns (stacked cleanly) ────────────────────
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>🧠 AI Dataset Analysis</h2>", unsafe_allow_html=True)

summary = schema.get("dataset_summary", "")
if summary:
    st.markdown(
        f"<div style='background:rgba(14,116,144,0.28);border-left:5px solid #38bdf8;"
        f"border-radius:0 12px 12px 0;padding:16px 22px;font-size:1.14rem;color:#f0f9ff;"
        f"line-height:1.7;margin-bottom:1.2rem'>{summary}</div>",
        unsafe_allow_html=True,
    )

date_range_str = (
    f"{df['date'].min().strftime('%Y-%m-%d')}  →  {df['date'].max().strftime('%Y-%m-%d')}"
    if "date" in df.columns else "N/A"
)
n_countries = df["country"].nunique() if "country" in df.columns else 1

k1, k2, k3, k4, k5 = st.columns([1, 0.85, 1, 0.9, 1.85])
with k1:
    st.markdown(kpi_box("Total Records", f"{len(df):,}", color="#38bdf8"), unsafe_allow_html=True)
with k2:
    st.markdown(kpi_box("Countries", f"{n_countries}", color="#22c55e"), unsafe_allow_html=True)
with k3:
    st.markdown(kpi_box("Stations", f"{df['location'].nunique():,}", color="#a78bfa"), unsafe_allow_html=True)
with k4:
    st.markdown(kpi_box("Parameters", f"{len(schema.get('metrics', {}))}", color="#f59e0b"), unsafe_allow_html=True)
with k5:
    st.markdown(kpi_box("Complete Date Range", date_range_str, color="#2dd4bf"), unsafe_allow_html=True)

concerns = schema.get("key_concerns", [])
if concerns:
    st.markdown("<h3 style='font-size:1.65rem;margin-top:1.1rem;margin-bottom:0.5rem'>⚠️ Key Concerns</h3>", unsafe_allow_html=True)
    items_html = "".join(
        f"<li style='margin-bottom:8px;font-size:1.1rem;line-height:1.6;color:#fde68a'>{c}</li>"
        for c in concerns
    )
    st.markdown(
        f"<div style='background:rgba(245,158,11,0.12);border:1.5px solid rgba(245,158,11,0.4);"
        f"border-radius:12px;padding:16px 24px;margin-bottom:0.6rem'>"
        f"<ul style='margin:0;padding-left:1.2rem'>{items_html}</ul></div>",
        unsafe_allow_html=True,
    )

# ── countries & waterbody layers breakdown ─────────────────────────────────────
has_multi_countries = "country" in df.columns and df["country"].nunique() >= 1
has_multi_layers    = "waterbody_type" in df.columns and df["waterbody_type"].nunique() >= 1

if has_multi_countries or has_multi_layers:
    st.markdown("---")
    bcol1, bcol2 = st.columns(2)
    with bcol1:
        st.markdown("<h2 style='font-size:1.9rem;margin-bottom:0.6rem'>🌍 Countries in Dataset</h2>", unsafe_allow_html=True)
        cc = (
            df.groupby("country")
            .agg(Records=("location", "size"), Stations=("location", "nunique"))
            .reset_index()
            .sort_values("Records", ascending=False)
        )
        cc["Records"]  = cc["Records"].map(lambda v: f"{v:,}")
        cc["Stations"] = cc["Stations"].map(lambda v: f"{v:,}")
        cc.columns = ["Country", "Records", "Stations"]
        render_large_table(cc)
    with bcol2:
        st.markdown("<h2 style='font-size:1.9rem;margin-bottom:0.6rem'>🌊 Waterbody / Depth Layers</h2>", unsafe_allow_html=True)
        dc = (
            df.groupby("waterbody_type")
            .agg(Records=("location", "size"), Stations=("location", "nunique"))
            .reset_index()
            .sort_values("Records", ascending=False)
        )
        dc["Records"]  = dc["Records"].map(lambda v: f"{v:,}")
        dc["Stations"] = dc["Stations"].map(lambda v: f"{v:,}")
        dc.columns = ["Waterbody / Layer", "Records", "Stations"]
        render_large_table(dc)

# ── parameter groups ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>🔬 Detected Parameters</h2>", unsafe_allow_html=True)

metrics = schema.get("metrics", {})
groups: dict = {}
for k, v in metrics.items():
    groups.setdefault(v.get("group", "other"), []).append((k, v))

if not groups:
    st.warning("No parameters detected. Check your file format.")
else:
    for group, items in sorted(groups.items()):
        with st.expander(f"**{group.title()}** — {len(items)} parameter(s)", expanded=True):
            gcols = st.columns(min(len(items), 4))
            for idx, (key, meta) in enumerate(items):
                col = gcols[idx % len(gcols)]
                in_df = key in df.columns and df[key].notna().sum() > 0
                col.markdown(
                    f"<div style='background:{'rgba(10,32,60,0.88)' if in_df else '#1a0a0a'};"
                    f"border:1.5px solid {'rgba(56,189,248,0.35)' if in_df else '#3a1a1a'};"
                    f"border-radius:12px;padding:16px 12px;text-align:center;margin-bottom:10px'>"
                    f"<div style='font-size:1.8rem'>{meta.get('icon','📊')}</div>"
                    f"<div style='font-size:1.1rem;font-weight:700;color:#f1f5f9;margin-top:6px'>"
                    f"{meta.get('label',key)}</div>"
                    f"<div style='font-size:0.95rem;color:#94a3b8;margin-top:3px'>Unit: {meta.get('unit','—')}</div>"
                    f"<div style='font-size:0.9rem;font-weight:600;margin-top:5px;color:{'#4ade80' if in_df else '#ef4444'}'>"
                    f"{'✅ Data found' if in_df else '⚠️ No data'}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

# ── per-station KPIs ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📍 Station-level Latest Readings</h2>", unsafe_allow_html=True)

sc_col1, sc_col2 = st.columns([1, 2])
with sc_col1:
    all_countries = sorted(df["country"].dropna().unique().tolist()) if "country" in df.columns else []
    sel_country_home = st.selectbox("Filter by Country", ["🌍 All Countries"] + all_countries)

sub_df = df if sel_country_home == "🌍 All Countries" else df[df["country"] == sel_country_home]
all_locs    = sorted(sub_df["location"].unique().tolist())
ALL_LABEL   = f"🌐 All Stations ({len(all_locs):,})"
loc_options = [ALL_LABEL] + all_locs

with sc_col2:
    location = st.selectbox("Select station", loc_options)

if location == ALL_LABEL:
    st.markdown(
        f"<div style='font-size:1.08rem;color:#cbd5e1;margin-bottom:12px'>"
        f"Showing <strong>aggregated latest readings</strong> across <strong>{len(all_locs):,}</strong> stations ({sel_country_home})</div>",
        unsafe_allow_html=True,
    )

    metric_keys = [k for k in metrics if k in sub_df.columns and sub_df[k].notna().sum() > 0]
    if metric_keys:
        agg_rows = []
        sorted_sub = sub_df.sort_values("date")
        for key in metric_keys:
            latest_vals = (
                sorted_sub[["location", key]]
                .dropna(subset=[key])
                .groupby("location", sort=False)[key]
                .last()
            )
            meta   = metrics.get(key, {})
            mean_v = float(latest_vals.mean())
            status, sc = param_status(key, mean_v, schema)
            agg_rows.append({
                "key": key, "meta": meta,
                "mean": mean_v, "status": status, "sc": sc,
                "n_stations": int(latest_vals.notna().sum()),
            })

        card_cols = st.columns(min(len(agg_rows), 4))
        for idx, row in enumerate(agg_rows[:12]):
            col    = card_cols[idx % len(card_cols)]
            meta   = row["meta"]
            sc     = row["sc"]
            status = row["status"]
            col.markdown(
                f"<div style='background:rgba(10,32,60,0.85);border:2px solid {sc}66;"
                f"border-radius:12px;padding:16px 14px;text-align:center;margin-bottom:12px'>"
                f"<div style='font-size:0.98rem;font-weight:700;color:#e2e8f0;text-transform:uppercase'>"
                f"{meta.get('icon','')} {meta.get('label', row['key'])}</div>"
                f"<div style='font-size:2.05rem;font-weight:800;color:{sc};margin:6px 0'>"
                f"{row['mean']:.3f}</div>"
                f"<div style='font-size:1.02rem;font-weight:700;color:{sc}'>{status}</div>"
                f"<div style='font-size:0.92rem;color:#94a3b8;margin-top:4px'>"
                f"{meta.get('unit','')} · {row['n_stations']:,} stations</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("No metric data available to aggregate.")

else:
    stats = get_stats(sub_df, location, schema)

    if stats and "_meta" in stats:
        m = stats["_meta"]
        st.markdown(
            f"<div style='font-size:1.08rem;color:#cbd5e1;margin-bottom:12px'>"
            f"<strong>Records:</strong> {m['n']} &nbsp;·&nbsp; "
            f"<strong>Dates:</strong> {m['date_from']} → {m['date_to']} &nbsp;·&nbsp; "
            f"<strong>Country:</strong> {m['country']} &nbsp;·&nbsp; "
            f"<strong>Waterbody:</strong> {m['waterbody']}</div>",
            unsafe_allow_html=True,
        )

    avail_stats = [(k, v) for k, v in stats.items() if k != "_meta" and isinstance(v, dict)]
    if avail_stats:
        card_cols = st.columns(min(len(avail_stats), 4))
        for idx, (key, val) in enumerate(avail_stats[:12]):
            col  = card_cols[idx % len(card_cols)]
            meta = metrics.get(key, {})
            status, sc = param_status(key, val["latest"], schema)
            t_icon = "↑" if val["trend"] > 1e-5 else ("↓" if val["trend"] < -1e-5 else "→")
            col.markdown(
                f"<div style='background:rgba(10,32,60,0.85);border:2px solid {sc}66;"
                f"border-radius:12px;padding:16px 14px;text-align:center;margin-bottom:12px'>"
                f"<div style='font-size:0.98rem;font-weight:700;color:#e2e8f0;text-transform:uppercase'>"
                f"{meta.get('icon','')} {meta.get('label',key)}</div>"
                f"<div style='font-size:2.05rem;font-weight:800;color:{sc};margin:6px 0'>"
                f"{val['latest']:.3f}</div>"
                f"<div style='font-size:1.02rem;font-weight:700;color:{sc}'>{status} {t_icon}</div>"
                f"<div style='font-size:0.92rem;color:#94a3b8;margin-top:4px'>{meta.get('unit','')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

# ── column mapping table ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>🗺️ Full Column Mapping</h2>", unsafe_allow_html=True)
with st.expander("Click to expand / collapse full parameter mapping table", expanded=True):
    rows = []
    for k, v in metrics.items():
        rows.append({
            "CSV Column":    v.get("original_col", k),
            "Internal Key":  k,
            "Label":         v.get("label", k),
            "Unit":          v.get("unit", ""),
            "Group":         v.get("group", ""),
            "Higher=Better": str(v.get("higher_is_better")),
            "Safe Range":    str(v.get("safe_range", [])),
            "In Dataset":    "✅ Yes" if k in df.columns and df[k].notna().sum() > 0 else "❌ No",
        })
    if rows:
        render_large_table(pd.DataFrame(rows))
