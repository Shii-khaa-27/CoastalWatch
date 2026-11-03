"""
pages/01_analyser.py
- Section 0: Full column inventory
- Complete graphs + tables for Records by Country & Records by Waterbody/Layer
- Section 1: Trend Over Time Line Chart (expanded axes & labels)
- Section 2: Bar Chart — Average by Group
- Section 3: Scatter Plot
- Section 4: Correlation Heatmap (large cell values & axis labels)
- Section 5: Marine Life Impact Analysis + Expanded Supporting Evidence Charts
"""
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from core.detector  import marine_analysis
from core.processor import get_stats, get_overall_stats, param_status
from core.theme     import apply_ocean_theme, render_large_table, kpi_box, get_normal_reference

st.set_page_config(page_title="Analyser · CoastalWatch", layout="wide")
apply_ocean_theme()

st.title("📊 Water Quality Analyser")

# ── guard ──────────────────────────────────────────────────────────────────────
if "df" not in st.session_state or "schema" not in st.session_state:
    st.warning("⚠️ Please upload a dataset on the Home page first.")
    st.stop()

df      = st.session_state["df"]
schema  = st.session_state["schema"]
metrics = schema.get("metrics", {})

avail = [k for k in metrics if k in df.columns and df[k].notna().sum() > 2]


def _fmt_label(k: str) -> str:
    m    = metrics.get(k, {})
    icon = m.get("icon", "📊")
    lab  = m.get("label", k)
    unit = m.get("unit", "")
    return f"{icon} {lab} ({unit})" if unit else f"{icon} {lab}"


def _fmt_slicer_label(k: str) -> str:
    m    = metrics.get(k, {})
    base = _fmt_label(k)
    unit = m.get("unit", "")
    norm_v, _ = get_normal_reference(k, m)
    if norm_v is not None:
        u_str = f" {unit}" if unit else ""
        return f"{base}   ·   [✓ Good/Normal: {norm_v:g}{u_str}]"
    return base


labels        = {k: _fmt_label(k) for k in avail}
slicer_labels = {k: _fmt_slicer_label(k) for k in avail}

if not avail:
    st.error("No numeric parameters found. Check your dataset.")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — COLUMN INVENTORY
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.3rem'>🗂️ Dataset Column Inventory</h2>", unsafe_allow_html=True)
st.markdown("<p style='font-size:1.08rem;color:#cbd5e1;margin-bottom:0.8rem'>Every column in your dataset and how it was interpreted.</p>", unsafe_allow_html=True)

structural_rows = []
for col_type, col_name in [
    ("📅 Date",             schema.get("date_col")),
    ("📍 Location/Station", schema.get("location_col")),
    ("🌍 Country",          schema.get("country_col")),
    ("🌊 Waterbody/Depth",  schema.get("waterbody_col")),
]:
    if col_name:
        structural_rows.append({
            "Source Column": col_name, "Type": col_type,
            "Label": col_name, "Unit": "—", "Group": "structural",
            "Icon": "🗂️", "Higher=Better": "—", "Safe Range": "—", "Poor Range": "—",
        })

metric_rows = []
for k, m in metrics.items():
    metric_rows.append({
        "Source Column": m.get("original_col", k),
        "Type":          "📊 Metric",
        "Label":         m.get("label", k),
        "Unit":          m.get("unit", ""),
        "Group":         m.get("group", "other"),
        "Icon":          m.get("icon", ""),
        "Higher=Better": str(m.get("higher_is_better")),
        "Safe Range":    str(m.get("safe_range", [])),
        "Poor Range":    str(m.get("poor_range", [])),
    })

all_schema_cols = (
    set(filter(None, [
        schema.get("date_col"), schema.get("location_col"),
        schema.get("country_col"), schema.get("waterbody_col"),
    ]))
    | {m.get("original_col", "") for m in metrics.values()}
    | set(metrics.keys())
    | {"date", "location", "country", "waterbody_type", "lat", "lon"}
)

unmapped = [c for c in df.columns if c not in all_schema_cols]
skip_rows = [{
    "Source Column": c, "Type": "🏷️ Categorical / Info",
    "Label": c, "Unit": "—", "Group": "metadata",
    "Icon": "🏷️", "Higher=Better": "—", "Safe Range": "—", "Poor Range": "—",
} for c in unmapped]

tab_all, tab_metrics, tab_struct = st.tabs(["All Columns", "Metrics Only", "Structural"])
with tab_all:
    render_large_table(pd.DataFrame(structural_rows + metric_rows + skip_rows), max_height=420)
with tab_metrics:
    if metric_rows:
        render_large_table(pd.DataFrame(metric_rows))
with tab_struct:
    if structural_rows:
        render_large_table(pd.DataFrame(structural_rows))
    if unmapped:
        st.markdown(f"<p style='font-size:1.02rem;color:#94a3b8'>Additional categorical/metadata columns: <code>{unmapped}</code></p>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR FILTERS
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("🔽 Filters")

    if "country" in df.columns and df["country"].nunique() > 1:
        all_countries = sorted(df["country"].dropna().unique().tolist())
        sel_country   = st.selectbox("Country", ["All"] + all_countries)
    else:
        sel_country = "All"

    station_pool  = df if sel_country == "All" else df[df["country"] == sel_country]
    all_locations = sorted(station_pool["location"].unique().tolist())
    sel_location  = st.selectbox("Station", ["All"] + all_locations)

    depth_src = schema.get("waterbody_col", "")
    if "waterbody_type" in df.columns and df["waterbody_type"].nunique() > 1:
        all_depths = sorted(station_pool["waterbody_type"].dropna().unique().tolist())
        sel_depth  = st.selectbox("Waterbody / Layer", ["All"] + all_depths)
        if depth_src:
            st.caption(f"Source column: `{depth_src}`")
    else:
        sel_depth = "All"

    if "date" in df.columns:
        min_d = df["date"].min().date()
        max_d = df["date"].max().date()
        date_range = st.date_input("Date range", value=(min_d, max_d),
                                   min_value=min_d, max_value=max_d)
    else:
        date_range = None

# apply filters
fdf = df
if sel_country != "All":
    fdf = fdf[fdf["country"] == sel_country]
if sel_location != "All":
    fdf = fdf[fdf["location"] == sel_location]
if sel_depth != "All":
    fdf = fdf[fdf["waterbody_type"] == sel_depth]
if date_range and len(date_range) == 2:
    fdf = fdf[(fdf["date"].dt.date >= date_range[0]) &
              (fdf["date"].dt.date <= date_range[1])]

if fdf.empty:
    st.warning("No records match the selected filters.")
    st.stop()

st.markdown("---")
st.markdown(
    f"<div style='background:rgba(14,116,144,0.22);border:1px solid rgba(56,189,248,0.35);"
    f"border-radius:10px;padding:12px 18px;font-size:1.1rem;color:#e0f2fe;margin-bottom:1.2rem'>"
    f"<strong>Active Filter Scope:</strong> {len(fdf):,} records &nbsp;·&nbsp; "
    f"<strong>{fdf['country'].nunique()}</strong> country(s) &nbsp;·&nbsp; "
    f"<strong>{fdf['location'].nunique():,}</strong> station(s) &nbsp;·&nbsp; "
    f"Waterbody / Layer: <strong>{sel_depth}</strong></div>",
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# COMPLETE GRAPH & TABLE: RECORDS BY COUNTRY & WATERBODY / LAYER
# ═══════════════════════════════════════════════════════════════════════════════
ov1, ov2 = st.columns(2)
with ov1:
    st.markdown("<h3 style='font-size:1.55rem;margin-bottom:0.5rem'>🌍 Records by Country</h3>", unsafe_allow_html=True)
    if "country" in fdf.columns:
        cc = (
            fdf.groupby("country")
            .agg(Records=("location", "size"), Stations=("location", "nunique"))
            .reset_index()
            .sort_values("Records", ascending=False)
        )
        cc.columns = ["Country", "Records", "Stations"]
        c_bars = (
            alt.Chart(cc)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#22c55e", size=28)
            .encode(
                y=alt.Y("Country:N", sort="-x", title="Country",
                        axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#cbd5e1")),
                x=alt.X("Records:Q", title="Number of Records",
                        axis=alt.Axis(labelFontSize=12, titleFontSize=13, labelColor="#cbd5e1", titleColor="#cbd5e1")),
                tooltip=["Country", alt.Tooltip("Records:Q", format=","), alt.Tooltip("Stations:Q", format=",")],
            )
        )
        c_txt = (
            alt.Chart(cc)
            .mark_text(align="left", baseline="middle", dx=6, fontSize=13, fontWeight="bold", color="#f8fafc")
            .encode(y=alt.Y("Country:N", sort="-x"), x="Records:Q", text=alt.Text("Records:Q", format=","))
        )
        st.altair_chart(
            (c_bars + c_txt).properties(height=max(220, len(cc) * 48)).configure_view(strokeWidth=0),
            use_container_width=True,
        )
        cc_disp = cc.copy()
        cc_disp["Records"]  = cc_disp["Records"].map(lambda v: f"{v:,}")
        cc_disp["Stations"] = cc_disp["Stations"].map(lambda v: f"{v:,}")
        render_large_table(cc_disp)

with ov2:
    st.markdown("<h3 style='font-size:1.55rem;margin-bottom:0.5rem'>🌊 Records by Waterbody / Layer</h3>", unsafe_allow_html=True)
    if "waterbody_type" in fdf.columns:
        dc = (
            fdf.groupby("waterbody_type")
            .agg(Records=("location", "size"), Stations=("location", "nunique"))
            .reset_index()
            .sort_values("Records", ascending=False)
        )
        dc.columns = ["Waterbody / Layer", "Records", "Stations"]
        d_bars = (
            alt.Chart(dc)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#38bdf8", size=26)
            .encode(
                y=alt.Y("Waterbody / Layer:N", sort="-x", title="Waterbody / Layer",
                        axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelLimit=200, labelColor="#e2e8f0", titleColor="#cbd5e1")),
                x=alt.X("Records:Q", title="Number of Records",
                        axis=alt.Axis(labelFontSize=12, titleFontSize=13, labelColor="#cbd5e1", titleColor="#cbd5e1")),
                tooltip=["Waterbody / Layer", alt.Tooltip("Records:Q", format=","), alt.Tooltip("Stations:Q", format=",")],
            )
        )
        d_txt = (
            alt.Chart(dc)
            .mark_text(align="left", baseline="middle", dx=6, fontSize=13, fontWeight="bold", color="#f8fafc")
            .encode(y=alt.Y("Waterbody / Layer:N", sort="-x"), x="Records:Q", text=alt.Text("Records:Q", format=","))
        )
        st.altair_chart(
            (d_bars + d_txt).properties(height=max(220, len(dc) * 44)).configure_view(strokeWidth=0),
            use_container_width=True,
        )
        dc_disp = dc.copy()
        dc_disp["Records"]  = dc_disp["Records"].map(lambda v: f"{v:,}")
        dc_disp["Stations"] = dc_disp["Stations"].map(lambda v: f"{v:,}")
        render_large_table(dc_disp)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LINE CHART (Fast time-binned rendering)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📈 Trend Over Time</h2>", unsafe_allow_html=True)

lc1, lc2, lc3, lc4 = st.columns(4)
with lc1:
    y_line   = st.selectbox("Metric (Y)", avail, format_func=lambda k: slicer_labels[k], key="line_y")
with lc2:
    c_opts   = [c for c in ["country", "waterbody_type", "location"] if c in fdf.columns]
    color_by = st.selectbox("Color by", c_opts, key="line_color")
with lc3:
    agg_map  = {"Mean": "mean", "Median": "median", "Max": "max", "Min": "min"}
    agg_lbl  = st.selectbox("Aggregation", list(agg_map.keys()), key="line_agg")
with lc4:
    freq_map = {"Auto (Fast)": "auto", "Yearly": "YS", "Monthly": "MS", "Exact Date": "D"}
    freq_lbl = st.selectbox("Time Granularity", list(freq_map.keys()), key="line_freq")

if "date" in fdf.columns and y_line in fdf.columns:
    work_line = fdf[["date", color_by, y_line]].dropna()
    if work_line[color_by].nunique() > 12:
        top_cats = work_line[color_by].value_counts().head(10).index
        work_line = work_line[work_line[color_by].isin(top_cats)]
        st.markdown(f"<p style='font-size:1.0rem;color:#94a3b8'>ℹ️ Showing top 10 <code>{color_by}</code> groups by record count for clarity.</p>", unsafe_allow_html=True)

    freq = freq_map[freq_lbl]
    if freq == "auto":
        span_days = (work_line["date"].max() - work_line["date"].min()).days if not work_line.empty else 0
        freq = "YS" if span_days > 365 * 10 else ("MS" if span_days > 180 else "D")

    if freq in ["YS", "MS"]:
        work_line = work_line.copy()
        work_line["date"] = work_line["date"].dt.to_period("Y" if freq == "YS" else "M").dt.to_timestamp()

    ldf = (
        work_line.groupby(["date", color_by], as_index=False)[y_line]
        .agg(agg_map[agg_lbl])
    )
    lab  = metrics[y_line].get("label", y_line)
    unit = metrics[y_line].get("unit", "")
    y_title = f"{agg_lbl} {lab} ({unit})" if unit else f"{agg_lbl} {lab}"
    norm_val_l, norm_lbl_l = get_normal_reference(y_line, metrics.get(y_line, {}))

    base_line_chart = (
        alt.Chart(ldf)
        .mark_line(point=len(ldf) < 300, strokeWidth=2.5)
        .encode(
            x=alt.X("date:T", title="Date",
                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
            y=alt.Y(f"{y_line}:Q", title=y_title,
                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
            color=alt.Color(f"{color_by}:N", title=color_by.replace("_", " ").title(),
                            legend=alt.Legend(labelFontSize=13, titleFontSize=14)),
            tooltip=["date:T", color_by, alt.Tooltip(f"{y_line}:Q", format=".3f", title=lab)],
        )
    )
    if norm_val_l is not None and not ldf.empty:
        norm_df_l = pd.DataFrame({
            "y": [norm_val_l],
            "label": [norm_lbl_l],
        })
        rule_l = (
            alt.Chart(norm_df_l)
            .mark_rule(color="#22c55e", strokeWidth=2.5, strokeDash=[6, 4])
            .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Reference Standard")])
        )
        final_line_chart = alt.layer(base_line_chart, rule_l)
    else:
        final_line_chart = base_line_chart

    st.altair_chart(
        final_line_chart.properties(height=380).interactive(),
        use_container_width=True,
    )
else:
    st.info("Need a date column and at least one metric.")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — BAR CHART
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📊 Bar Chart — Average by Group</h2>", unsafe_allow_html=True)

bc1, bc2 = st.columns(2)
with bc1:
    x_bar = st.selectbox("Group by (X)",
                          [c for c in ["country", "waterbody_type", "location"] if c in fdf.columns],
                          key="bar_x")
with bc2:
    y_bar = st.selectbox("Metric (Y)", avail, format_func=lambda k: slicer_labels[k], key="bar_y")

work_bar = fdf[[x_bar, y_bar]].dropna()
if work_bar[x_bar].nunique() > 25:
    top_bar_cats = work_bar[x_bar].value_counts().head(20).index
    work_bar = work_bar[work_bar[x_bar].isin(top_bar_cats)]
    st.markdown(f"<p style='font-size:1.0rem;color:#94a3b8'>ℹ️ Showing top 20 <code>{x_bar}</code> groups by record count.</p>", unsafe_allow_html=True)

agg_bar = work_bar.groupby(x_bar, as_index=False)[y_bar].mean().dropna()
if not agg_bar.empty:
    lab  = metrics[y_bar].get("label", y_bar)
    unit = metrics[y_bar].get("unit", "")
    y_title = f"Avg {lab} ({unit})" if unit else f"Avg {lab}"
    norm_val_b, norm_lbl_b = get_normal_reference(y_bar, metrics.get(y_bar, {}))
    bar_base = (
        alt.Chart(agg_bar)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X(f"{x_bar}:N", sort="-y", title=x_bar.replace("_", " ").title(),
                    axis=alt.Axis(labelAngle=-20, labelFontSize=13, titleFontSize=14, labelLimit=200, labelColor="#e2e8f0", titleColor="#f8fafc")),
            y=alt.Y(f"{y_bar}:Q", title=y_title,
                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
            color=alt.Color(f"{x_bar}:N", legend=None),
            tooltip=[x_bar, alt.Tooltip(f"{y_bar}:Q", format=".3f", title=f"Avg {lab}")],
        )
    )
    bar_txt = (
        alt.Chart(agg_bar)
        .mark_text(dy=-10, fontSize=13, fontWeight="bold", color="#f8fafc")
        .encode(
            x=alt.X(f"{x_bar}:N", sort="-y"),
            y=alt.Y(f"{y_bar}:Q"),
            text=alt.Text(f"{y_bar}:Q", format=".2f"),
        )
    )
    bar_layers = [bar_base, bar_txt]
    if norm_val_b is not None:
        norm_df_b = pd.DataFrame({"y": [norm_val_b], "label": [norm_lbl_b]})
        bar_layers.append(
            alt.Chart(norm_df_b)
            .mark_rule(color="#22c55e", strokeWidth=2.5, strokeDash=[6, 4])
            .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Reference Standard")])
        )
    st.altair_chart(alt.layer(*bar_layers).properties(height=360), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — SCATTER PLOT
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>🔵 Scatter Plot</h2>", unsafe_allow_html=True)

sc1, sc2, sc3 = st.columns(3)
with sc1:
    x_sc = st.selectbox("X axis", avail, index=0, format_func=lambda k: slicer_labels[k], key="sc_x")
with sc2:
    y_sc = st.selectbox("Y axis", avail, index=min(1, len(avail)-1), format_func=lambda k: slicer_labels[k], key="sc_y")
with sc3:
    c_sc = st.selectbox("Color by", [c for c in ["country", "waterbody_type", "location"] if c in fdf.columns], key="sc_c")

sc_df = fdf[[x_sc, y_sc, c_sc]].dropna()
if not sc_df.empty:
    total_sc = len(sc_df)
    if total_sc > 2500:
        sc_df = sc_df.sample(2500, random_state=42)
        st.markdown(f"<p style='font-size:1.0rem;color:#94a3b8'>ℹ️ Displaying a representative 2,500-point sample out of {total_sc:,} records for smooth interactive performance.</p>", unsafe_allow_html=True)

    if sc_df[c_sc].nunique() > 12:
        top_c = sc_df[c_sc].value_counts().head(10).index
        sc_df = sc_df.copy()
        sc_df[c_sc] = np.where(sc_df[c_sc].isin(top_c), sc_df[c_sc], "Other")

    pts = (
        alt.Chart(sc_df)
        .mark_circle(size=65, opacity=0.7)
        .encode(
            x=alt.X(f"{x_sc}:Q", title=labels[x_sc],
                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
            y=alt.Y(f"{y_sc}:Q", title=labels[y_sc],
                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
            color=alt.Color(f"{c_sc}:N", title=c_sc.replace("_", " ").title(),
                            legend=alt.Legend(labelFontSize=13, titleFontSize=14)),
            tooltip=[c_sc, alt.Tooltip(f"{x_sc}:Q", format=".3f"),
                            alt.Tooltip(f"{y_sc}:Q", format=".3f")],
        ).properties(height=380).interactive()
    )
    reg = pts.transform_regression(x_sc, y_sc).mark_line(
        strokeDash=[6, 4], color="white", opacity=0.6, strokeWidth=2
    )
    st.altair_chart(pts + reg, use_container_width=True)
else:
    st.info("Not enough data for scatter plot with current filters.")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — CORRELATION HEATMAP (Enlarged cell values & labels)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>🌡️ Correlation Heatmap</h2>", unsafe_allow_html=True)

corr_avail = [k for k in avail if k in fdf.columns and fdf[k].notna().sum() > 5]
if len(corr_avail) >= 2:
    sel_corr = (
        st.multiselect("Select parameters", corr_avail, default=corr_avail[:10],
                       format_func=lambda k: metrics[k].get("label", k))
        if len(corr_avail) > 10 else corr_avail
    )
    if len(sel_corr) >= 2:
        corr         = fdf[sel_corr].corr().round(2)
        short        = {k: metrics[k].get("label", k)[:22] for k in sel_corr}
        corr.index   = [short[k] for k in corr.index]
        corr.columns = [short[k] for k in corr.columns]
        cm = corr.reset_index().melt(id_vars="index")
        cm.columns = ["x", "y", "r"]
        heat = (
            alt.Chart(cm).mark_rect(cornerRadius=3)
            .encode(
                x=alt.X("x:N", title=None,
                        axis=alt.Axis(labelAngle=-30, labelLimit=200, labelFontSize=14, labelFontWeight="bold", labelColor="#f1f5f9")),
                y=alt.Y("y:N", title=None,
                        axis=alt.Axis(labelLimit=200, labelFontSize=14, labelFontWeight="bold", labelColor="#f1f5f9")),
                color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                                title="Correlation (r)",
                                legend=alt.Legend(labelFontSize=13, titleFontSize=14)),
                tooltip=["x", "y", alt.Tooltip("r:Q", format=".2f")],
            ).properties(height=500)
        )
        txt = (
            alt.Chart(cm).mark_text(fontSize=15, fontWeight="bold")
            .encode(
                x="x:N", y="y:N",
                text=alt.Text("r:Q", format=".2f"),
                color=alt.condition(
                    (alt.datum.r > 0.45) | (alt.datum.r < -0.45),
                    alt.value("white"),
                    alt.value("#0f172a"),
                ),
            )
        )
        st.altair_chart(heat + txt, use_container_width=True)
else:
    st.info("Need at least 2 numeric parameters for the heatmap.")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — MARINE LIFE ANALYSIS + EXPANDED SUPPORTING CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2 style='font-size:2.15rem;margin-bottom:0.6rem'>🐠 Marine Life Impact Analysis</h2>", unsafe_allow_html=True)

stats = get_overall_stats(fdf, schema) if sel_location == "All" else get_stats(fdf, sel_location, schema)

if st.button("🤖 Generate Marine Life Analysis", type="primary"):
    with st.spinner("Analysing impact on marine ecosystems…"):
        analysis = marine_analysis(schema, stats)
    st.session_state["marine_analysis"] = analysis

if "marine_analysis" not in st.session_state:
    st.info("Click the button above to generate AI-powered marine life analysis.")
else:
    commentary = st.session_state["marine_analysis"]

    st.markdown(
        f"""<div style="background:rgba(15,52,96,0.9);border-left:5px solid #38bdf8;
            border-radius:0 14px 14px 0;padding:22px 26px;
            font-size:1.14rem;color:#f1f5f9;line-height:1.85;margin-bottom:1.6rem;
            box-shadow:0 6px 24px rgba(0,0,0,0.3)">
            🐠 {commentary}
        </div>""",
        unsafe_allow_html=True,
    )

    commentary_lower = commentary.lower()
    mentioned: list[str] = []

    for k, m in metrics.items():
        if k not in fdf.columns or fdf[k].notna().sum() < 3:
            continue
        words = [w for w in m.get("label", "").lower().split() if len(w) > 2]
        orig  = m.get("original_col", "").lower()
        if any(w in commentary_lower for w in words) or orig in commentary_lower:
            if k not in mentioned:
                mentioned.append(k)

    for k, v in stats.items():
        if k == "_meta" or not isinstance(v, dict):
            continue
        if abs(v.get("trend", 0)) > 1e-5 and k not in mentioned and k in fdf.columns:
            mentioned.append(k)

    mentioned = mentioned[:6]
    if not mentioned:
        mentioned = [k for k in avail if k in fdf.columns][:4]

    st.markdown(
        "<h3 style='font-size:1.75rem;margin-top:1.2rem;margin-bottom:0.35rem'>"
        "📊 Supporting Evidence — Charts for the Analysis Above</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:1.12rem;color:#cbd5e1;margin-bottom:1.2rem'>"
        "Each chart below corresponds to a parameter highlighted in the analysis. "
        "Time-series trends and group/waterbody breakdowns are aggregated and expanded for clear visibility of all axes and labels.</p>",
        unsafe_allow_html=True,
    )

    if "waterbody_type" in fdf.columns and 1 < fdf["waterbody_type"].nunique() <= 12:
        group_dim = "waterbody_type"
    elif "country" in fdf.columns and 1 < fdf["country"].nunique() <= 12:
        group_dim = "country"
    else:
        group_dim = None

    span_days = (fdf["date"].max() - fdf["date"].min()).days if "date" in fdf.columns else 0
    period_code = "Y" if span_days > 365 * 8 else "M"

    for key in mentioned:
        m       = metrics.get(key, {})
        lab     = m.get("label", key)
        unit    = m.get("unit", "")
        icon    = m.get("icon", "📊")
        hib     = m.get("higher_is_better")
        stat    = stats.get(key, {})
        y_title = f"{lab} ({unit})" if unit else lab
        norm_val_ev, norm_lbl_ev = get_normal_reference(key, m)
        norm_badge_ev = (
            f" &nbsp; <span style='background:rgba(34,197,94,0.16);border:1px solid #22c55e88;"
            f"color:#4ade80;padding:4px 12px;border-radius:99px;font-size:0.95rem;font-weight:700'>"
            f"{norm_lbl_ev}</span>"
            if norm_val_ev is not None else ""
        )

        st.markdown(
            f"<hr style='border-color:rgba(56,189,248,0.25);margin:1.5rem 0 1rem 0'>"
            f"<div style='margin-bottom:0.8rem'>"
            f"<span style='font-size:1.6rem;font-weight:800;color:#f8fafc;font-family:Outfit,sans-serif'>{icon} {lab}</span>"
            f"{norm_badge_ev}</div>",
            unsafe_allow_html=True,
        )

        if stat:
            kpi1, kpi2, kpi3, kpi4 = st.columns([1, 1, 1, 1.4])
            latest = stat.get("latest", float("nan"))
            mean_v = stat.get("mean", 0)
            trend  = stat.get("trend", 0)
            status, scolor = param_status(key, mean_v, schema)
            t_dir  = "↑ Rising" if trend > 1e-5 else ("↓ Falling" if trend < -1e-5 else "→ Stable")

            if hib is True and trend < -1e-5:
                concern = "⚠️ Declining trend"
            elif hib is False and trend > 1e-5:
                concern = "⚠️ Rising trend"
            else:
                concern = "Within expectations"

            with kpi1:
                st.markdown(kpi_box("Dataset Mean", f"{mean_v:.3f} {unit}".strip(), color="#38bdf8"), unsafe_allow_html=True)
            with kpi2:
                st.markdown(kpi_box("Latest Reading", f"{latest:.3f} {unit}".strip(), color="#a78bfa"), unsafe_allow_html=True)
            with kpi3:
                st.markdown(kpi_box("Recent Trend", t_dir, color="#f59e0b"), unsafe_allow_html=True)
            with kpi4:
                st.markdown(kpi_box("Overall Status", f"{status} — {concern}", color=scolor), unsafe_allow_html=True)

        ch1, ch2 = st.columns([1.25, 1])

        with ch1:
            if "date" in fdf.columns and key in fdf.columns:
                cols_needed = ["date", key] + ([group_dim] if group_dim else [])
                td = fdf[cols_needed].dropna().copy()
                if not td.empty:
                    td["period_date"] = td["date"].dt.to_period(period_code).dt.to_timestamp()
                    if group_dim:
                        td_agg = td.groupby(["period_date", group_dim], as_index=False)[key].mean()
                        chart_l = (
                            alt.Chart(td_agg)
                            .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=45))
                            .encode(
                                x=alt.X("period_date:T", title="Date (Year / Month)",
                                        axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelAngle=-25, labelColor="#e2e8f0", titleColor="#f8fafc")),
                                y=alt.Y(f"{key}:Q", title=y_title,
                                        axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
                                color=alt.Color(f"{group_dim}:N",
                                                title=group_dim.replace("_", " ").title(),
                                                legend=alt.Legend(orient="bottom", labelFontSize=12, titleFontSize=13)),
                                tooltip=["period_date:T", group_dim, alt.Tooltip(f"{key}:Q", format=".3f", title=lab)],
                            )
                        )
                    else:
                        td_agg = td.groupby("period_date", as_index=False)[key].mean()
                        chart_l = (
                            alt.Chart(td_agg)
                            .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=45), color="#38bdf8")
                            .encode(
                                x=alt.X("period_date:T", title="Date (Year / Month)",
                                        axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelAngle=-25, labelColor="#e2e8f0", titleColor="#f8fafc")),
                                y=alt.Y(f"{key}:Q", title=y_title,
                                        axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
                                tooltip=["period_date:T", alt.Tooltip(f"{key}:Q", format=".3f", title=lab)],
                            )
                        )

                    if norm_val_ev is not None and not td_agg.empty:
                        norm_df_ev1 = pd.DataFrame({
                            "y": [norm_val_ev],
                            "label": [norm_lbl_ev],
                        })
                        ev_rule1 = (
                            alt.Chart(norm_df_ev1)
                            .mark_rule(color="#22c55e", strokeWidth=2.4, strokeDash=[6, 4])
                            .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Reference Standard")])
                        )
                        chart_l_final = alt.layer(chart_l, ev_rule1)
                    else:
                        chart_l_final = chart_l

                    st.altair_chart(
                        chart_l_final.properties(
                            height=330,
                            title=alt.TitleParams(
                                f"{lab} — Trend Over Time",
                                fontSize=15, color="#f8fafc", anchor="start"
                            ),
                        ).interactive(),
                        use_container_width=True,
                    )

        with ch2:
            if group_dim and key in fdf.columns:
                da = fdf.groupby(group_dim, as_index=False)[key].mean().dropna()
                da.columns = ["Group", "value"]
                if not da.empty:
                    g_bars = (
                        alt.Chart(da)
                        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                        .encode(
                            x=alt.X("Group:N", sort="-y", title=group_dim.replace("_", " ").title(),
                                    axis=alt.Axis(labelAngle=-25, labelFontSize=13, titleFontSize=14, labelLimit=180, labelColor="#e2e8f0", titleColor="#f8fafc")),
                            y=alt.Y("value:Q", title=f"Avg {y_title}",
                                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
                            color=alt.Color("Group:N", legend=None),
                            tooltip=["Group", alt.Tooltip("value:Q", format=".3f", title=f"Avg {lab}")],
                        )
                    )
                    g_txt = (
                        alt.Chart(da)
                        .mark_text(dy=-10, fontSize=12, fontWeight="bold", color="#f8fafc")
                        .encode(x=alt.X("Group:N", sort="-y"), y="value:Q", text=alt.Text("value:Q", format=".2f"))
                    )
                    g_layers = [g_bars, g_txt]
                    if norm_val_ev is not None:
                        norm_df_ev2 = pd.DataFrame({"y": [norm_val_ev], "label": [norm_lbl_ev]})
                        g_layers.append(
                            alt.Chart(norm_df_ev2)
                            .mark_rule(color="#22c55e", strokeWidth=2.4, strokeDash=[6, 4])
                            .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Reference Standard")])
                        )
                    st.altair_chart(
                        alt.layer(*g_layers).properties(
                            height=330,
                            title=alt.TitleParams(
                                f"Average {lab} by {group_dim.replace('_', ' ').title()}",
                                fontSize=15, color="#f8fafc", anchor="start"
                            ),
                        ),
                        use_container_width=True,
                    )
            elif key in fdf.columns and fdf[key].notna().sum() > 5:
                hist_df = fdf[[key]].dropna()
                if len(hist_df) > 5000:
                    hist_df = hist_df.sample(5000, random_state=42)
                st.altair_chart(
                    alt.Chart(hist_df)
                    .mark_bar(color="#38bdf8", opacity=0.85)
                    .encode(
                        x=alt.X(f"{key}:Q", bin=alt.Bin(maxbins=20), title=y_title,
                                axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
                        y=alt.Y("count()", title="Record Count",
                                axis=alt.Axis(labelFontSize=13, titleFontSize=14, labelColor="#e2e8f0", titleColor="#f8fafc")),
                        tooltip=[alt.Tooltip(f"{key}:Q", format=".3f"), "count()"],
                    )
                    .properties(
                        height=330,
                        title=alt.TitleParams(f"{lab} — Value Distribution", fontSize=15, color="#f8fafc", anchor="start"),
                    ),
                    use_container_width=True,
                )
