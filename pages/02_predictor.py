"""
pages/02_predictor.py
Monthly ensemble forecast with dual-panel charts, enlarged typography,
large Monthly Forecast Table, and clean AI Degradation Analysis.
"""
import hashlib
import io
import re
from datetime import datetime
from dateutil.relativedelta import relativedelta

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from core.predictor import forecast
from core.detector  import degradation_forecast_analysis
from core.processor import param_status
from core.theme     import apply_ocean_theme, render_large_table, kpi_box, get_normal_reference

st.set_page_config(page_title="Predictor · CoastalWatch", layout="wide")
apply_ocean_theme()

st.title("🔮 Water Quality Predictor")
st.markdown(
    "<p style='font-size:1.22rem;color:#bae6fd;font-weight:500;margin-top:-0.4rem;margin-bottom:1.0rem'>"
    "OLS trend + Random Forest / ARIMA residual corrections — monthly granularity.</p>",
    unsafe_allow_html=True,
)

# ── guard ──────────────────────────────────────────────────────────────────────
if "df" not in st.session_state or "schema" not in st.session_state:
    st.warning("⚠️ Upload a dataset on the Home page first.")
    st.stop()

df      = st.session_state["df"]
schema  = st.session_state["schema"]
metrics = schema.get("metrics", {})
avail   = [k for k in metrics if k in df.columns and df[k].notna().sum() >= 1]

if not avail:
    st.error("No numeric parameters found.")
    st.stop()

# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    if "country" in df.columns and df["country"].nunique() > 1:
        all_countries = sorted(df["country"].dropna().unique().tolist())
        sel_country   = st.selectbox("Country", ["All Countries"] + all_countries)
    else:
        sel_country = "All Countries"

    sub_df_loc    = df if sel_country == "All Countries" else df[df["country"] == sel_country]
    all_locations = sorted(sub_df_loc["location"].unique().tolist())
    location      = st.selectbox("Station", ["All Stations"] + all_locations)

    if "waterbody_type" in df.columns and df["waterbody_type"].nunique() > 1:
        depth_opts = ["All"] + sorted(sub_df_loc["waterbody_type"].dropna().unique().tolist())
        sel_depth  = st.selectbox("Waterbody / Layer", depth_opts)
    else:
        sel_depth = "All"

    st.markdown("---")
    st.subheader("📅 Forecast Horizon")
    horizon_months = st.select_slider(
        "Months ahead (1 month – 5 years)",
        options=list(range(1, 61)),
        value=12,
        format_func=lambda m: (
            "1 month" if m == 1 else
            f"{m} months" if m < 12 else
            "1 year (12m)" if m == 12 else
            f"1 yr {m%12}m ({m}m)" if (m // 12 == 1 and m % 12) else
            f"{m//12} yrs {m%12}m ({m}m)" if m % 12 else
            f"{m//12} years ({m}m)"
        ),
    )
    st.markdown("---")

    sel_metrics = st.multiselect(
        "Parameters to forecast",
        avail,
        default=avail[:5],
        format_func=lambda k: f"{metrics[k].get('icon','')} {metrics[k].get('label',k)}",
    )
    st.caption(f"Forecasting {len(sel_metrics)} parameter(s) only.")

    if st.button("🗑️ Clear cache", use_container_width=True):
        for k in list(st.session_state.keys()):
            if k.startswith("fc_") or k == "forecast_analysis":
                del st.session_state[k]
        st.rerun()

if not sel_metrics:
    st.info("Select at least one parameter.")
    st.stop()

# ── prepare input df ───────────────────────────────────────────────────────────
POOLED = "All Stations"

input_df = df.copy()
if sel_country != "All Countries" and "country" in input_df.columns:
    input_df = input_df[input_df["country"] == sel_country]
if sel_depth != "All" and "waterbody_type" in input_df.columns:
    input_df = input_df[input_df["waterbody_type"] == sel_depth]

if location == POOLED:
    n_pooled = input_df["location"].nunique()
    metric_cols = [k for k in sel_metrics if k in input_df.columns]
    pooled = (
        input_df.groupby("date")[metric_cols]
        .mean(numeric_only=True)
        .reset_index()
    )
    pooled["location"]       = POOLED
    pooled["country"]        = sel_country
    pooled["waterbody_type"] = sel_depth
    input_df          = pooled
    forecast_location = POOLED
    scope_prefix      = sel_country if sel_country != "All Countries" else "All Countries"
    display_name      = f"{scope_prefix} — All Stations ({n_pooled:,} pooled)"
else:
    forecast_location = location
    display_name      = location

# ── cache key ──────────────────────────────────────────────────────────────────
ck = "fc_v2_" + hashlib.md5(
    f"{sel_country}|{forecast_location}|{sel_depth}|{horizon_months}|{'_'.join(sorted(sel_metrics))}".encode()
).hexdigest()

# ── run forecast ───────────────────────────────────────────────────────────────
if ck not in st.session_state:
    prog_slot   = st.empty()
    status_slot = st.empty()
    bar         = prog_slot.progress(0, text="Starting forecast…")
    done_labels = []

    def on_progress(metric: str, done: int, total: int):
        lab = metrics.get(metric, {}).get("label", metric)
        done_labels.append(lab)
        bar.progress(done / total, text=f"✅ {lab} ({done}/{total})")
        status_slot.caption("  ·  ".join(done_labels[-4:]))

    results = forecast(
        input_df, forecast_location, schema,
        steps=horizon_months,
        metrics_filter=sel_metrics,
        progress_cb=on_progress,
    )

    bar.progress(1.0, text="✅ Done!")
    prog_slot.empty(); status_slot.empty()
    st.session_state[ck] = results

results     = st.session_state.get(ck, {})
has_results = [m for m in sel_metrics if m in results]

if not results:
    st.error(
        f"No forecast for **{display_name}** (layer: {sel_depth}).  \n"
        f"Try selecting 'All' for Waterbody/Layer or choosing another station."
    )
    st.stop()

# Determine actual forecast dates from the dataset's last observed month (not wall-clock year)
ref_fcast_dates = results[has_results[0]].get("future_dates", []) if has_results else []
last_obs_ts = pd.Timestamp(results[has_results[0]]["historical"].index[-1]) if has_results else pd.Timestamp(input_df["date"].max())
if ref_fcast_dates:
    start_fcast_date = pd.Timestamp(ref_fcast_dates[0])
    end_date         = pd.Timestamp(ref_fcast_dates[-1])
else:
    start_fcast_date = (last_obs_ts.to_period("M") + 1).to_timestamp()
    end_date         = (last_obs_ts.to_period("M") + horizon_months).to_timestamp()


def _month_label_for(mo_idx: int) -> str:
    if mo_idx < len(ref_fcast_dates):
        return pd.Timestamp(ref_fcast_dates[mo_idx]).strftime("%b %Y")
    return (last_obs_ts.to_period("M") + mo_idx + 1).to_timestamp().strftime("%b %Y")


st.markdown(
    f"<div style='background:rgba(14,116,144,0.25);border:1.5px solid rgba(56,189,248,0.4);"
    f"border-radius:12px;padding:14px 20px;font-size:1.14rem;color:#f0f9ff;margin-bottom:1.2rem'>"
    f"<strong>Scope:</strong> {display_name} &nbsp;·&nbsp; "
    f"<strong>Layer:</strong> {sel_depth} &nbsp;·&nbsp; "
    f"<strong>Data Ends:</strong> {last_obs_ts.strftime('%b %Y')} &nbsp;·&nbsp; "
    f"<strong>Forecast Horizon:</strong> {horizon_months} months "
    f"(<strong>{start_fcast_date.strftime('%b %Y')} → {end_date.strftime('%b %Y')}</strong>) &nbsp;·&nbsp; "
    f"<strong>{len(has_results)}</strong> parameter(s)</div>",
    unsafe_allow_html=True,
)

# ── model weights ──────────────────────────────────────────────────────────────
with st.expander("🤖 Ensemble Model Details & Weights per Parameter"):
    for m in has_results:
        info   = results[m].get("ensemble_info", {})
        w      = info.get("weights", {})
        maes   = info.get("maes", {})
        slope  = info.get("ols_slope_per_month", 0)
        method = results[m].get("method", "?")
        lab    = metrics[m].get("label", m)
        st.markdown(
            f"<div style='font-size:1.12rem;margin-bottom:6px'>"
            f"<strong>{metrics[m].get('icon','')} {lab}</strong> — <code>{method}</code> &nbsp;|&nbsp; "
            f"OLS slope: <code>{slope:+.5f}</code> per month</div>",
            unsafe_allow_html=True,
        )
        if w:
            wc = st.columns(len(w))
            for col, (model, wv) in zip(wc, w.items()):
                col.metric(model, f"{wv*100:.0f}%", f"MAE {maes.get(model,'?')}")
        st.divider()

# ── monthly quality outlook grid ───────────────────────────────────────────────
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📅 Monthly Quality Outlook</h2>", unsafe_allow_html=True)
SC = {"Safe":"#22c55e","Moderate":"#f59e0b","Poor":"#ef4444","Unknown":"#94a3b8"}
PR = {"Poor":0,"Moderate":1,"Safe":2,"Unknown":3}


def _param_subscore(m_key: str, val: float) -> tuple[float, str]:
    """Compute a continuous 0–100 water quality sub-score and status for a parameter value."""
    status, _ = param_status(m_key, val, schema)
    m_meta = metrics.get(m_key, {})
    sr = m_meta.get("safe_range") or [None, None]
    pr = m_meta.get("poor_range") or [None, None]
    hib = m_meta.get("higher_is_better")
    hist_vals = results[m_key]["historical"].dropna().values
    h_min = float(np.min(hist_vals)) if len(hist_vals) else 0.0
    h_max = float(np.max(hist_vals)) if len(hist_vals) else max(abs(val) * 2, 1.0)
    span  = max(h_max - h_min, 1e-6)

    # Position within historical distribution (0..1)
    rel = np.clip((val - h_min) / span, 0.0, 1.0)
    if hib is False:
        rel = 1.0 - rel
    elif hib is None and sr[0] is not None and sr[1] is not None:
        mid = 0.5 * (float(sr[0]) + float(sr[1]))
        half = max(0.5 * (float(sr[1]) - float(sr[0])), 1e-6)
        rel = np.clip(1.0 - abs(val - mid) / (half * 2.5), 0.0, 1.0)

    if status == "Safe":
        score = 78.0 + 20.0 * float(rel)
    elif status == "Moderate":
        # Continuous interpolation across the Moderate band
        if hib is False and sr[1] is not None and pr[0] is not None and float(pr[0]) > float(sr[1]):
            frac = np.clip((float(pr[0]) - val) / (float(pr[0]) - float(sr[1])), 0.0, 1.0)
        elif hib is True and sr[0] is not None and pr[1] is not None and float(sr[0]) > float(pr[1]):
            frac = np.clip((val - float(pr[1])) / (float(sr[0]) - float(pr[1])), 0.0, 1.0)
        else:
            frac = float(rel)
        score = 48.0 + 28.0 * float(frac)
    elif status == "Poor":
        score = 15.0 + 30.0 * float(rel)
    else:
        score = 50.0 + 35.0 * float(rel)

    return float(np.clip(score, 5.0, 99.5)), status


n_cols = min(horizon_months, 6)
chunks = [list(range(horizon_months))[i:i+n_cols] for i in range(0, horizon_months, n_cols)]
prev_wqi = None

for chunk in chunks:
    cols = st.columns(len(chunk))
    for col, mo in zip(cols, chunk):
        month_label = _month_label_for(mo)
        subscores = []
        statuses  = []
        worst_param_str = ""
        lowest_sc = 999.0

        for m in has_results:
            if mo < len(results[m]["forecast"]):
                v = float(results[m]["forecast"][mo])
                sc, st_label = _param_subscore(m, v)
                subscores.append(sc)
                statuses.append(st_label)
                if sc < lowest_sc:
                    lowest_sc = sc
                    short_lab = metrics[m].get("label", m).split("(")[0].strip()
                    if len(short_lab) > 14:
                        short_lab = short_lab[:12] + "…"
                    u_str = metrics[m].get("unit", "")
                    worst_param_str = f"{short_lab}: {v:.2f} {u_str}".strip()

        wqi = float(np.mean(subscores)) if subscores else 50.0
        n_s = statuses.count("Safe")
        n_m = statuses.count("Moderate")
        n_p = statuses.count("Poor")

        if n_p >= 2 or wqi < 45.0:
            overall = "Poor"
        elif n_p == 1 or n_m >= 1 or wqi < 76.0:
            overall = "Moderate" if wqi < 78.0 else "Safe"
        else:
            overall = "Safe"

        color = SC[overall]
        if prev_wqi is None:
            delta_html = "<span style='color:#94a3b8;font-size:0.84rem'>Baseline</span>"
        else:
            diff = wqi - prev_wqi
            d_col = "#22c55e" if diff > 0.05 else ("#ef4444" if diff < -0.05 else "#94a3b8")
            d_arr = "↑" if diff > 0.05 else ("↓" if diff < -0.05 else "→")
            delta_html = f"<span style='color:{d_col};font-size:0.86rem;font-weight:700'>{d_arr} {diff:+.1f} pts</span>"
        prev_wqi = wqi

        col.markdown(
            f"<div style='background:rgba(10,32,60,0.88);border:2px solid {color}77;"
            f"border-radius:12px;padding:14px 10px;text-align:center;margin-bottom:10px;"
            f"box-shadow:0 4px 12px rgba(0,0,0,0.24)'>"
            f"<div style='font-size:1.04rem;color:#e2e8f0;font-weight:700'>{month_label}</div>"
            f"<div style='font-size:1.35rem;font-weight:800;color:{color};margin-top:4px'>"
            f"{overall} · {wqi:.1f}%</div>"
            f"<div style='margin-top:3px'>{delta_html}</div>"
            f"<div style='font-size:0.84rem;color:#cbd5e1;margin-top:5px;font-weight:600'>"
            f"🟢{n_s} &nbsp;🟡{n_m} &nbsp;🔴{n_p}</div>"
            f"<div style='font-size:0.80rem;color:#94a3b8;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis'>"
            f"{worst_param_str}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("---")

# ── per-parameter charts ───────────────────────────────────────────────────────
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📈 Forecast Charts</h2>", unsafe_allow_html=True)


def _ydomain(vals, pad=0.20):
    v = pd.Series(vals).dropna()
    if v.empty: return [0, 1]
    lo, hi = float(v.min()), float(v.max())
    margin = (hi - lo) * pad if hi != lo else max(abs(hi) * 0.15, 0.01)
    return [lo - margin, hi + margin]


for metric in has_results:
    res  = results[metric]
    lab  = metrics[metric].get("label", metric)
    unit = metrics[metric].get("unit", "")
    icon = metrics[metric].get("icon", "📊")
    hib  = metrics[metric].get("higher_is_better")

    hist_s = res["historical"]
    hist   = pd.DataFrame({"date": pd.to_datetime(hist_s.index), "value": hist_s.values})
    hist["type"]  = "Historical"
    hist["lower"] = hist["value"]
    hist["upper"] = hist["value"]

    fcast = pd.DataFrame({
        "date":  pd.to_datetime(res["future_dates"]),
        "value": res["forecast"],
        "lower": res["lower"],
        "upper": res["upper"],
        "type":  "Forecast",
    })

    if fcast.empty:
        st.warning(f"No forecast for {lab}")
        continue

    last_hist_date = hist["date"].iloc[-1]
    last_hist_val  = float(hist["value"].iloc[-1])

    bridge = pd.DataFrame({
        "date":  [last_hist_date, fcast["date"].iloc[0]],
        "value": [last_hist_val,  fcast["value"].iloc[0]],
    })

    split_rule = pd.DataFrame({"date": [last_hist_date]})
    y_title    = f"{lab} ({unit})" if unit else lab

    change    = res["change"]
    good      = (change > 0 if hib is True else change < 0 if hib is False else None)
    bc        = "#22c55e" if good is True else "#ef4444" if good is False else "#94a3b8"
    mood      = "improving" if good is True else "worsening" if good is False else "changing"
    slope     = res["ensemble_info"].get("ols_slope_per_month", 0)
    slope_dir = "↗" if slope > 1e-6 else ("↘" if slope < -1e-6 else "→")
    method    = res.get("method", "")
    norm_val, norm_label = get_normal_reference(metric, metrics.get(metric, {}))
    norm_badge_html = (
        f" &nbsp; <span style='background:rgba(34,197,94,0.16);border:1px solid #22c55e88;"
        f"color:#4ade80;padding:4px 12px;border-radius:99px;font-size:0.95rem;font-weight:700'>"
        f"{norm_label}</span>"
        if norm_val is not None else ""
    )

    st.markdown(
        f"<div style='margin-top:0.8rem;margin-bottom:0.6rem'>"
        f"<span style='font-size:1.55rem;font-weight:800;color:#f8fafc'>{icon} {lab}</span> &nbsp; "
        f"<span style='background:{bc}28;border:1px solid {bc}66;color:{bc};padding:5px 14px;"
        f"border-radius:99px;font-size:1.0rem;font-weight:700'>"
        f"{'↑' if change>0 else '↓'} {abs(change):.3f} {unit} · {mood}</span>"
        f"{norm_badge_html}"
        f" &nbsp; <span style='color:#cbd5e1;font-size:0.98rem;font-weight:600'>"
        f"{slope_dir} {abs(slope):.4f}/mo · {method}</span></div>",
        unsafe_allow_html=True,
    )

    # ── PANEL 1: full history (expanded) ─────────────────────────────────────
    all_vals = list(hist["value"]) + list(fcast["value"]) + list(fcast["lower"]) + list(fcast["upper"])
    if norm_val is not None:
        all_vals.append(norm_val)
    y_dom_full = _ydomain(all_vals)
    shade_df   = pd.DataFrame({"x1": [last_hist_date], "x2": [fcast["date"].iloc[-1]]})

    p1_layers = [
        alt.Chart(shade_df).mark_rect(color="#38bdf8", opacity=0.10)
        .encode(x="x1:T", x2="x2:T"),

        alt.Chart(hist).mark_line(strokeWidth=2.0, color="#94a3b8")
        .encode(
            x=alt.X("date:T", title="Historical Timeline",
                    axis=alt.Axis(format="%Y", grid=False, labelColor="#e2e8f0", titleColor="#cbd5e1",
                                  labelFontSize=13, titleFontSize=13)),
            y=alt.Y("value:Q", scale=alt.Scale(domain=y_dom_full, zero=False),
                    title=y_title,
                    axis=alt.Axis(grid=True, gridOpacity=0.15,
                                  labelColor="#e2e8f0", titleColor="#f8fafc",
                                  labelFontSize=13, titleFontSize=13,
                                  tickCount=5)),
            tooltip=[alt.Tooltip("date:T", format="%b %Y"),
                     alt.Tooltip("value:Q", format=".3f")],
        ),

        alt.Chart(fcast).mark_area(color="#38bdf8", opacity=0.22)
        .encode(x="date:T",
                y=alt.Y("lower:Q", scale=alt.Scale(domain=y_dom_full, zero=False)),
                y2="upper:Q"),

        alt.Chart(fcast).mark_line(strokeWidth=3.0, color="#38bdf8")
        .encode(x="date:T",
                y=alt.Y("value:Q", scale=alt.Scale(domain=y_dom_full, zero=False))),

        alt.Chart(split_rule).mark_rule(color="#f59e0b", strokeWidth=2.0,
                                         opacity=0.7, strokeDash=[4,3])
        .encode(x="date:T"),
    ]

    if norm_val is not None:
        norm_df_p1 = pd.DataFrame({"y": [norm_val], "label": [norm_label]})
        p1_layers.append(
            alt.Chart(norm_df_p1)
            .mark_rule(color="#22c55e", strokeWidth=2.2, strokeDash=[6, 4])
            .encode(
                y=alt.Y("y:Q", scale=alt.Scale(domain=y_dom_full, zero=False)),
                tooltip=[alt.Tooltip("label:N", title="Reference Standard")],
            )
        )

    p1 = (
        alt.layer(*p1_layers)
        .properties(height=180,
                    title=alt.TitleParams("Full Historical Context — Shaded Zone = Forecast Horizon",
                                          color="#cbd5e1", fontSize=14, anchor="start"))
        .configure_view(strokeWidth=0)
        .interactive()
    )

    # ── PANEL 2: zoomed — last 12mo history + forecast ────────────────────────
    zoom_start = last_hist_date - pd.DateOffset(months=12)
    hist_zoom  = hist[hist["date"] >= zoom_start].copy()

    zoom_vals  = (list(hist_zoom["value"]) + list(fcast["value"]) +
                  list(fcast["lower"]) + list(fcast["upper"]))
    if norm_val is not None:
        zoom_vals.append(norm_val)
    y_dom_zoom = _ydomain(zoom_vals)
    annot_y    = y_dom_zoom[1]

    now_df = pd.DataFrame({
        "date": [last_hist_date],
        "value": [annot_y],
        "text": [f"END OF DATA ({last_hist_date.strftime('%b %Y')})"],
    })

    p2_layers = [
        alt.Chart(fcast).mark_area(color="#38bdf8", opacity=0.24)
        .encode(
            x="date:T",
            y=alt.Y("lower:Q", scale=alt.Scale(domain=y_dom_zoom, zero=False)),
            y2="upper:Q",
            tooltip=[
                alt.Tooltip("date:T", format="%b %Y", title="Month"),
                alt.Tooltip("value:Q", format=".3f", title="Forecast"),
                alt.Tooltip("lower:Q", format=".3f", title="Lower 95%"),
                alt.Tooltip("upper:Q", format=".3f", title="Upper 95%"),
            ],
        ),

        alt.Chart(hist_zoom)
        .mark_line(strokeWidth=2.8, color="#cbd5e1",
                   point=alt.OverlayMarkDef(color="#cbd5e1", size=65, filled=True))
        .encode(
            x=alt.X("date:T", title="Month",
                    axis=alt.Axis(format="%b %Y", labelAngle=-30,
                                  grid=False, labelColor="#f1f5f9", titleColor="#f8fafc",
                                  labelFontSize=13, titleFontSize=14)),
            y=alt.Y("value:Q", title=y_title,
                    scale=alt.Scale(domain=y_dom_zoom, zero=False),
                    axis=alt.Axis(grid=True, gridOpacity=0.15,
                                  labelColor="#f1f5f9", titleColor="#f8fafc",
                                  labelFontSize=13, titleFontSize=14)),
            tooltip=[alt.Tooltip("date:T", format="%b %Y"),
                     alt.Tooltip("value:Q", format=".3f", title=f"Observed {lab}")],
        ),

        alt.Chart(bridge)
        .mark_line(strokeWidth=2.5, color="#38bdf8", strokeDash=[5,3])
        .encode(x="date:T",
                y=alt.Y("value:Q", scale=alt.Scale(domain=y_dom_zoom, zero=False))),

        alt.Chart(fcast)
        .mark_line(strokeWidth=3.2, color="#38bdf8",
                   point=alt.OverlayMarkDef(color="#38bdf8", size=70 if horizon_months <= 24 else 45,
                                            filled=True, stroke="#0ea5e9",
                                            strokeWidth=2))
        .encode(
            x="date:T",
            y=alt.Y("value:Q", scale=alt.Scale(domain=y_dom_zoom, zero=False)),
            tooltip=[
                alt.Tooltip("date:T", format="%b %Y", title="Forecast Month"),
                alt.Tooltip("value:Q", format=".3f", title=f"Forecast {lab}"),
                alt.Tooltip("lower:Q", format=".3f", title="Lower 95%"),
                alt.Tooltip("upper:Q", format=".3f", title="Upper 95%"),
            ],
        ),

        alt.Chart(split_rule)
        .mark_rule(color="#f59e0b", strokeWidth=2.5, strokeDash=[6,3])
        .encode(x="date:T"),

        alt.Chart(now_df)
        .mark_text(fontSize=12, fontWeight="bold", color="#f59e0b",
                   align="center", dy=-14)
        .encode(x="date:T",
                y=alt.Y("value:Q", scale=alt.Scale(domain=y_dom_zoom, zero=False)),
                text="text:N"),
    ]

    if norm_val is not None:
        norm_df_p2 = pd.DataFrame({
            "y": [norm_val],
            "label": [norm_label],
        })
        p2_layers.append(
            alt.Chart(norm_df_p2)
            .mark_rule(color="#22c55e", strokeWidth=2.6, strokeDash=[6, 4])
            .encode(
                y=alt.Y("y:Q", scale=alt.Scale(domain=y_dom_zoom, zero=False)),
                tooltip=[alt.Tooltip("label:N", title="Reference Standard")],
            )
        )

    p2 = (
        alt.layer(*p2_layers)
        .properties(height=360,
                    title=alt.TitleParams(
                        f"Last 12 Months Observed + {horizon_months}-Month Forecast  (Shaded Band = 95% Confidence Interval)",
                        color="#e2e8f0", fontSize=15, anchor="start"))
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#f1f5f9", titleColor="#f8fafc", labelFontSize=13, titleFontSize=14)
        .interactive()
    )

    st.altair_chart(p1, use_container_width=True)
    st.altair_chart(p2, use_container_width=True)
    st.markdown("---")

# ── forecast table ─────────────────────────────────────────────────────────────
st.markdown("<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📋 Monthly Forecast Table</h2>", unsafe_allow_html=True)

rows = []
export_rows = []
for mo in range(horizon_months):
    month_label = _month_label_for(mo)
    row = {"Month": month_label}
    exp_row = {"Month": month_label}
    for m in has_results:
        lab  = metrics[m].get("label", m)
        unit = metrics[m].get("unit", "")
        fc, lo, hi = results[m]["forecast"], results[m]["lower"], results[m]["upper"]
        if mo < len(fc):
            row[lab] = f"{fc[mo]:.3f} {unit}  [{lo[mo]:.2f}–{hi[mo]:.2f}]".strip()
            col_prefix = f"{lab} ({unit})" if unit else lab
            exp_row[f"{col_prefix} Forecast"]   = round(float(fc[mo]), 4)
            exp_row[f"{col_prefix} Lower 95%"]  = round(float(lo[mo]), 4)
            exp_row[f"{col_prefix} Upper 95%"]  = round(float(hi[mo]), 4)
    rows.append(row)
    export_rows.append(exp_row)

forecast_table_df  = pd.DataFrame(rows)
forecast_export_df = pd.DataFrame(export_rows)

dl_col1, dl_col2, _ = st.columns([1.2, 1.3, 3.5])
file_stem = f"coastalwatch_forecast_{horizon_months}mo_{datetime.today().strftime('%Y%m%d')}"

with dl_col1:
    csv_bytes = forecast_export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Forecast (CSV)",
        data=csv_bytes,
        file_name=f"{file_stem}.csv",
        mime="text/csv",
        use_container_width=True,
    )

with dl_col2:
    excel_buf = io.BytesIO()
    with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
        forecast_table_df.to_excel(writer, index=False, sheet_name="Summary Table")
        forecast_export_df.to_excel(writer, index=False, sheet_name="Numeric Details")
    st.download_button(
        label="📥 Download Forecast (Excel .xlsx)",
        data=excel_buf.getvalue(),
        file_name=f"{file_stem}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

render_large_table(forecast_table_df, max_height=540 if horizon_months > 18 else None)

# ── change summary ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"<h2 style='font-size:2.0rem;margin-bottom:0.6rem'>📉 Projected Change: Current → {end_date.strftime('%b %Y')}</h2>", unsafe_allow_html=True)

chg_cols = st.columns(min(len(has_results), 4))
for idx, m in enumerate(has_results):
    col   = chg_cols[idx % len(chg_cols)]
    res_m = results[m]
    lab   = metrics[m].get("label", m)
    unit  = metrics[m].get("unit", "")
    hib   = metrics[m].get("higher_is_better")
    change = res_m["change"]
    good   = (change > 0 if hib is True else change < 0 if hib is False else None)
    color  = "#22c55e" if good is True else "#ef4444" if good is False else "#38bdf8"
    with col:
        st.markdown(
            kpi_box(
                f"{metrics[m].get('icon','')} {lab}",
                f"{res_m['end_value']:.3f} {unit}".strip(),
                sub=f"Delta: {change:+.3f} {unit} (from {res_m['current']:.3f})",
                color=color,
            ),
            unsafe_allow_html=True,
        )

# ── AI analysis ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<h2 style='font-size:2.1rem;margin-bottom:0.6rem'>🌊 AI Degradation Analysis</h2>", unsafe_allow_html=True)

if st.button("🤖 Generate AI Analysis", type="primary"):
    fc_summary = {
        m: {"current": results[m]["current"], "day7": results[m]["end_value"],
            "change":  results[m]["change"],  "forecast": results[m]["forecast"]}
        for m in has_results
    }
    with st.spinner("Generating…"):
        analysis = degradation_forecast_analysis(schema, fc_summary, horizon_months=horizon_months)
    st.session_state["forecast_analysis"] = analysis

if "forecast_analysis" in st.session_state:
    clean_text = st.session_state["forecast_analysis"]
    # Strip any residual "(2 sentences)" or "(1 sentence)" meta-labels
    clean_text = re.sub(r"\s*\(\d+[\s\u202f\u00a0]*sentences?\)", "", clean_text, flags=re.IGNORECASE)
    # Convert markdown bold **...** into crisp HTML <strong> tags and preserve line breaks
    formatted_html = re.sub(r"\*\*(.*?)\*\*", r"<strong style='color:#7dd3fc'>\1</strong>", clean_text)
    formatted_html = formatted_html.replace("\n", "<br>")

    st.markdown(
        f"<div style='background:rgba(10,32,60,0.92);border-left:5px solid #f59e0b;"
        f"border-radius:0 14px 14px 0;padding:22px 28px;"
        f"font-size:1.15rem;color:#f1f5f9;line-height:1.9;box-shadow:0 6px 24px rgba(0,0,0,0.3)'>"
        f"🌊 {formatted_html}</div>",
        unsafe_allow_html=True,
    )
