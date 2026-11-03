"""
core/theme.py — Shared underwater / ocean gradient theme, typography scaling,
and styled HTML table/KPI helpers for all CoastalWatch pages.
"""
from __future__ import annotations
import pandas as pd
import streamlit as st


def apply_ocean_theme() -> None:
    """Injects an underwater ocean gradient background, marine SVG reef silhouette,
    modern typography (Outfit + Plus Jakarta Sans), and sleek command-center sidebar navigation."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Outfit:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        /* ── Global Typography ── */
        html, body, [class*="css"], [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        }
        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* ── Underwater Deep Ocean Gradient Background ── */
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 20% 8%, rgba(14, 165, 233, 0.22) 0%, transparent 45%),
                radial-gradient(ellipse at 80% 15%, rgba(20, 184, 166, 0.18) 0%, transparent 50%),
                radial-gradient(circle at 50% 95%, rgba(6, 95, 70, 0.25) 0%, transparent 45%),
                linear-gradient(180deg, #041326 0%, #07223f 35%, #093054 70%, #051c33 100%) !important;
            background-attachment: fixed !important;
            color: #f1f5f9;
        }

        /* Subtle underwater light rays + coral/kelp SVG reef at bottom */
        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            background-image:
                repeating-linear-gradient(
                    115deg,
                    rgba(56, 189, 248, 0.03) 0px,
                    rgba(56, 189, 248, 0.03) 40px,
                    transparent 40px,
                    transparent 120px
                ),
                url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 320' preserveAspectRatio='none'%3E%3Cpath fill='%23064e3b' fill-opacity='0.22' d='M0,288L48,272C96,256,192,224,288,218.7C384,213,480,235,576,245.3C672,256,768,256,864,234.7C960,213,1056,171,1152,165.3C1248,160,1344,192,1392,208L1440,224L1440,320L0,320Z'/%3E%3Cpath fill='%230284c7' fill-opacity='0.14' d='M0,256L60,245.3C120,235,240,213,360,218.7C480,224,600,256,720,266.7C840,277,960,267,1080,240C1200,213,1320,171,1380,149.3L1440,128L1440,320L0,320Z'/%3E%3Cg fill='%2338bdf8' fill-opacity='0.18'%3E%3Ccircle cx='180' cy='80' r='4'/%3E%3Ccircle cx='195' cy='60' r='2.5'/%3E%3Ccircle cx='520' cy='110' r='3.5'/%3E%3Ccircle cx='890' cy='70' r='5'/%3E%3Ccircle cx='905' cy='45' r='2.5'/%3E%3Ccircle cx='1240' cy='95' r='4'/%3E%3C/g%3E%3Cg fill='%232dd4bf' fill-opacity='0.22'%3E%3Cpath d='M110,320 Q125,260 105,210 Q135,250 125,320 Z'/%3E%3Cpath d='M130,320 Q150,270 135,230 Q160,265 145,320 Z'/%3E%3Cpath d='M1310,320 Q1295,250 1320,200 Q1285,245 1295,320 Z'/%3E%3Cpath d='M1335,320 Q1355,260 1335,215 Q1365,255 1350,320 Z'/%3E%3C/g%3E%3C/svg%3E");
            background-position: top left, bottom center;
            background-repeat: repeat, no-repeat;
            background-size: 100% 100%, 100% 260px;
        }

        [data-testid="stHeader"] {
            background: rgba(4, 19, 38, 0.65) !important;
            backdrop-filter: blur(8px);
        }

        /* ── Sleek Marine Command-Center Sidebar & Navigation ── */
        [data-testid="stSidebar"] {
            background:
                radial-gradient(circle at 50% 0%, rgba(14, 165, 233, 0.22) 0%, transparent 55%),
                linear-gradient(180deg, #031224 0%, #072646 55%, #053348 100%) !important;
            border-right: 1.5px solid rgba(56, 189, 248, 0.32) !important;
            box-shadow: 6px 0 28px rgba(0, 0, 0, 0.45) !important;
        }
        [data-testid="stSidebar"] * {
            font-size: 1.02rem;
        }

        /* Brand Header above Sidebar Navigation */
        [data-testid="stSidebarNav"] {
            padding-top: 1.1rem !important;
            padding-bottom: 1.0rem !important;
            border-bottom: 1px solid rgba(56, 189, 248, 0.25) !important;
        }
        [data-testid="stSidebarNav"]::before {
            content: "🌊 COASTALWATCH";
            display: block;
            font-family: 'Outfit', sans-serif !important;
            font-size: 1.18rem;
            font-weight: 800;
            letter-spacing: 0.10em;
            color: #7dd3fc;
            margin: 0 16px 14px 16px;
            padding: 10px 14px;
            border-radius: 10px;
            background: linear-gradient(90deg, rgba(14, 116, 144, 0.42), rgba(15, 23, 42, 0.5));
            border: 1px solid rgba(56, 189, 248, 0.35);
            text-align: center;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        }

        /* Navigation Pill Items */
        [data-testid="stSidebarNav"] ul {
            padding: 0 10px !important;
        }
        [data-testid="stSidebarNav"] ul li {
            margin-bottom: 8px !important;
        }
        [data-testid="stSidebarNav"] ul li a {
            border-radius: 12px !important;
            padding: 11px 16px !important;
            background: rgba(12, 36, 66, 0.62) !important;
            border: 1px solid rgba(56, 189, 248, 0.16) !important;
            transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1) !important;
            display: flex !important;
            align-items: center !important;
        }
        [data-testid="stSidebarNav"] ul li a span {
            font-family: 'Outfit', sans-serif !important;
            font-size: 1.12rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em !important;
            color: #cbd5e1 !important;
            text-transform: capitalize !important;
        }

        /* Page Icons for the 4 Nav Tabs */
        [data-testid="stSidebarNav"] ul li:nth-child(1) a::before {
            content: "🏠";
            margin-right: 10px;
            font-size: 1.15rem;
        }
        [data-testid="stSidebarNav"] ul li:nth-child(2) a::before {
            content: "📊";
            margin-right: 10px;
            font-size: 1.15rem;
        }
        [data-testid="stSidebarNav"] ul li:nth-child(3) a::before {
            content: "🔮";
            margin-right: 10px;
            font-size: 1.15rem;
        }
        [data-testid="stSidebarNav"] ul li:nth-child(4) a::before {
            content: "🗺️";
            margin-right: 10px;
            font-size: 1.15rem;
        }

        /* Hover state on Nav Tabs */
        [data-testid="stSidebarNav"] ul li a:hover {
            background: rgba(14, 116, 144, 0.38) !important;
            border-color: rgba(56, 189, 248, 0.65) !important;
            transform: translateX(4px) !important;
            box-shadow: 0 4px 16px rgba(14, 165, 233, 0.25) !important;
        }
        [data-testid="stSidebarNav"] ul li a:hover span {
            color: #f8fafc !important;
        }

        /* Active / Selected Nav Tab */
        [data-testid="stSidebarNav"] ul li a[aria-current="page"] {
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.42) 0%, rgba(20, 184, 166, 0.25) 100%) !important;
            border: 1px solid rgba(56, 189, 248, 0.75) !important;
            border-left: 5px solid #38bdf8 !important;
            box-shadow: 0 6px 20px rgba(14, 165, 233, 0.32) !important;
        }
        [data-testid="stSidebarNav"] ul li a[aria-current="page"] span {
            color: #ffffff !important;
            font-weight: 800 !important;
        }

        /* Enlarge Section Titles & Subheaders with Outfit font */
        h1, h2, h3, h4, [data-testid="stSubheader"] {
            font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif !important;
        }
        h1 {
            font-size: 2.6rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.01em;
        }
        h2, [data-testid="stSubheader"] {
            font-size: 1.85rem !important;
            font-weight: 700 !important;
            color: #f8fafc !important;
            margin-top: 0.6rem !important;
        }
        h3 {
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            color: #e2e8f0 !important;
        }
        h4 {
            font-size: 1.3rem !important;
            font-weight: 700 !important;
            color: #e2e8f0 !important;
        }

        /* Enlarge Streamlit Metric widgets */
        [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] {
            font-size: 1.05rem !important;
            font-weight: 600 !important;
            color: #cbd5e1 !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.95rem !important;
            font-weight: 800 !important;
            color: #f8fafc !important;
        }

        /* Enlarge expander headers & selectboxes */
        [data-testid="stExpander"] summary p {
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            color: #e2e8f0 !important;
        }
        label p {
            font-size: 1.02rem !important;
            font-weight: 600 !important;
            color: #cbd5e1 !important;
        }

        /* Custom large HTML tables */
        .cw-table-wrap {
            overflow-x: auto;
            border-radius: 12px;
            border: 1px solid rgba(56, 189, 248, 0.28);
            background: rgba(8, 28, 52, 0.82);
            backdrop-filter: blur(8px);
            margin-bottom: 1rem;
        }
        table.cw-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 1.06rem;
            color: #f1f5f9;
        }
        table.cw-table th {
            background: rgba(14, 116, 144, 0.38);
            color: #7dd3fc;
            font-weight: 700;
            text-align: left;
            padding: 12px 16px;
            border-bottom: 1px solid rgba(56, 189, 248, 0.3);
            font-size: 1.08rem;
        }
        table.cw-table td {
            padding: 11px 16px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            font-size: 1.05rem;
        }
        table.cw-table tr:hover td {
            background: rgba(56, 189, 248, 0.09);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_large_table(df: pd.DataFrame, max_height: int | None = None) -> None:
    """Render a DataFrame as a crisp, large-font ocean-themed HTML table."""
    if df is None or df.empty:
        return
    html_table = df.to_html(index=False, classes="cw-table", border=0, escape=True)
    style_extra = f"max-height:{max_height}px;overflow-y:auto;" if max_height else ""
    st.markdown(
        f"<div class='cw-table-wrap' style='{style_extra}'>{html_table}</div>",
        unsafe_allow_html=True,
    )


def kpi_box(label: str, value: str, sub: str = "", color: str = "#38bdf8", value_size: str = "1.85rem") -> str:
    """Return HTML string for a large, readable KPI box that never truncates text."""
    sub_html = (
        f"<div style='font-size:0.92rem;color:#94a3b8;margin-top:4px;font-weight:500'>{sub}</div>"
        if sub else ""
    )
    return (
        f"<div style='background:rgba(10, 32, 60, 0.82);border:1.5px solid {color}55;"
        f"border-radius:12px;padding:16px 14px;text-align:center;margin-bottom:10px;"
        f"box-shadow:0 4px 16px rgba(0,0,0,0.22);backdrop-filter:blur(6px)'>"
        f"<div style='font-size:1.0rem;color:#cbd5e1;font-weight:600;letter-spacing:0.02em'>{label}</div>"
        f"<div style='font-size:{value_size};font-weight:800;color:{color};margin-top:6px;line-height:1.2;word-break:break-word'>{value}</div>"
        f"{sub_html}"
        f"</div>"
    )


# Standard universal "Normal / Good Quality" reference values for coastal/marine water parameters
_DEFAULT_GOOD_LEVELS: list[tuple[list[str], float]] = [
    (["orthophosphate", "phosphate", "po4"], 0.05),
    (["ammonia", "nh3", "nh4"], 0.20),
    (["biochemical oxygen demand", "biological oxygen demand", "bod"], 2.00),
    (["dissolved oxygen", "do_", "oxygen"], 8.00),
    (["ph"], 7.80),
    (["temperature", "temp"], 14.00),
    (["nitrogen", "total nitrogen", "tn"], 0.50),
    (["nitrate", "no3"], 1.00),
    (["nitrite", "no2"], 0.05),
    (["turbidity", "ntu"], 5.00),
    (["salinity", "psu"], 34.00),
    (["chlorophyll", "chl"], 2.50),
    (["ccme", "wqi"], 80.00),
]


def get_normal_reference(metric_key: str, meta: dict) -> tuple[float | None, str]:
    """
    Return (normal_value, label_text) representing the universal 'Normal / Good Quality'
    benchmark for a water quality parameter so charts can render a horizontal dotted reference line.
    """
    label = str(meta.get("label", metric_key))
    unit  = str(meta.get("unit", "")).strip()
    sr    = meta.get("safe_range") or [None, None]
    hib   = meta.get("higher_is_better")
    combined_name = f"{metric_key} {label}".lower()

    val: float | None = None

    # 1. Check if pH or Temperature (optimum midpoint parameters)
    if "ph" in combined_name.split() or metric_key.lower() == "ph" or label.lower() == "ph":
        val = 7.80
    elif "temp" in combined_name:
        if sr[0] is not None and sr[1] is not None:
            val = round(0.5 * (float(sr[0]) + float(sr[1])), 2)
        else:
            val = 14.00
    # 2. Check safe_range from schema
    elif hib is False and sr[1] is not None:
        val = float(sr[1])
    elif hib is True and sr[0] is not None:
        val = float(sr[0])
    elif sr[0] is not None and sr[1] is not None:
        val = round(0.5 * (float(sr[0]) + float(sr[1])), 3)

    # 3. Fallback to built-in universal coastal water quality standards
    if val is None:
        for tokens, default_v in _DEFAULT_GOOD_LEVELS:
            if any(t in combined_name for t in tokens):
                val = default_v
                break

    if val is None:
        return None, ""

    unit_suffix = f" {unit}" if unit else ""
    fmt_val = f"{val:g}"
    return val, f"✓ Good / Normal Level: {fmt_val}{unit_suffix}"
