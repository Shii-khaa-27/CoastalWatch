"""
core/detector.py  —  FINAL FIXED VERSION
Key fixes:
  1. Active Groq model fallback chain (openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b, etc.)
     + dynamic model lookup if hardcoded models are ever retired by Groq.
  2. Direct .streamlit/secrets.toml reader fallback so keys work without restarting Streamlit.
  3. Built-in water quality parameter knowledge base (units, safe/poor ranges, icons, groups)
     so both LLM and heuristic modes always have accurate thresholds and never show 'Unknown' or '()'.
  4. Guaranteed detection of Country, Waterbody Type, Date, and Location columns.
"""
from __future__ import annotations
import hashlib, json, os, pathlib, re, time
import numpy as np
import pandas as pd
import streamlit as st

try:
    from groq import Groq, RateLimitError
    GROQ_OK = True
except ImportError:
    GROQ_OK = False

SCHEMA_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
COMMENTARY_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "llama-3.1-8b-instant",
]
METRIC_BATCH = 8


# ── Built-in Water Quality Domain Knowledge ───────────────────────────────────
# Used to fill in missing units, safe_range, poor_range, higher_is_better, group, icon
_KNOWN_PARAM_RULES = [
    {
        "match": ["ammonia", "nh3", "nh4"],
        "label": "Ammonia", "unit": "mg/l", "icon": "🧪", "group": "nutrients",
        "higher_is_better": False, "safe_range": [0.0, 0.5], "poor_range": [None, 2.0], "clamp": [0.0, 500.0],
    },
    {
        "match": ["biochemical oxygen demand", "biological oxygen demand", "bod", "bod5"],
        "label": "Biochemical Oxygen Demand", "unit": "mg/l", "icon": "🦠", "group": "oxygen",
        "higher_is_better": False, "safe_range": [0.0, 3.0], "poor_range": [None, 6.0], "clamp": [0.0, 1000.0],
    },
    {
        "match": ["chemical oxygen demand", "cod"],
        "label": "Chemical Oxygen Demand", "unit": "mg/l", "icon": "⚗️", "group": "oxygen",
        "higher_is_better": False, "safe_range": [0.0, 20.0], "poor_range": [None, 50.0], "clamp": [0.0, 2000.0],
    },
    {
        "match": ["dissolved oxygen", "do_", "do (", "oxygen"],
        "label": "Dissolved Oxygen", "unit": "mg/l", "icon": "🫧", "group": "oxygen",
        "higher_is_better": True, "safe_range": [6.5, 14.0], "poor_range": [4.0, None], "clamp": [0.0, 30.0],
    },
    {
        "match": ["orthophosphate", "phosphate", "po4", "phosphorus"],
        "label": "Orthophosphate", "unit": "mg/l", "icon": "🧫", "group": "nutrients",
        "higher_is_better": False, "safe_range": [0.0, 0.1], "poor_range": [None, 0.5], "clamp": [0.0, 200.0],
    },
    {
        "match": ["ph ", "ph(", "ph_"],
        " exact": ["ph"],
        "label": "pH", "unit": "pH units", "icon": "⚖️", "group": "physical",
        "higher_is_better": True, "safe_range": [6.5, 8.5], "poor_range": [6.0, 9.0], "clamp": [0.0, 14.0],
    },
    {
        "match": ["temperature", "temp"],
        "label": "Temperature", "unit": "°C", "icon": "🌡️", "group": "physical",
        "higher_is_better": False, "safe_range": [5.0, 25.0], "poor_range": [0.0, 32.0], "clamp": [-5.0, 50.0],
    },
    {
        "match": ["nitrate", "no3"],
        "label": "Nitrate", "unit": "mg/l", "icon": "🌿", "group": "nutrients",
        "higher_is_better": False, "safe_range": [0.0, 3.0], "poor_range": [None, 10.0], "clamp": [0.0, 500.0],
    },
    {
        "match": ["nitrite", "no2"],
        "label": "Nitrite", "unit": "mg/l", "icon": "🌱", "group": "nutrients",
        "higher_is_better": False, "safe_range": [0.0, 0.1], "poor_range": [None, 1.0], "clamp": [0.0, 100.0],
    },
    {
        "match": ["nitrogen", "total nitrogen", "tn", "kjeldahl"],
        "label": "Nitrogen", "unit": "mg/l", "icon": "🍃", "group": "nutrients",
        "higher_is_better": False, "safe_range": [0.0, 3.0], "poor_range": [None, 10.0], "clamp": [0.0, 500.0],
    },
    {
        "match": ["ccme_values", "ccme_value", "wqi", "water quality index"],
        "label": "CCME WQI Score", "unit": "score", "icon": "🏅", "group": "other",
        "higher_is_better": True, "safe_range": [80.0, 100.0], "poor_range": [45.0, None], "clamp": [0.0, 100.0],
    },
    {
        "match": ["turbidity", "ntu"],
        "label": "Turbidity", "unit": "NTU", "icon": "🌫️", "group": "physical",
        "higher_is_better": False, "safe_range": [0.0, 5.0], "poor_range": [None, 25.0], "clamp": [0.0, 5000.0],
    },
    {
        "match": ["salinity", "psu"],
        "label": "Salinity", "unit": "PSU", "icon": "🧂", "group": "physical",
        "higher_is_better": True, "safe_range": [30.0, 37.0], "poor_range": [20.0, 42.0], "clamp": [0.0, 50.0],
    },
    {
        "match": ["conductivity", "cond", "ec"],
        "label": "Conductivity", "unit": "µS/cm", "icon": "⚡", "group": "physical",
        "higher_is_better": False, "safe_range": [50.0, 1500.0], "poor_range": [None, 3000.0], "clamp": [0.0, 100000.0],
    },
    {
        "match": ["coliform", "e. coli", "e.coli", "fecal", "faecal", "enterococci", "bacteria"],
        "label": "Coliform Bacteria", "unit": "CFU/100mL", "icon": "🔬", "group": "biological",
        "higher_is_better": False, "safe_range": [0.0, 200.0], "poor_range": [None, 1000.0], "clamp": [0.0, 1e7],
    },
    {
        "match": ["chlorophyll", "chl"],
        "label": "Chlorophyll-a", "unit": "µg/L", "icon": "🟢", "group": "biological",
        "higher_is_better": False, "safe_range": [0.0, 5.0], "poor_range": [None, 20.0], "clamp": [0.0, 1000.0],
    },
    {
        "match": ["suspended solids", "tss", "total solids", "tds"],
        "label": "Suspended Solids", "unit": "mg/l", "icon": "🪨", "group": "solids",
        "higher_is_better": False, "safe_range": [0.0, 25.0], "poor_range": [None, 100.0], "clamp": [0.0, 10000.0],
    },
]


def _match_known_param(col_name: str) -> dict | None:
    c_low = col_name.lower().strip()
    for rule in _KNOWN_PARAM_RULES:
        if c_low in rule.get(" exact", []):
            return rule
        if any(tok in c_low for tok in rule["match"]):
            return rule
    return None


def _extract_label_and_unit(col_name: str, existing_label: str = "", existing_unit: str = "") -> tuple[str, str]:
    """Extract clean label and unit from column names like 'Ammonia (mg/l)'."""
    m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", col_name.strip())
    if m:
        base_label = m.group(1).strip()
        parsed_unit = m.group(2).strip()
    else:
        base_label = col_name.strip()
        parsed_unit = ""

    unit = (existing_unit or parsed_unit).strip()
    if unit.lower() in ["cel", "celsius", "deg c", "degc"]:
        unit = "°C"
    elif unit.lower() == "ph units":
        unit = "pH"

    label = (existing_label or base_label).strip()
    # Strip redundant unit in parentheses from label if unit is already set
    if unit:
        label = re.sub(r"\s*\([^)]*\)\s*$", "", label).strip() or base_label
    return label, unit


# ── API key ────────────────────────────────────────────────────────────────────

def _key() -> str:
    # 1. Check Streamlit secrets
    try:
        if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
            k = str(st.secrets["GROQ_API_KEY"]).strip()
            if k and k != "gsk_your_key_here" and len(k) > 10:
                return k
    except Exception:
        pass

    # 2. Check environment variable
    k = os.environ.get("GROQ_API_KEY", "").strip()
    if k and k != "gsk_your_key_here" and len(k) > 10:
        return k

    # 3. Direct read from .streamlit/secrets.toml (works even if edited while Streamlit is running)
    try:
        secrets_path = pathlib.Path(".streamlit/secrets.toml")
        if not secrets_path.exists():
            secrets_path = pathlib.Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"
        if secrets_path.exists():
            txt = secrets_path.read_text(encoding="utf-8")
            m = re.search(r'GROQ_API_KEY\s*=\s*["\']([^"\']+)["\']', txt)
            if m:
                k = m.group(1).strip()
                if k and k != "gsk_your_key_here" and len(k) > 10:
                    return k
    except Exception:
        pass

    return ""


# ── Groq call with model fallback & retry ─────────────────────────────────────

def _strip_thinking(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def _call(models: list[str] | str, prompt: str, max_tokens: int) -> str:
    client = Groq(api_key=_key())
    model_list = [models] if isinstance(models, str) else list(models)
    # Reasoning models on Groq share max_tokens with internal reasoning tokens
    effective_tokens = max(max_tokens, 2048)

    last_err = None
    for model in model_list:
        for attempt in range(2):
            try:
                r = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=effective_tokens,
                )
                content = r.choices[0].message.content or ""
                cleaned = _strip_thinking(content)
                if cleaned:
                    return cleaned
            except RateLimitError as e:
                last_err = e
                wait = [5, 15][attempt]
                time.sleep(wait)
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                # If model is deprecated/not found or decommissioned, immediately try next model in list
                if "model_not_found" in err_str or "404" in err_str or "decommissioned" in err_str or "not exist" in err_str:
                    break
                break

    # Dynamic fallback: query active models from Groq account
    try:
        avail_models = [
            m.id for m in client.models.list().data
            if not any(x in m.id.lower() for x in ["whisper", "guard", "orpheus", "tts", "embed"])
        ]
        for dyn_model in avail_models:
            if dyn_model in model_list:
                continue
            try:
                r = client.chat.completions.create(
                    model=dyn_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=effective_tokens,
                )
                content = _strip_thinking(r.choices[0].message.content or "")
                if content:
                    return content
            except Exception:
                continue
    except Exception:
        pass

    raise RuntimeError(f"Groq API error: {last_err}")


# ── Bulletproof JSON extractor ─────────────────────────────────────────────────

def _extract_json(raw: str) -> dict:
    """
    Extract JSON from LLM response no matter how it's wrapped.
    Uses brace-counting so truncated/fenced/prefixed responses all work.
    """
    if not raw or not raw.strip():
        raise ValueError("Empty LLM response")

    text = _strip_thinking(raw)

    # strip markdown fences
    text = re.sub(r"^```(?:json|JSON)?\s*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$",               "", text, flags=re.MULTILINE)
    text = text.strip()

    # locate outermost { ... } using brace-counting
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found. Response: {raw[:200]}")

    depth, end, in_str, esc = 0, -1, False, False
    for i, ch in enumerate(text[start:], start):
        if esc:
            esc = False; continue
        if ch == "\\" and in_str:
            esc = True; continue
        if ch == '"' and not esc:
            in_str = not in_str; continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i; break

    if end == -1:
        raise ValueError(f"JSON object not closed. Response: {raw[:200]}")

    js = text[start:end + 1]

    # patch common LLM mistakes
    js = re.sub(r",(\s*[}\]])", r"\1", js)         # trailing commas
    js = re.sub(r":\s*None\b",  ": null",   js)
    js = re.sub(r":\s*True\b",  ": true",   js)
    js = re.sub(r":\s*False\b", ": false",  js)
    if '"' not in js and "'" in js:
        js = js.replace("'", '"')

    return json.loads(js)


def _hash(df: pd.DataFrame) -> str:
    payload = str(df.columns.tolist()) + str(len(df)) + df.head(3).astype(str).to_csv()
    return hashlib.md5(payload.encode()).hexdigest()


# ── Prompt: structural columns (Stage 1) ──────────────────────────────────────

def _prompt_structural(cols: list, rows: list, unique_hints: dict) -> str:
    return f"""You are a water quality data scientist.
Return ONLY a JSON object. No markdown. No explanation. Just JSON.

CSV columns: {json.dumps(cols)}
Dataset overview hints: {json.dumps(unique_hints, default=str)}
Sample rows (3): {json.dumps(rows, default=str)}

Return this exact JSON:
{{
  "date_col":          "<exact column name with dates, or null>",
  "location_col":      "<exact column name for station/area/site, or null>",
  "country_col":       "<exact column name for country, or null>",
  "waterbody_col":     "<exact column name for depth/layer/waterbody type, or null>",
  "skip_cols":         ["<columns that are categorical text ratings like CCME_WQI, IDs, or row numbers — not numeric measurements>"],
  "detected_location": "<all countries or regions present in the dataset>",
  "dataset_summary":   "<two sentences describing this multi-region water quality dataset, mentioning all countries, waterbody types, and key parameters measured>"
}}"""


# ── Prompt: one batch of metrics (Stage 2, called multiple times) ──────────────

def _prompt_batch(batch_cols: list, rows: list) -> str:
    return f"""You are a water quality scientist.
Return ONLY a JSON object. No markdown. No explanation. Just JSON.

Classify EXACTLY these numeric water quality columns: {json.dumps(batch_cols)}
Sample data: {json.dumps(rows, default=str)}

Return this exact JSON — one entry per numeric measurement column:
{{
  "metrics": {{
    "<snake_case_key>": {{
      "original_col":     "<exact column name from the list above>",
      "label":            "<clean human-readable parameter name without unit>",
      "unit":             "<unit e.g. mg/l, pH, °C, NTU, PSU, score>",
      "icon":             "<one relevant emoji>",
      "group":            "<oxygen|nutrients|physical|biological|solids|other>",
      "higher_is_better": true,
      "safe_range":       [6.5, 14.0],
      "poor_range":       [4.0, null],
      "clamp":            [0, 30]
    }}
  }}
}}

Rules:
- snake_case keys: lowercase + underscores only
- higher_is_better: true = high is good (Dissolved Oxygen, CCME_Values), false = high is bad (BOD, Ammonia, Nitrate, Nitrogen, Orthophosphate, bacteria, turbidity)
- safe_range: [min_safe, max_safe] using WHO/EPA/marine standards.
- poor_range: [low_poor_threshold, high_poor_threshold] where value <= low_poor_threshold OR value >= high_poor_threshold is Poor. Use null if one-sided.
- clamp: physical impossibility bounds (DO 0-30, pH 0-14, temperature -5 to 50)"""


# ── Enrich & Validate Schema (guarantees no 'Unknown' or missing ranges) ──────

def _enrich_and_validate_schema(df: pd.DataFrame, schema: dict) -> dict:
    cols = df.columns.tolist()

    # 1. Verify / auto-detect structural columns if missed
    if not schema.get("date_col") or schema["date_col"] not in cols:
        schema["date_col"] = next((c for c in cols if any(k in c.lower() for k in
            ["date", "time", "datetime", "period", "sampled"])), None)

    if not schema.get("country_col") or schema["country_col"] not in cols:
        schema["country_col"] = next((c for c in cols if any(k in c.lower() for k in
            ["country", "countries", "nation", "state"])), None)

    if not schema.get("waterbody_col") or schema["waterbody_col"] not in cols:
        schema["waterbody_col"] = next((c for c in cols if any(k in c.lower() for k in
            ["waterbody", "water_body", "water type", "depth", "layer", "level"])), None)

    if not schema.get("location_col") or schema["location_col"] not in cols:
        used = {schema.get("date_col"), schema.get("country_col"), schema.get("waterbody_col")}
        schema["location_col"] = next((c for c in cols if c not in used and any(k in c.lower() for k in
            ["station", "area", "site", "location", "zone", "place", "name", "point"])), None)

    # 2. Always populate detected_location from ALL actual Country / Location values in df
    c_col = schema.get("country_col")
    l_col = schema.get("location_col")
    uniq_c = []
    if c_col and c_col in df.columns:
        # Order countries by record count descending
        vc = df[c_col].dropna().astype(str).str.strip()
        vc = vc[~vc.str.lower().isin(["unknown", "none", "n/a", "null", "unspecified", ""])]
        uniq_c = vc.value_counts().index.tolist()
        if uniq_c:
            schema["detected_location"] = ", ".join(uniq_c[:6]) + (f" (+{len(uniq_c)-6} more)" if len(uniq_c) > 6 else "")
    if not uniq_c:
        det_loc = str(schema.get("detected_location") or "").strip()
        if not det_loc or det_loc.lower() in ["unknown", "none", "n/a", "null"]:
            if l_col and l_col in df.columns:
                uniq_l = [str(x).strip() for x in df[l_col].dropna().unique()[:4] if str(x).strip()]
                if uniq_l:
                    schema["detected_location"] = ", ".join(uniq_l)
            if not schema.get("detected_location"):
                schema["detected_location"] = "Multi-station Coastal Dataset"

    # 3. Filter out non-numeric columns from metrics (e.g. CCME_WQI text labels) and enrich metrics
    structural_set = set(filter(None, [
        schema.get("date_col"), schema.get("location_col"),
        schema.get("country_col"), schema.get("waterbody_col"),
    ]))

    clean_metrics: dict = {}
    for key, meta in list(schema.get("metrics", {}).items()):
        orig = meta.get("original_col", key)
        if orig in structural_set or orig not in df.columns:
            continue

        # Check if column actually contains numeric values
        sample = df[orig].dropna().head(50).astype(str)
        cleaned = (sample.str.strip()
                   .str.replace(r"^[<>≤≥~]\s*", "", regex=True)
                   .str.replace(r"[^\d.\-eE]", "", regex=True)
                   .replace("", np.nan).dropna())
        if len(cleaned) < 2:
            if orig not in schema.get("skip_cols", []):
                schema.setdefault("skip_cols", []).append(orig)
            continue

        known = _match_known_param(orig)
        label, unit = _extract_label_and_unit(orig, meta.get("label", ""), meta.get("unit", ""))

        if known:
            if not unit:
                unit = known["unit"]
            if not label or label == orig:
                label = known["label"]
            if not meta.get("icon") or meta.get("icon") == "📊":
                meta["icon"] = known["icon"]
            if not meta.get("group") or meta.get("group") == "other":
                meta["group"] = known["group"]
            if meta.get("higher_is_better") is None:
                meta["higher_is_better"] = known["higher_is_better"]
            if not meta.get("safe_range") or meta["safe_range"] == [None, None]:
                meta["safe_range"] = list(known["safe_range"])
            if not meta.get("poor_range") or meta["poor_range"] == [None, None]:
                meta["poor_range"] = list(known["poor_range"])
            if not meta.get("clamp") or meta["clamp"] == [None, None]:
                meta["clamp"] = list(known["clamp"])

        meta["label"] = label
        meta["unit"]  = unit
        meta.setdefault("icon", "📊")
        meta.setdefault("group", "other")
        meta.setdefault("safe_range", [None, None])
        meta.setdefault("poor_range", [None, None])
        meta.setdefault("clamp", [None, None])
        clean_metrics[key] = meta

    schema["metrics"] = clean_metrics

    # 4. Ensure dataset_summary accurately reflects all countries & waterbodies in the dataset
    n_rows = len(df)
    w_col  = schema.get("waterbody_col")
    n_locs = df[l_col].nunique() if l_col and l_col in df.columns else 1
    param_names = ", ".join(m.get("label", k) for k, m in list(clean_metrics.items())[:8])
    cur_summary = str(schema.get("dataset_summary") or "")
    # If summary is empty, fallback, or only mentions 1 country when multiple exist, build an accurate summary
    missing_multi = len(uniq_c) > 1 and sum(1 for c in uniq_c if c.lower() in cur_summary.lower()) < 2
    if not cur_summary or cur_summary == "Loaded with heuristic detection." or missing_multi:
        c_part = f" across {len(uniq_c)} countries ({schema.get('detected_location')})" if uniq_c else f" ({schema.get('detected_location')})"
        w_vals = [str(x).strip() for x in df[w_col].dropna().unique()[:6] if str(x).strip()] if w_col and w_col in df.columns else []
        w_part = f" spanning {', '.join(w_vals)} waterbody types" if w_vals else ""
        schema["dataset_summary"] = (
            f"Comprehensive coastal and aquatic water quality dataset comprising {n_rows:,} records across "
            f"{n_locs:,} monitoring stations{c_part}{w_part}. "
            f"Tracks {len(clean_metrics)} key physicochemical and nutrient indicators ({param_names})."
        )

    if not schema.get("key_concerns"):
        schema["key_concerns"] = [
            "Nutrient enrichment (Ammonia, Nitrate, Nitrogen, Orthophosphate) driving eutrophication and algal blooms",
            "Organic pollution spikes (Biochemical Oxygen Demand) depleting Dissolved Oxygen in coastal and estuarine zones",
            "Long-term physicochemical shifts in pH and water temperature affecting sensitive marine habitats",
        ]

    return schema


# ── Main detect ────────────────────────────────────────────────────────────────

def detect(df: pd.DataFrame, force_refresh: bool = False) -> dict:
    """
    Two-stage LLM schema detection with batched metric classification.
    Cached in session_state — re-runs if previously cached as heuristic fallback.
    """
    cache_key = f"schema_{_hash(df)}"
    has_key = bool(GROQ_OK and _key())

    if not force_refresh and cache_key in st.session_state:
        cached = st.session_state[cache_key]
        # If cached schema was heuristic fallback but Groq key is now available, upgrade to LLM!
        if cached.get("_llm") or not has_key:
            return _enrich_and_validate_schema(df, cached)

    if not GROQ_OK or not _key():
        schema = _fallback(df)
        st.session_state[cache_key] = schema
        return schema

    cols = df.columns.tolist()
    rows = [
        {str(k)[:40]: str(v)[:25] for k, v in row.items()}
        for row in df.head(3).to_dict("records")
    ]
    unique_hints = {"total_rows": len(df)}
    for col in cols:
        if any(k in col.lower() for k in ["country", "waterbody", "depth", "layer", "type"]):
            unique_hints[col] = df[col].dropna().astype(str).unique()[:10].tolist()

    # ── Stage 1: identify structural columns ─────────────────────────────────
    try:
        raw1       = _call(SCHEMA_MODELS, _prompt_structural(cols, rows, unique_hints), max_tokens=600)
        structural = _extract_json(raw1)
    except Exception as e:
        st.warning(f"Stage 1 LLM detection fell back to smart rules ({e}).")
        schema = _fallback(df)
        st.session_state[cache_key] = schema
        return schema

    # Ensure structural columns are accurate before Stage 2
    for key_col, hints in [
        ("date_col",      ["date", "time", "datetime", "period"]),
        ("country_col",   ["country", "countries", "nation"]),
        ("waterbody_col", ["waterbody", "water_body", "water type", "depth", "layer", "level"]),
        ("location_col",  ["station", "area", "site", "location", "zone", "place"]),
    ]:
        val = structural.get(key_col)
        if not val or val not in cols:
            structural[key_col] = next((c for c in cols if any(h in c.lower() for h in hints)), None)

    skip_cols = set(filter(None,
        [structural.get("date_col"), structural.get("location_col"),
         structural.get("country_col"), structural.get("waterbody_col")]
        + (structural.get("skip_cols") or [])
    ))

    # Only send genuinely numeric columns to Stage 2
    metric_candidates = []
    for c in cols:
        if c in skip_cols:
            continue
        sample = df[c].dropna().head(30).astype(str)
        cleaned = (sample.str.strip()
                   .str.replace(r"^[<>≤≥~]\s*", "", regex=True)
                   .str.replace(r"[^\d.\-eE]", "", regex=True)
                   .replace("", np.nan).dropna())
        if len(cleaned) >= 2:
            metric_candidates.append(c)
        else:
            skip_cols.add(c)

    # ── Stage 2: classify metrics in batches of METRIC_BATCH ─────────────────
    all_metrics: dict = {}
    batches = [
        metric_candidates[i:i + METRIC_BATCH]
        for i in range(0, len(metric_candidates), METRIC_BATCH)
    ]

    for batch in batches:
        needed_tokens = len(batch) * 180 + 600
        try:
            raw = _call(
                SCHEMA_MODELS,
                _prompt_batch(batch, rows),
                max_tokens=needed_tokens,
            )
            result = _extract_json(raw)
            batch_metrics = result.get("metrics", {})
            all_metrics.update(batch_metrics)
        except Exception:
            pass

        # Ensure every column in batch is present (fallback per missing column)
        mapped_origs = {m.get("original_col") for m in all_metrics.values()}
        for col in batch:
            if col not in mapped_origs:
                key = re.sub(r"[^\w]", "_", col.lower()).strip("_")
                key = re.sub(r"_+", "_", key)
                base = key; i = 2
                while key in all_metrics:
                    key = f"{base}_{i}"; i += 1
                all_metrics[key] = {
                    "original_col": col, "label": col, "unit": "",
                    "icon": "📊", "group": "other",
                    "higher_is_better": None,
                    "safe_range": [None, None],
                    "poor_range": [None, None],
                    "clamp": [None, None],
                }

    # ── Merge ─────────────────────────────────────────────────────────────────
    schema = {
        "_llm":              True,
        "date_col":          structural.get("date_col"),
        "location_col":      structural.get("location_col"),
        "country_col":       structural.get("country_col"),
        "waterbody_col":     structural.get("waterbody_col"),
        "skip_cols":         list(skip_cols),
        "dataset_summary":   structural.get("dataset_summary", ""),
        "detected_location": structural.get("detected_location", ""),
        "metrics":           all_metrics,
        "key_concerns":      [],
        "suggested_charts":  [],
        "confidence":        0.95 if all_metrics else 0.75,
    }

    # ── Stage 3: get key concerns + suggested charts (lightweight call) ───────
    try:
        metric_labels = [m.get("label", k) for k, m in list(all_metrics.items())[:10]]
        concerns_prompt = f"""Given this water quality dataset from {schema['detected_location']}
with parameters: {', '.join(metric_labels)}

Return ONLY this JSON:
{{
  "key_concerns": ["<concern1>", "<concern2>", "<concern3>"],
  "suggested_charts": ["<chart idea 1>", "<chart idea 2>", "<chart idea 3>"]
}}"""
        raw3   = _call(COMMENTARY_MODELS, concerns_prompt, max_tokens=500)
        extra  = _extract_json(raw3)
        schema["key_concerns"]     = extra.get("key_concerns", [])
        schema["suggested_charts"] = extra.get("suggested_charts", [])
    except Exception:
        pass

    schema = _enrich_and_validate_schema(df, schema)
    st.session_state[cache_key] = schema
    return schema


# ── Marine life analysis ───────────────────────────────────────────────────────

def marine_analysis(schema: dict, stats: dict) -> str:
    if not GROQ_OK or not _key():
        return "Groq unavailable. Add GROQ_API_KEY to .streamlit/secrets.toml"

    lines = []
    for k, v in stats.items():
        if k == "_meta" or not isinstance(v, dict):
            continue
        m     = schema.get("metrics", {}).get(k, {})
        trend = "rising" if v["trend"] > 1e-5 else ("falling" if v["trend"] < -1e-5 else "stable")
        lines.append(
            f"{m.get('label', k)}: mean={v['mean']:.3f} {m.get('unit','')}, "
            f"latest={v['latest']:.3f} {m.get('unit','')}, trend={trend}"
        )

    meta_info = stats.get("_meta", {})
    loc_label = meta_info.get("location") or schema.get("detected_location", "Unknown")

    prompt = f"""You are a marine biologist. Write 4-5 sentences analysing how these
water quality statistics affect marine life, coastal habitats, and aquatic ecosystems.
Be specific with numbers. Mention the most concerning parameters. Flowing prose, no bullets.

Location / Scope: {loc_label} ({schema.get('detected_location', 'Unknown')})
Dataset: {schema.get('dataset_summary', '')}
Statistics:
{chr(10).join(lines) or 'No data.'}"""

    try:
        return _call(COMMENTARY_MODELS, prompt, max_tokens=500)
    except Exception as e:
        return f"Analysis unavailable: {e}"


# ── Degradation analysis ───────────────────────────────────────────────────────

def degradation_forecast_analysis(schema: dict, forecast_summary: dict, horizon_months: int = 12) -> str:
    if not GROQ_OK or not _key():
        return "Groq unavailable. Add GROQ_API_KEY to .streamlit/secrets.toml"

    lines = [
        f"{schema.get('metrics',{}).get(m,{}).get('label',m)}: "
        f"now={v['current']:.3f}, forecast_{horizon_months}mo={v['day7']:.3f}, "
        f"change={v['change']:+.3f} {schema.get('metrics',{}).get(m,{}).get('unit','')}"
        for m, v in forecast_summary.items()
    ]

    prompt = f"""You are a marine environmental scientist analyzing a {horizon_months}-month water quality forecast.
Write a clear, natural analysis with these three sections (DO NOT include word/sentence count instructions like '(2 sentences)' in your output):

**Overall Trajectory:** Explain whether water quality is projected to degrade, stabilize, or improve over the next {horizon_months} months based on the numbers.
**Projected Timeline & Risks:** Identify which parameters show the most notable shifts and when ecological stress could emerge.
**Recommended Mitigation Measures:** Provide 3 specific, numbered actionable environmental management steps.

Location: {schema.get('detected_location', '')}
{horizon_months}-month forecast changes:
{chr(10).join(lines) or 'No data.'}"""

    try:
        resp = _call(COMMENTARY_MODELS, prompt, max_tokens=600)
        # Clean out any literal "(2 sentences)" or "(1 sentence)" if the model ever echoes prompt hints
        resp = re.sub(r"\s*\(\d+[\s\u202f\u00a0]*sentences?\)", "", resp, flags=re.IGNORECASE)
        return resp
    except Exception as e:
        return f"Analysis unavailable: {e}"


# ── Heuristic fallback ─────────────────────────────────────────────────────────

def _fallback(df: pd.DataFrame) -> dict:
    cols = df.columns.tolist()

    date_col = next((c for c in cols if any(k in c.lower() for k in
        ["date", "time", "dates", "datetime", "period"])), None)
    country_col = next((c for c in cols if any(k in c.lower() for k in
        ["country", "countries", "nation", "state"])), None)
    depth_col = next((c for c in cols if any(k in c.lower() for k in
        ["waterbody", "water_body", "water type", "depth", "layer", "level"])), None)
    loc_col = next((c for c in cols if c not in {date_col, country_col, depth_col} and any(k in c.lower() for k in
        ["station", "area", "site", "location", "zone", "place", "name", "point"])), None)

    skip = set(filter(None, [date_col, loc_col, country_col, depth_col]))
    for col in cols:
        if col in skip:
            continue
        try:
            if df[col].nunique() == len(df) and pd.api.types.is_integer_dtype(df[col]):
                skip.add(col)
        except Exception:
            pass

    metrics: dict = {}
    for col in cols:
        if col in skip:
            continue
        sample  = df[col].dropna().head(30).astype(str)
        cleaned = (sample.str.strip()
                   .str.replace(r"^[<>≤≥~]\s*", "", regex=True)
                   .str.replace(r"[^\d.\-eE]", "", regex=True)
                   .replace("", np.nan).dropna())
        if len(cleaned) < 3:
            skip.add(col)
            continue
        try:
            pd.to_numeric(cleaned, errors="raise")
            key  = re.sub(r"[^\w]", "_", col.lower()).strip("_")
            key  = re.sub(r"_+", "_", key)
            base = key; i = 2
            while key in metrics:
                key = f"{base}_{i}"; i += 1
            metrics[key] = {
                "original_col": col, "label": col, "unit": "",
                "icon": "📊", "group": "other",
                "higher_is_better": None,
                "safe_range": [None, None], "poor_range": [None, None],
                "clamp": [None, None],
            }
        except Exception:
            skip.add(col)

    schema = {
        "_llm": False,
        "date_col": date_col, "location_col": loc_col,
        "country_col": country_col, "waterbody_col": depth_col,
        "skip_cols": list(skip), "metrics": metrics,
        "key_concerns": [], "suggested_charts": [],
        "dataset_summary": "",
        "detected_location": "Unknown", "confidence": 0.85 if metrics else 0.3,
    }
    return _enrich_and_validate_schema(df, schema)
