"""
core/processor.py  —  FINAL
Key features:
  1. Supports CSV (.csv) AND Excel (.xlsx, .xls) files seamlessly.
  2. Structural columns (date, location, country, waterbody_type) are extracted FIRST
     and fallback-detected from df.columns so Country and Waterbody Type are never 'Unknown'.
  3. Provides both station-level get_stats() and dataset-wide get_overall_stats().
"""
from __future__ import annotations
import re
from datetime import timedelta
import numpy as np
import pandas as pd

WQI_ORDER = ["Excellent", "Good", "Marginal", "Fair", "Poor"]


def read_tabular_file(file, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read a CSV or Excel (.xlsx/.xls) file into a DataFrame."""
    if isinstance(file, pd.DataFrame):
        df = file.copy()
        df.columns = df.columns.astype(str).str.strip()
        return df

    name = getattr(file, "name", "").lower()
    if hasattr(file, "seek"):
        file.seek(0)

    if name.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(file, sheet_name=sheet_name)
        except Exception as e:
            raise ValueError(f"Cannot read Excel file: {e}")
    else:
        try:
            df = pd.read_csv(file)
        except UnicodeDecodeError:
            if hasattr(file, "seek"):
                file.seek(0)
            df = pd.read_csv(file, encoding="latin1")
        except Exception as e:
            raise ValueError(f"Cannot read CSV file: {e}")

    df.columns = df.columns.astype(str).str.strip()
    return df


def _clean_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    s = s.astype(str).str.strip()
    s = s.replace(
        ["N/A","n/a","NA","na","-","--","","ND","nd",
         "BDL","<BDL","bdl","NaN","nan","<0"],
        np.nan,
    )
    s = s.str.replace(r"^[<>≤≥~]\s*", "", regex=True)
    s = s.str.replace(r"[^\d.\-eE]", "", regex=True)
    s = s.replace("", np.nan)
    return pd.to_numeric(s, errors="coerce")


_COORD_LOOKUP = {
    "hong kong": (22.32, 114.17), "tolo":       (22.48, 114.22),
    "victoria":  (22.28, 114.18), "ireland":    (53.41,  -8.24),
    "england":   (52.50,  -1.50), "usa":         (37.09, -95.71),
    "united states": (37.09, -95.71), "china":  (35.86, 104.20),
    "australia": (-25.27, 133.78), "japan":     (36.20, 138.25),
    "india":     (20.59,  78.96), "uk":         (54.00,  -2.00),
    "united kingdom": (54.00, -2.00), "france": (46.23,   2.21),
    "mediterranean": (35.00, 18.00), "pacific": (0.0,  -160.0),
    "atlantic":  (0.0,   -30.0),  "north sea":  (56.00,   3.00),
    "korea":     (36.50, 127.50), "taiwan":     (23.70, 120.96),
    "malaysia":  (4.21,  101.97), "singapore":  (1.35,  103.82),
}


def _coord(text: str) -> tuple[float, float]:
    t = text.lower()
    for k, v in _COORD_LOOKUP.items():
        if k in t:
            return v
    return (20.0, 0.0)


def _best_location_col(df: pd.DataFrame, exclude: set) -> str | None:
    """Find the best location-like column not already used."""
    candidates = [
        c for c in df.columns
        if c not in exclude and any(k in c.lower() for k in
           ["station","area","site","location","place","name","point","id"])
    ]
    return candidates[0] if candidates else None


def _best_zone_col(df: pd.DataFrame, loc_col: str, exclude: set) -> str | None:
    """Find a zone/area column to combine with station."""
    candidates = [
        c for c in df.columns
        if c not in exclude and c != loc_col
        and any(k in c.lower() for k in ["zone","region","district"])
    ]
    return candidates[0] if candidates else None


def _clean_cat_series(s: pd.Series, default_val: str = "Unspecified") -> pd.Series:
    res = s.astype(str).str.strip()
    res = res.replace(
        ["nan", "NaN", "None", "none", "null", "NULL", "undefined", "N/A", "n/a", ""],
        default_val,
    )
    return res


def parse(file, schema: dict) -> pd.DataFrame:
    """
    Parse any water quality CSV/Excel file (or DataFrame) using schema from detector.
    Structural columns are locked in FIRST before any metric renaming.
    """
    df = read_tabular_file(file)
    metrics = schema.get("metrics", {})

    # ── Step 0: identify all structural column names UP FRONT ────────────────
    date_col      = schema.get("date_col")
    location_col  = schema.get("location_col")
    country_col   = schema.get("country_col")
    waterbody_col = schema.get("waterbody_col")

    # Auto-recover structural columns if missing in schema
    if not date_col or date_col not in df.columns:
        date_col = next((c for c in df.columns if any(k in c.lower() for k in ["date","time","datetime","period"])), None)
        schema["date_col"] = date_col
    if not country_col or country_col not in df.columns:
        country_col = next((c for c in df.columns if any(k in c.lower() for k in ["country","countries","nation"])), None)
        schema["country_col"] = country_col
    if not waterbody_col or waterbody_col not in df.columns:
        waterbody_col = next((c for c in df.columns if any(k in c.lower() for k in
            ["waterbody","water_body","water type","depth","layer","level","surface","middle","bottom"])), None)
        schema["waterbody_col"] = waterbody_col
    if not location_col or location_col not in df.columns:
        location_col = _best_location_col(df, {date_col, country_col, waterbody_col})
        schema["location_col"] = location_col

    structural_originals = set(filter(None, [
        date_col, location_col, country_col, waterbody_col
    ]))

    # ── Step 1: extract structural columns into safe temp names ───────────────
    _date_data      = df[date_col].copy()      if date_col      and date_col      in df.columns else None
    _location_data  = df[location_col].copy()  if location_col  and location_col  in df.columns else None
    _country_data   = df[country_col].copy()   if country_col   and country_col   in df.columns else None
    _waterbody_data = df[waterbody_col].copy() if waterbody_col and waterbody_col in df.columns else None

    _zone_data = None
    zone_col   = _best_zone_col(df, location_col or "", structural_originals)
    if zone_col and zone_col in df.columns:
        _zone_data = df[zone_col].copy()

    # ── Step 2: clean and rename metric columns ───────────────────────────────
    rename = {}
    for internal, meta in metrics.items():
        orig = meta.get("original_col", "")
        if not orig or orig not in df.columns:
            continue
        if orig in structural_originals:
            continue
        df[orig] = _clean_numeric(df[orig])
        clamp = meta.get("clamp") or [None, None]
        lo, hi = clamp[0], clamp[1]
        if lo is not None or hi is not None:
            df[orig] = df[orig].clip(lo, hi)
        rename[orig] = internal

    df = df.rename(columns=rename)

    # Drop original structural columns so they don't linger with different casing
    cols_to_drop = [c for c in structural_originals if c in df.columns and c not in rename.values()]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    # ── Step 3: restore structural columns from saved copies ─────────────────
    if _date_data is not None:
        df["__date_raw__"] = _date_data
    if _location_data is not None:
        df["__location_raw__"] = _location_data
    if _country_data is not None:
        df["__country_raw__"] = _country_data
    if _waterbody_data is not None:
        df["__waterbody_raw__"] = _waterbody_data
    if _zone_data is not None:
        df["__zone_raw__"] = _zone_data

    # ── Step 4: build DATE ────────────────────────────────────────────────────
    if "__date_raw__" in df.columns:
        # Try fast standard parsing first, then dayfirst fallback for unparsed rows
        raw_d = df["__date_raw__"]
        parsed = pd.to_datetime(raw_d, format="mixed", dayfirst=True, errors="coerce")
        df["date"] = parsed
        df.drop(columns=["__date_raw__"], inplace=True)
    else:
        for col in df.columns:
            if col.startswith("__") or col in rename.values():
                continue
            try:
                parsed = pd.to_datetime(df[col], format="mixed", dayfirst=True, errors="coerce")
                if parsed.notna().sum() > len(df) * 0.5:
                    df["date"] = parsed
                    break
            except Exception:
                pass

    if "date" not in df.columns:
        raise ValueError(f"No date column found. Columns: {df.columns.tolist()}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        raise ValueError("All date values failed to parse.")

    # ── Step 5: build LOCATION ────────────────────────────────────────────────
    if "__location_raw__" in df.columns:
        station = _clean_cat_series(df["__location_raw__"], "Station 1")
        df.drop(columns=["__location_raw__"], inplace=True)

        if "__zone_raw__" in df.columns:
            zone = _clean_cat_series(df["__zone_raw__"], "")
            df.drop(columns=["__zone_raw__"], inplace=True)
            df["location"] = np.where(zone != "", zone + " — " + station, station)
        else:
            df["location"] = station
    else:
        df["location"] = "Station 1"

    for tmp in ["__zone_raw__"]:
        if tmp in df.columns:
            df.drop(columns=[tmp], inplace=True)

    # ── Step 6: build COUNTRY ─────────────────────────────────────────────────
    if "__country_raw__" in df.columns:
        df["country"] = _clean_cat_series(df["__country_raw__"], "Unspecified")
        df.drop(columns=["__country_raw__"], inplace=True)
    else:
        fallback_c = schema.get("detected_location", "Unspecified")
        if not fallback_c or fallback_c.lower() == "unknown":
            fallback_c = "Unspecified"
        df["country"] = fallback_c

    # Update schema detected_location if we have real country names
    real_countries = [c for c in df["country"].dropna().unique() if c not in ["Unspecified", "Unknown"]]
    if real_countries and (not schema.get("detected_location") or schema.get("detected_location") == "Unknown"):
        schema["detected_location"] = ", ".join(real_countries[:5])

    # ── Step 7: build WATERBODY / DEPTH ──────────────────────────────────────
    if "__waterbody_raw__" in df.columns:
        df["waterbody_type"] = _clean_cat_series(df["__waterbody_raw__"], "Surface / Coastal")
        df.drop(columns=["__waterbody_raw__"], inplace=True)
    elif "waterbody_type" not in df.columns:
        df["waterbody_type"] = "Surface / Coastal"

    # ── Step 8: coordinates (vectorized by unique country/location pairs) ────
    hint = str(schema.get("detected_location", ""))
    uniq_countries = df["country"].unique()
    country_coords = {c: _coord(f"{c} {hint}") for c in uniq_countries}
    df["lat"] = df["country"].map(lambda c: country_coords.get(c, (20.0, 0.0))[0])
    df["lon"] = df["country"].map(lambda c: country_coords.get(c, (20.0, 0.0))[1])

    return df.sort_values(["location", "date"]).reset_index(drop=True)


# ── Stats ──────────────────────────────────────────────────────────────────────

def _compute_stats_from_df(d: pd.DataFrame, location_label: str, schema: dict) -> dict:
    if d.empty:
        return {}

    d = d.sort_values("date")
    stats: dict = {}
    cutoff = d["date"].max() - timedelta(days=90)
    recent_df = d[d["date"] >= cutoff]

    for key in schema.get("metrics", {}):
        if key not in d.columns:
            continue
        col = d[key].dropna()
        if len(col) < 1:
            continue

        recent = recent_df[["date", key]].dropna()
        slope  = 0.0
        if len(recent) >= 2:
            # Aggregate by date in case multiple stations share dates
            daily = recent.groupby("date", as_index=False)[key].mean()
            if len(daily) >= 2:
                x = (daily["date"] - daily["date"].min()).dt.days.values.astype(float)
                y = daily[key].values.astype(float)
                if x.max() != x.min():
                    try:
                        slope = float(np.polyfit(x, y, 1)[0])
                    except Exception:
                        pass

        stats[key] = {
            "mean":   round(float(col.mean()), 4),
            "min":    round(float(col.min()),  4),
            "max":    round(float(col.max()),  4),
            "std":    round(float(col.std()),  4) if len(col) > 1 else 0.0,
            "latest": round(float(col.iloc[-1]), 4),
            "trend":  round(slope, 6),
        }

    last = d.iloc[-1]
    countries = d["country"].dropna().unique().tolist() if "country" in d.columns else ["?"]
    waterbodies = d["waterbody_type"].dropna().unique().tolist() if "waterbody_type" in d.columns else ["?"]

    stats["_meta"] = {
        "n":         len(d),
        "date_from": d["date"].min().strftime("%Y-%m-%d"),
        "date_to":   d["date"].max().strftime("%Y-%m-%d"),
        "location":  location_label,
        "country":   ", ".join(map(str, countries[:4])) if len(countries) > 1 else str(last.get("country", "?")),
        "waterbody": ", ".join(map(str, waterbodies[:4])) if len(waterbodies) > 1 else str(last.get("waterbody_type", "?")),
    }
    return stats


def get_stats(df: pd.DataFrame, location: str, schema: dict) -> dict:
    if location in ["All", "All Stations", "🌐 All Stations"]:
        return get_overall_stats(df, schema)
    d = df[df["location"] == location]
    return _compute_stats_from_df(d, location, schema)


def get_overall_stats(df: pd.DataFrame, schema: dict) -> dict:
    """Compute overall dataset statistics across all rows in df."""
    n_locs = df["location"].nunique() if "location" in df.columns else 1
    return _compute_stats_from_df(df, f"All Stations ({n_locs:,} stations)", schema)


def param_status(metric: str, value: float, schema: dict) -> tuple[str, str]:
    m    = schema.get("metrics", {}).get(metric, {})
    safe = m.get("safe_range") or [None, None]
    poor = m.get("poor_range") or [None, None]

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unknown", "#94a3b8"

    lo_p, hi_p = poor[0], poor[1]
    lo_s, hi_s = safe[0], safe[1]

    # If neither safe nor poor bounds are configured, return Normal
    if lo_p is None and hi_p is None and lo_s is None and hi_s is None:
        return "Safe", "#22c55e"

    hib = m.get("higher_is_better")
    # Handle one-sided or two-sided poor_range properly
    is_poor = False
    if hib is True:
        # Higher is better (e.g. Dissolved Oxygen): low values <= lo_p are Poor
        if lo_p is not None and value <= lo_p:
            is_poor = True
        if hi_p is not None and lo_s is not None and hi_s is not None and value >= hi_p and hi_p > hi_s:
            is_poor = True
    elif hib is False:
        # Lower is better (e.g. Ammonia, BOD): high values >= hi_p (or lo_p if only one number set) are Poor
        thresh = hi_p if hi_p is not None else lo_p
        if thresh is not None and value >= thresh:
            is_poor = True
    else:
        is_poor = (lo_p is not None and value <= lo_p) or (hi_p is not None and value >= hi_p)

    is_safe = (lo_s is None or value >= lo_s) and (hi_s is None or value <= hi_s)

    if is_poor: return "Poor",     "#ef4444"
    if is_safe: return "Safe",     "#22c55e"
    return              "Moderate", "#f59e0b"


# ── Filter helpers ─────────────────────────────────────────────────────────────

def get_countries(df: pd.DataFrame) -> list[str]:
    return sorted(df["country"].dropna().unique().tolist()) if "country" in df.columns else []


def get_waterbody_types(df: pd.DataFrame) -> list[str]:
    return sorted(df["waterbody_type"].dropna().unique().tolist()) if "waterbody_type" in df.columns else []


def filter_df(df, country=None, waterbody_type=None, date_from=None, date_to=None):
    mask = pd.Series(True, index=df.index)
    if country:
        mask &= df["country"] == country
    if waterbody_type:
        mask &= df["waterbody_type"] == waterbody_type
    if date_from is not None:
        mask &= df["date"] >= pd.to_datetime(date_from)
    if date_to is not None:
        mask &= df["date"] <= pd.to_datetime(date_to)
    return df[mask].reset_index(drop=True)
