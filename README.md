# 🌊 CoastalWatch — AI-Powered Marine, Estuarine & Coastal Water Quality Intelligence Platform

**CoastalWatch** is an interactive multi-region water quality monitoring, analytics, and machine learning forecasting platform built with **Streamlit**, **Groq LLM**, **Scikit-Learn**, **Statsmodels**, **Altair**, and **PyDeck**.

Upload any marine, estuarine, or coastal monitoring dataset (`.csv`, `.xlsx`, or `.xls`) to automatically detect physicochemical and nutrient parameters, benchmark readings against universal WHO/EPA marine water quality standards, uncover spatiotemporal trends, forecast future water quality from **1 month to 5 years ahead**, and visualize global station health on an interactive choropleth map.

---

## ✨ Key Features

### 1. 🏠 Home (`app.py`) — Automated Schema Detection & Dataset Intelligence
- **Multi-Format Upload**: Supports `.csv`, `.xlsx`, and `.xls` (including multi-sheet Excel workbooks).
- **Two-Stage Groq AI + Domain Heuristic Engine**: Automatically maps structural columns (`Date`, `Location/Station`, `Country`, `Waterbody/Depth Layer`) and water quality parameters (`Ammonia`, `BOD`, `Dissolved Oxygen`, `Orthophosphate`, `pH`, `Temperature`, `Nitrogen`, `Nitrate`, `CCME WQI`, etc.).
- **Multi-Country & Waterbody Breakdown**: Summarizes total records, active stations, complete date ranges, AI dataset insights, and key ecological concerns across all countries and depth layers.
- **Station-Level Latest Readings**: Filter by country and station to inspect the latest parameter readings, trends, and safety status badges (`Safe`, `Moderate`, `Poor`).

### 2. 📊 Water Quality Analyser (`pages/01_analyser.py`)
- **Complete Regional & Layer Breakdowns**: Horizontal bar charts and full data tables for records by country and waterbody/depth layer.
- **Interactive Spatiotemporal Charts**:
  - **📈 Trend Over Time**: Multi-granularity (`Auto`, `Yearly`, `Monthly`, `Exact Date`) time-series aggregation with a **green dotted Universal Normal / Good Quality reference line** and inline reference values inside parameter slicers.
  - **📊 Bar Chart — Average by Group**: Compare average concentrations across countries, waterbody types, or stations against the universal normal threshold.
  - **🔵 Scatter Plot & OLS Regression**: Explore bivariate relationships colored by country or waterbody layer.
  - **🌡️ Correlation Heatmap**: High-visibility Pearson correlation matrix across all numeric parameters.
- **🐠 AI Marine Life Impact Analysis & Supporting Evidence**: Generates data-grounded ecological impact assessments paired with dedicated parameter trend and group-breakdown charts.

### 3. 🔮 Water Quality Predictor (`pages/02_predictor.py`)
- **Flexible Forecast Horizon**: Interactive slider from **1 month up to 5 years (60 months)** ahead, anchored directly to the dataset's last observed date.
- **Seasonal + Recency-Weighted Ensemble Forecasting (`core/predictor.py`)**:
  - Combines **Recency-Weighted OLS Trend** + **Fourier Harmonic Seasonal Decomposition** + **Random Forest (RF)** and **ARIMA(2,0,1)** residual corrections with 95% confidence intervals.
- **📅 Monthly Quality Outlook**: Month-by-month KPI cards showing overall status, continuous **Monthly Water Quality Score (`%`)**, month-over-month point changes, parameter status counts (`🟢 Safe · 🟡 Moderate · 🔴 Poor`), and the primary limiting parameter.
- **📈 Dual-Panel Forecast Charts**: Full historical context + zoomed 12-month observed & forecast horizon with the **green dotted Universal Normal / Good Quality reference line**.
- **📋 Downloadable Monthly Forecast Table**: Export full forecast summaries and numeric 95% confidence bounds as **CSV (`.csv`)** or **Excel (`.xlsx`)**.
- **🌊 AI Degradation Analysis**: Generates structured ecological risk forecasts and actionable monitoring recommendations.

### 4. 🗺️ Station & Country Choropleth Map (`pages/03_map.py`)
- **Global GeoJSON Choropleth Map**: Shades countries by overall water quality or any individual parameter (`Dark`, `Light`, `Satellite`, or `Road` map styles).
- **Country Cards & Station Drill-Down**: Select any country card to inspect station-level date spans, waterbody types, min/max bounds, and latest parameter statuses.

### 5. 🎨 Deep-Ocean Theme & Command-Center UI (`core/theme.py`)
- Custom deep-ocean gradient theme with underwater light rays, marine reef SVG silhouettes, **Outfit** + **Plus Jakarta Sans** typography, and glassmorphic sidebar navigation.

---

## 📂 Project Structure

```text
CoastalWatch/
├── app.py                  # Home page: dataset upload, AI schema detection, KPIs & station readings
├── core/
│   ├── detector.py         # Two-stage Groq LLM + domain knowledge base & AI commentary generators
│   ├── processor.py        # Multi-encoding CSV/Excel loader, date parser & statistical aggregators
│   ├── predictor.py        # Monthly OLS + Seasonal + Random Forest + ARIMA ensemble forecaster
│   └── theme.py            # Underwater ocean theme, typography, KPI cards & universal reference levels
├── pages/
│   ├── 01_analyser.py      # Spatiotemporal charts, correlation heatmap & Marine Life Impact Analysis
│   ├── 02_predictor.py     # 1m–5yr ensemble forecasting, Monthly Outlook, CSV/Excel export & AI analysis
│   └── 03_map.py           # PyDeck GeoJSON country choropleth map & station drill-down
├── requirements.txt        # Python dependencies
└── .gitignore              # Excludes .streamlit/secrets.toml, virtual environments & cache files
```

---

## 🚀 Getting Started (Run Locally)

### 1. Clone the Repository
```bash
git clone https://github.com/Shii-khaa-27/CoastalWatch.git
cd CoastalWatch
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Configure Your Groq API Key
Create `.streamlit/secrets.toml` in the project root (this file is git-ignored so your key stays private):
```toml
GROQ_API_KEY = "gsk_your_groq_api_key_here"
```
*(You can get a free API key at [console.groq.com](https://console.groq.com). Even without an API key, CoastalWatch's built-in domain heuristic engine will automatically detect and analyze all parameters.)*

### 4. Launch the Application
```bash
python -m streamlit run app.py
```
Then open **[http://localhost:8501](http://localhost:8501)** in your browser.
