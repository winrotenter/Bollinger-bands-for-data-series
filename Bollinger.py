"""
=============================================================
Sales QC Dashboard — Dynamic Bollinger Bands
Senior Analyst: Dynamic Tolerance Band Analysis
=============================================================
Required libraries (install with pip if needed):
pip install pandas plotly openpyxl
=============================================================
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# 1. CONFIGURATION — Adjust these parameters
# ─────────────────────────────────────────────
CSV_PATH   = "C:/Users/DVarga01/Downloads/DataQC_ProdTrendCheck_Prod_Custom_Amazon_RA_Admin.csv"  # Path to your file
WINDOW     = 6       # Rolling window in weeks (try 4, 6, 8, 12)
SIGMA      = 1.5       # Standard deviation multiplier (1 = 68%, 2 = 95%, 2.5 = 99%)
DATE_COL   = "Time"          # Name of the date column in your CSV
VALUE_COL  = "Dollar Sales"  # Name of the sales column in your CSV
SKIP_ROWS  = 3       # Rows to skip at the start of the CSV (metadata)

# ─────────────────────────────────────────────
# 2. DATA LOADING AND CLEANING
# ─────────────────────────────────────────────
def load_data(path, skip_rows, date_col, value_col):
    """
    Loads the CSV, cleans the dates, and returns a ready-to-use DataFrame.
    """
    df = pd.read_csv(path, skiprows=skip_rows)

    # Remove "Week Ending " text from the date field
    df[date_col] = df[date_col].str.replace("Week Ending ", "", regex=False).str.strip()

    # Convert to proper date format
    df[date_col] = pd.to_datetime(df[date_col], format="%m-%d-%y")

    # Sort by date (in case it comes unordered)
    df = df.sort_values(date_col).reset_index(drop=True)

    # Ensure the sales column is numeric
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

    # Drop rows with null values
    df = df.dropna(subset=[date_col, value_col])

    return df

# ─────────────────────────────────────────────
# 3. BOLLINGER BAND CALCULATION
# ─────────────────────────────────────────────
def calculate_bollinger(df, value_col, window, sigma):
    """
    Calculates dynamic Bollinger Bands:
    - Rolling mean
    - Upper band: mean + sigma * std
    - Lower band: mean - sigma * std
    The first (window-1) records will be NaN due to insufficient history.
    """
    df["rolling_mean"] = df[value_col].rolling(window=window).mean()
    df["rolling_std"]  = df[value_col].rolling(window=window).std()
    df["upper_band"]   = df["rolling_mean"] + sigma * df["rolling_std"]
    df["lower_band"]   = df["rolling_mean"] - sigma * df["rolling_std"]
    return df

# ─────────────────────────────────────────────
# 4. ANOMALY DETECTION
# ─────────────────────────────────────────────
def detect_anomalies(df, value_col):
    """
    Flags weeks where sales fall outside the bands.
    Adds an 'anomaly' column (True/False) and 'anomaly_dir' ('above' or 'below').
    """
    df["anomaly"] = (
        (df[value_col] > df["upper_band"]) |
        (df[value_col] < df["lower_band"])
    )

    df["anomaly_dir"] = None
    df.loc[df[value_col] > df["upper_band"], "anomaly_dir"] = "above"
    df.loc[df[value_col] < df["lower_band"], "anomaly_dir"] = "below"

    # Percentage deviation from the rolling mean
    df["deviation_pct"] = ((df[value_col] - df["rolling_mean"]) / df["rolling_mean"] * 100).round(2)

    return df

# ─────────────────────────────────────────────
# 5. STATISTICAL SUMMARY IN CONSOLE
# ─────────────────────────────────────────────
def print_summary(df, value_col, window, sigma):
    """
    Prints an executive summary to the console.
    """
    evaluable  = df.dropna(subset=["rolling_mean"])
    anomalies  = evaluable[evaluable["anomaly"]]
    rate       = len(anomalies) / len(evaluable) * 100

    print("\n" + "="*55)
    print(" SUMMARY — QC Analysis with Bollinger Bands")
    print("="*55)
    print(f" Rolling window  : {window} weeks")
    print(f" Sigma           : {sigma}σ")
    print(f" Total weeks     : {len(df)}")
    print(f" Evaluable weeks : {len(evaluable)} (require {window} weeks of history)")
    print(f" Global average  : ${df[value_col].mean():,.0f}")
    print(f" Last week       : ${df[value_col].iloc[-1]:,.0f}")
    print(f" Anomalies       : {len(anomalies)} weeks ({rate:.1f}%)")
    print("="*55)

    if len(anomalies) > 0:
        print("\n Out-of-tolerance weeks:")
        for _, row in anomalies.iterrows():
            direction = "▲ ABOVE" if row["anomaly_dir"] == "above" else "▼ BELOW"
            print(
                f"  {row[DATE_COL].strftime('%Y-%m-%d')}  "
                f"${row[value_col]:>10,.0f}  "
                f"{direction} band  "
                f"({row['deviation_pct']:+.1f}% vs mean)"
            )
    print()

# ─────────────────────────────────────────────
# 6. INTERACTIVE CHART WITH PLOTLY
# ─────────────────────────────────────────────
def plot_chart(df, date_col, value_col, window, sigma):
    """
    Creates an interactive chart with:
    - Tolerance band area (fill between bands)
    - Rolling mean line
    - Actual sales line
    - Highlighted anomaly points
    """
    anomalies = df[df["anomaly"] == True]

    fig = go.Figure()

    # — Tolerance area (fill between bands) —
    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df["upper_band"],
        mode="lines",
        line=dict(color="rgba(16,185,129,0.4)", width=1.5, dash="dot"),
        name="Upper Band",
        legendgroup="bands",
    ))

    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df["lower_band"],
        mode="lines",
        fill="tonexty",          # Fill to the previous trace (upper band)
        fillcolor="rgba(100,180,255,0.08)",
        line=dict(color="rgba(239,68,68,0.4)", width=1.5, dash="dot"),
        name="Lower Band",
        legendgroup="bands",
    ))

    # — Rolling mean —
    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df["rolling_mean"],
        mode="lines",
        line=dict(color="rgba(6,182,212,0.8)", width=2),
        name=f"Rolling Mean ({window} wks)",
    ))

    # — Actual sales —
    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df[value_col],
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2),
        marker=dict(size=5, color="#3b82f6", line=dict(color="white", width=1)),
        name="Actual Sales",
        hovertemplate=(
            "%{x|%b %d, %Y}<br>"
            "Sales: $%{y:,.0f}"
        ),
    ))

    # — Anomaly points —
    if len(anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=anomalies[date_col],
            y=anomalies[value_col],
            mode="markers",
            marker=dict(
                size=12,
                color="#f59e0b",
                symbol="circle",
                line=dict(color="white", width=2)
            ),
            name="Anomaly",
            hovertemplate=(
                "⚠ ANOMALY<br>"
                "%{x|%b %d, %Y}<br>"
                "Sales: $%{y:,.0f}"
            ),
        ))

    # — Layout styling —
    fig.update_layout(
        title=dict(
            text=(
                f"Sales QC — Dynamic Bollinger Bands "
                f"(window={window} wks, σ={sigma})"
            ),
            font=dict(size=15, color="#e2e8f0"),
        ),
        paper_bgcolor="#0a0e1a",
        plot_bgcolor="#111827",
        font=dict(family="monospace", color="#94a3b8"),
        xaxis=dict(
            gridcolor="#1e2d45",
            title="Week",
            tickformat="%b %y",
        ),
        yaxis=dict(
            gridcolor="#1e2d45",
            title="Dollar Sales",
            tickprefix="$",
            tickformat=",.0f",
        ),
        legend=dict(
            bgcolor="#111827",
            bordercolor="#1e2d45",
            borderwidth=1,
        ),
        hovermode="x unified",
    )

    # Save as interactive HTML
    output_file = "sales_qc_result.html"
    fig.write_html(output_file)
    print(f" Chart saved to: {output_file}")

    # Also open directly in the browser
    fig.show()

# ─────────────────────────────────────────────
# 7. MAIN — Runs the full pipeline
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Step 1: Load data
    print("Loading data...")
    df = load_data(CSV_PATH, SKIP_ROWS, DATE_COL, VALUE_COL)

    # Step 2: Calculate Bollinger Bands
    df = calculate_bollinger(df, VALUE_COL, WINDOW, SIGMA)

    # Step 3: Detect anomalies
    df = detect_anomalies(df, VALUE_COL)

    # Step 4: Print summary to console
    print_summary(df, VALUE_COL, WINDOW, SIGMA)

    # Step 5: Generate interactive chart
    plot_chart(df, DATE_COL, VALUE_COL, WINDOW, SIGMA)

    # Step 6 (optional): Export results to CSV
    output_csv = "sales_qc_with_bands.csv"
    df.to_csv(output_csv, index=False)
    print(f" Data with bands exported to: {output_csv}\n")