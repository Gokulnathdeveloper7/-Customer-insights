"""
Real-Time Inactive Customer Anomaly Detection — Streamlit App
=============================================================
Run: streamlit run app.py
Place superstore_data.csv in the same folder.
"""

import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import time
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Anomaly Detector",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: #1e2130;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border-left: 4px solid #4f8ef7;
        margin-bottom: 0.5rem;
    }
    .metric-card.red  { border-left-color: #e74c3c; }
    .metric-card.orange { border-left-color: #f39c12; }
    .metric-card.green  { border-left-color: #2ecc71; }
    .alert-row-critical { background-color: rgba(231,76,60,0.15); }
    .alert-row-high     { background-color: rgba(231,76,60,0.08); }
    .stDataFrame thead { background-color: #1e2130 !important; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
DB_PATH      = "customer_anomalies.db"
CSV_PATH     = "superstore_data.csv"
SPEND_COLS   = ["MntWines","MntFruits","MntMeatProducts",
                "MntFishProducts","MntSweetProducts","MntGoldProds"]
PURCHASE_COLS= ["NumDealsPurchases","NumWebPurchases",
                "NumCatalogPurchases","NumStorePurchases"]

SEV_COLOR = {"CRITICAL":"#e74c3c","HIGH":"#e67e22","MEDIUM":"#f1c40f","NORMAL":"#2ecc71"}


# ═══════════════════════════════════════════
# DB HELPERS
# ═══════════════════════════════════════════
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY, year_birth INTEGER, education TEXT,
            marital_status TEXT, income REAL, total_children INTEGER,
            enroll_date TEXT, recency INTEGER, total_spend REAL,
            total_purchases INTEGER, response INTEGER, ingested_at TEXT
        );
        CREATE TABLE IF NOT EXISTS anomaly_alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER, recency INTEGER, zscore REAL,
            iqr_flag INTEGER, hard_flag INTEGER, severity TEXT,
            method TEXT, detected_at TEXT
        );
        CREATE TABLE IF NOT EXISTS detection_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_no INTEGER, total_in INTEGER, anomalies INTEGER, run_at TEXT
        );
    """)
    conn.commit()

def load_csv(conn):
    df = pd.read_csv(CSV_PATH)
    df.rename(columns={"Dt_Customer": "enroll_date"}, inplace=True)
    df["Income"].fillna(df["Income"].median(), inplace=True)
    df["total_spend"]     = df[SPEND_COLS].sum(axis=1)
    df["total_purchases"] = df[PURCHASE_COLS].sum(axis=1)
    df["total_children"]  = df["Kidhome"] + df["Teenhome"]
    df["ingested_at"]     = datetime.now().isoformat()
    df_db = df[["Id","Year_Birth","Education","Marital_Status","Income",
                "total_children","enroll_date","Recency","total_spend",
                "total_purchases","Response","ingested_at"]].copy()
    df_db.columns = ["id","year_birth","education","marital_status","income",
                     "total_children","enroll_date","recency","total_spend",
                     "total_purchases","response","ingested_at"]
    df_db.to_sql("customers", conn, if_exists="replace", index=False)
    conn.commit()
    return df_db

def compute_baseline(df):
    rec = df["recency"]
    q1, q3 = rec.quantile(0.25), rec.quantile(0.75)
    iqr = q3 - q1
    return {
        "mean": rec.mean(), "std": rec.std(),
        "q1": q1, "q3": q3, "iqr": iqr,
        "iqr_upper": q3 + 1.5 * iqr,
    }

def detect_anomaly(recency, stats, zscore_thresh, recency_hard):
    zscore    = (recency - stats["mean"]) / stats["std"]
    iqr_flag  = int(recency > stats["iqr_upper"])
    hard_flag = int(recency > recency_hard)
    z_flag    = int(abs(zscore) > zscore_thresh)
    is_anom   = bool(z_flag or iqr_flag or hard_flag)
    if is_anom:
        severity = "CRITICAL" if (hard_flag and z_flag) else "HIGH" if (hard_flag or z_flag) else "MEDIUM"
        methods  = [m for f, m in [(z_flag,"ZScore"),(iqr_flag,"IQR"),(hard_flag,"HardThresh")] if f]
        method   = "+".join(methods)
    else:
        severity, method = "NORMAL", "-"
    return {"is_anomaly": is_anom, "zscore": round(zscore, 3),
            "iqr_flag": iqr_flag, "hard_flag": hard_flag,
            "severity": severity, "method": method}

def log_alert(conn, cust_id, recency, result):
    conn.execute("""INSERT INTO anomaly_alerts
        (customer_id,recency,zscore,iqr_flag,hard_flag,severity,method,detected_at)
        VALUES (?,?,?,?,?,?,?,?)""",
        (cust_id, recency, result["zscore"], result["iqr_flag"],
         result["hard_flag"], result["severity"], result["method"],
         datetime.now().isoformat()))
    conn.commit()

def log_run(conn, batch_no, total_in, anomalies):
    conn.execute("INSERT INTO detection_runs (batch_no,total_in,anomalies,run_at) VALUES (?,?,?,?)",
                 (batch_no, total_in, anomalies, datetime.now().isoformat()))
    conn.commit()


# ═══════════════════════════════════════════
# SESSION STATE INIT
# ═══════════════════════════════════════════
if "db_ready"      not in st.session_state: st.session_state.db_ready      = False
if "df_customers"  not in st.session_state: st.session_state.df_customers  = None
if "stats"         not in st.session_state: st.session_state.stats         = None
if "feed_running"  not in st.session_state: st.session_state.feed_running  = False
if "batch_results" not in st.session_state: st.session_state.batch_results = []
if "batch_no"      not in st.session_state: st.session_state.batch_no      = 0
if "pointer"       not in st.session_state: st.session_state.pointer       = 0


# ═══════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/alarm.png", width=60)
    st.title("⚙️ Config")
    st.markdown("---")

    zscore_thresh = st.slider("Z-Score Threshold", 1.5, 4.0, 2.5, 0.1,
                              help="Flag if |Z| exceeds this value")
    recency_hard  = st.slider("Hard Recency Limit (days)", 60, 99, 85, 1,
                              help="Always flag customers inactive beyond this")
    batch_size    = st.slider("Batch Size", 5, 30, 10, 1)
    feed_delay    = st.slider("Feed Speed (sec/record)", 0.05, 1.0, 0.2, 0.05)

    st.markdown("---")
    st.markdown("**Detection Methods**")
    st.markdown("🔴 `ZScore` — statistical deviation\n\n🟠 `IQR` — interquartile fence\n\n🟡 `HardThresh` — fixed day rule")

    st.markdown("---")
    if st.button("🗑️ Reset Database", use_container_width=True):
        if os.path.exists(DB_PATH):
            os.remove(DB_PATH)
        st.session_state.db_ready      = False
        st.session_state.df_customers  = None
        st.session_state.stats         = None
        st.session_state.batch_results = []
        st.session_state.batch_no      = 0
        st.session_state.pointer       = 0
        st.success("Database reset!")
        st.rerun()


# ═══════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════
st.markdown("## 🚨 Real-Time Inactive Customer Anomaly Detection")
st.markdown("Streaming customer records → SQLite → Z-Score + IQR + Hard Threshold detection")
st.markdown("---")


# ═══════════════════════════════════════════
# SETUP SECTION
# ═══════════════════════════════════════════
if not st.session_state.db_ready:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.info("📁 Click **Initialize** to load the dataset into SQLite and compute baselines.")
    with col2:
        if st.button("🚀 Initialize Database", use_container_width=True, type="primary"):
            if not os.path.exists(CSV_PATH):
                st.error(f"`{CSV_PATH}` not found. Place it in the same folder as app.py.")
            else:
                with st.spinner("Setting up database..."):
                    conn = get_conn()
                    init_db(conn)
                    df = load_csv(conn)
                    stats = compute_baseline(df)
                    conn.close()
                    st.session_state.db_ready     = True
                    st.session_state.df_customers = df
                    st.session_state.stats        = stats
                st.success(f"✅ {len(df):,} customers loaded. Baseline computed.")
                st.rerun()
    st.stop()


# ═══════════════════════════════════════════
# MAIN DASHBOARD
# ═══════════════════════════════════════════
conn   = get_conn()
df     = st.session_state.df_customers
stats  = st.session_state.stats

# Live DB queries
total_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
total_alerts    = conn.execute("SELECT COUNT(*) FROM anomaly_alerts").fetchone()[0]
critical_count  = conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE severity='CRITICAL'").fetchone()[0]
high_count      = conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE severity='HIGH'").fetchone()[0]
medium_count    = conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE severity='MEDIUM'").fetchone()[0]
batches_run     = conn.execute("SELECT COUNT(*) FROM detection_runs").fetchone()[0]

# ── KPI Row ──────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("👥 Customers in DB",  f"{total_customers:,}")
k2.metric("📦 Batches Processed", batches_run)
k3.metric("🚨 Total Alerts",      total_alerts)
k4.metric("🔴 Critical",          critical_count)
k5.metric("🟠 High",              high_count)
k6.metric("🟡 Medium",            medium_count)

st.markdown("---")

# ── Baseline Stats ───────────────────────
with st.expander("📊 Baseline Recency Statistics", expanded=False):
    bc1, bc2, bc3, bc4 = st.columns(4)
    bc1.metric("Mean Recency",      f"{stats['mean']:.1f} days")
    bc2.metric("Std Dev",           f"{stats['std']:.1f} days")
    bc3.metric("IQR Upper Fence",   f"{stats['iqr_upper']:.1f} days")
    bc4.metric("Hard Threshold",    f"{recency_hard} days")

st.markdown("---")

# ── Live Feed Control ────────────────────
st.markdown("### ▶️ Live Feed Simulation")
fc1, fc2 = st.columns([1, 3])
run_batch = fc1.button("▶ Run Next Batch", type="primary", use_container_width=True)
fc2.caption(f"Batch #{st.session_state.batch_no + 1} · {batch_size} records · "
            f"{feed_delay}s/record · Z≥{zscore_thresh} · Hard>{recency_hard}d")

if run_batch:
    sample_pool = df.sample(frac=1, random_state=42 + st.session_state.batch_no).reset_index(drop=True)
    batch = sample_pool.iloc[st.session_state.pointer: st.session_state.pointer + batch_size]
    st.session_state.pointer += batch_size
    if st.session_state.pointer >= len(sample_pool):
        st.session_state.pointer = 0

    st.session_state.batch_no += 1
    batch_anomalies = 0
    batch_records   = []

    progress_bar  = st.progress(0, text="Processing records...")
    live_table_ph = st.empty()

    for i, (_, row) in enumerate(batch.iterrows()):
        result = detect_anomaly(row["recency"], stats, zscore_thresh, recency_hard)
        if result["is_anomaly"]:
            log_alert(conn, int(row["id"]), int(row["recency"]), result)
            batch_anomalies += 1

        batch_records.append({
            "Customer ID" : int(row["id"]),
            "Recency (d)" : int(row["recency"]),
            "Z-Score"     : result["zscore"],
            "IQR Flag"    : "✅" if result["iqr_flag"] else "—",
            "Hard Flag"   : "✅" if result["hard_flag"] else "—",
            "Severity"    : result["severity"],
            "Method"      : result["method"],
        })

        live_df = pd.DataFrame(batch_records)
        live_table_ph.dataframe(live_df, use_container_width=True, hide_index=True)
        progress_bar.progress((i + 1) / batch_size,
                              text=f"Record {i+1}/{batch_size} — ID {int(row['id'])}")
        time.sleep(feed_delay)

    log_run(conn, st.session_state.batch_no, batch_size, batch_anomalies)
    st.session_state.batch_results.append({
        "batch": st.session_state.batch_no,
        "total_in": batch_size,
        "anomalies": batch_anomalies,
    })
    progress_bar.empty()

    color = "🔴" if batch_anomalies / batch_size > 0.3 else "🟡" if batch_anomalies / batch_size > 0.15 else "🟢"
    st.success(f"{color} Batch {st.session_state.batch_no} complete — "
               f"**{batch_anomalies}/{batch_size}** anomalies detected "
               f"({batch_anomalies/batch_size*100:.0f}%)")
    st.rerun()

st.markdown("---")

# ─────────────────────────────────────────
# CHARTS ROW 1
# ─────────────────────────────────────────
if total_alerts > 0:
    alerts_df = pd.read_sql("SELECT * FROM anomaly_alerts", conn)
    all_rec   = df["recency"]

    ch1, ch2 = st.columns(2)

    # Recency histogram
    with ch1:
        st.markdown("#### 📈 Recency Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=all_rec, nbinsx=40, name="All Customers",
                                   marker_color="#4f8ef7", opacity=0.6))
        fig.add_trace(go.Histogram(x=alerts_df["recency"], nbinsx=20, name="Anomalies",
                                   marker_color="#e74c3c", opacity=0.8))
        fig.add_vline(x=recency_hard, line_dash="dash", line_color="red",
                      annotation_text=f"Hard ({recency_hard}d)")
        fig.add_vline(x=stats["iqr_upper"], line_dash="dot", line_color="orange",
                      annotation_text=f"IQR ({stats['iqr_upper']:.0f}d)")
        fig.update_layout(barmode="overlay", paper_bgcolor="#0f1117",
                          plot_bgcolor="#0f1117", font_color="white",
                          legend=dict(bgcolor="rgba(0,0,0,0)"), height=320,
                          margin=dict(t=20, b=30))
        st.plotly_chart(fig, use_container_width=True)

    # Severity pie
    with ch2:
        st.markdown("#### 🥧 Severity Breakdown")
        sev_counts = alerts_df["severity"].value_counts().reset_index()
        sev_counts.columns = ["Severity", "Count"]
        fig2 = px.pie(sev_counts, names="Severity", values="Count",
                      color="Severity",
                      color_discrete_map=SEV_COLOR,
                      hole=0.45)
        fig2.update_layout(paper_bgcolor="#0f1117", font_color="white",
                           legend=dict(bgcolor="rgba(0,0,0,0)"), height=320,
                           margin=dict(t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    # ─────────────────────────────────────
    # CHARTS ROW 2
    # ─────────────────────────────────────
    ch3, ch4 = st.columns(2)

    # Z-Score scatter
    with ch3:
        st.markdown("#### 🔵 Recency vs Z-Score")
        normal_df  = df[~df["id"].isin(alerts_df["customer_id"])][["id","recency"]].copy()
        normal_df["zscore"] = (normal_df["recency"] - stats["mean"]) / stats["std"]
        normal_df["type"]   = "Normal"
        anom_plot = alerts_df[["customer_id","recency","zscore"]].copy()
        anom_plot.columns = ["id","recency","zscore"]
        anom_plot["type"] = "Anomaly"
        scatter_df = pd.concat([
            normal_df[["id","recency","zscore","type"]].sample(min(300, len(normal_df)), random_state=1),
            anom_plot
        ])
        fig3 = px.scatter(scatter_df, x="recency", y="zscore", color="type",
                          color_discrete_map={"Normal":"#4f8ef7","Anomaly":"#e74c3c"},
                          opacity=0.7, hover_data=["id"])
        fig3.add_hline(y=zscore_thresh, line_dash="dash", line_color="orange",
                       annotation_text=f"Z={zscore_thresh}")
        fig3.add_hline(y=-zscore_thresh, line_dash="dash", line_color="orange")
        fig3.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                           font_color="white", height=320,
                           legend=dict(bgcolor="rgba(0,0,0,0)"),
                           margin=dict(t=20, b=30))
        st.plotly_chart(fig3, use_container_width=True)

    # Anomalies per batch
    with ch4:
        st.markdown("#### 📦 Anomalies per Batch")
        runs_df = pd.read_sql("SELECT * FROM detection_runs", conn)
        if len(runs_df):
            runs_df["rate"] = (runs_df["anomalies"] / runs_df["total_in"] * 100).round(1)
            fig4 = go.Figure()
            fig4.add_trace(go.Bar(x=runs_df["batch_no"], y=runs_df["anomalies"],
                                  marker_color="#e74c3c", name="Anomalies",
                                  text=runs_df["anomalies"], textposition="outside"))
            fig4.add_trace(go.Scatter(x=runs_df["batch_no"], y=runs_df["rate"],
                                      mode="lines+markers", yaxis="y2",
                                      name="Rate %", line=dict(color="#f39c12", width=2)))
            fig4.update_layout(
                paper_bgcolor="#0f1117", plot_bgcolor="#0f1117", font_color="white",
                yaxis=dict(title="Count"), height=320,
                yaxis2=dict(title="Rate (%)", overlaying="y", side="right"),
                legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(t=20, b=30),
                xaxis=dict(title="Batch #", dtick=1)
            )
            st.plotly_chart(fig4, use_container_width=True)

    # Detection method breakdown
    st.markdown("#### 🔧 Detection Method Breakdown")
    method_counts = alerts_df["method"].value_counts().reset_index()
    method_counts.columns = ["Method", "Count"]
    fig5 = px.bar(method_counts, x="Count", y="Method", orientation="h",
                  color="Count", color_continuous_scale="Reds", text="Count")
    fig5.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                       font_color="white", height=250, margin=dict(t=10, b=10),
                       coloraxis_showscale=False)
    st.plotly_chart(fig5, use_container_width=True)

    # ─────────────────────────────────────
    # ALERTS TABLE
    # ─────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗃️ All Logged Alerts (Live from SQLite)")

    col_f1, col_f2 = st.columns([1, 3])
    sev_filter = col_f1.multiselect("Filter by Severity",
                                     ["CRITICAL","HIGH","MEDIUM"],
                                     default=["CRITICAL","HIGH","MEDIUM"])
    display_alerts = alerts_df[alerts_df["severity"].isin(sev_filter)] if sev_filter else alerts_df
    display_alerts = display_alerts.sort_values("recency", ascending=False).reset_index(drop=True)
    display_alerts.columns = [c.replace("_"," ").title() for c in display_alerts.columns]

    st.dataframe(display_alerts, use_container_width=True, hide_index=True, height=300)

    csv_export = display_alerts.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Alerts CSV", csv_export,
                       "anomaly_alerts.csv", "text/csv")

else:
    st.info("▶️ Click **Run Next Batch** to start the live detection feed.")

conn.close()

# Footer
st.markdown("---")
st.caption(f"🕐 Last refreshed: {datetime.now().strftime('%H:%M:%S')}  |  "
           f"DB: `{DB_PATH}`  |  Source: `{CSV_PATH}`  |  Streamlit v1.58")
