"""
Real-Time Inactive Customer Anomaly Detection
=============================================
→ Loads superstore_data.csv into SQLite
→ Simulates a live feed of incoming customer records
→ Detects inactivity anomalies using Z-Score + IQR methods
→ Logs alerts to DB, prints live to console, saves summary report
→ Visualizes anomaly distribution at the end

Run: python realtime_anomaly_detection.py
"""

import sqlite3
import pandas as pd
import numpy as np
import time
import os
import random
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CSV_PATH        = "superstore_data.csv"
DB_PATH         = "customer_anomalies.db"
FEED_INTERVAL   = 0.4          # seconds between each simulated record
BATCH_SIZE      = 10           # records per live batch
ZSCORE_THRESH   = 2.5          # z-score threshold for anomaly
IQR_MULTIPLIER  = 1.5          # IQR fence multiplier
RECENCY_HARD    = 85           # hard threshold (days) — always flag above this
ALERT_COLOR     = "\033[91m"   # red
OK_COLOR        = "\033[92m"   # green
WARN_COLOR      = "\033[93m"   # yellow
RESET           = "\033[0m"
BOLD            = "\033[1m"


# ═══════════════════════════════════════════
# 1. DATABASE SETUP
# ═══════════════════════════════════════════
def init_db(conn):
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id               INTEGER PRIMARY KEY,
            year_birth       INTEGER,
            education        TEXT,
            marital_status   TEXT,
            income           REAL,
            total_children   INTEGER,
            enroll_date      TEXT,
            recency          INTEGER,
            total_spend      REAL,
            total_purchases  INTEGER,
            response         INTEGER,
            ingested_at      TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS anomaly_alerts (
            alert_id         INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id      INTEGER,
            recency          INTEGER,
            zscore           REAL,
            iqr_flag         INTEGER,
            hard_flag        INTEGER,
            severity         TEXT,
            method           TEXT,
            detected_at      TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS detection_runs (
            run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_no     INTEGER,
            total_in     INTEGER,
            anomalies    INTEGER,
            run_at       TEXT
        )
    """)

    conn.commit()
    print(f"  {OK_COLOR}✓ SQLite DB initialised → {DB_PATH}{RESET}")


# ═══════════════════════════════════════════
# 2. LOAD & CLEAN CSV → DB
# ═══════════════════════════════════════════
def load_csv_to_db(conn):
    df = pd.read_csv(CSV_PATH)

    # Clean
    df.rename(columns={"Dt_Customer": "enroll_date"}, inplace=True)
    df["Income"].fillna(df["Income"].median(), inplace=True)
    df["total_spend"] = (df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"]
                         + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"])
    df["total_purchases"] = (df["NumDealsPurchases"] + df["NumWebPurchases"]
                              + df["NumCatalogPurchases"] + df["NumStorePurchases"])
    df["total_children"] = df["Kidhome"] + df["Teenhome"]
    df["ingested_at"] = datetime.now().isoformat()

    df_db = df[[
        "Id", "Year_Birth", "Education", "Marital_Status", "Income",
        "total_children", "enroll_date", "Recency", "total_spend",
        "total_purchases", "Response", "ingested_at"
    ]].copy()
    df_db.columns = [
        "id", "year_birth", "education", "marital_status", "income",
        "total_children", "enroll_date", "recency", "total_spend",
        "total_purchases", "response", "ingested_at"
    ]

    df_db.to_sql("customers", conn, if_exists="replace", index=False)
    conn.commit()
    print(f"  {OK_COLOR}✓ {len(df_db):,} customer records loaded into DB{RESET}")
    return df_db


# ═══════════════════════════════════════════
# 3. TRAIN BASELINE STATISTICS
# ═══════════════════════════════════════════
def compute_baseline(df):
    rec = df["recency"]
    stats = {
        "mean"  : rec.mean(),
        "std"   : rec.std(),
        "q1"    : rec.quantile(0.25),
        "q3"    : rec.quantile(0.75),
        "iqr"   : rec.quantile(0.75) - rec.quantile(0.25),
    }
    stats["iqr_upper"] = stats["q3"] + IQR_MULTIPLIER * stats["iqr"]
    print(f"\n  {BOLD}Baseline Recency Stats{RESET}")
    print(f"    Mean : {stats['mean']:.1f} days")
    print(f"    Std  : {stats['std']:.1f} days")
    print(f"    IQR Upper Fence : {stats['iqr_upper']:.1f} days")
    print(f"    Z-Score Threshold : >{ZSCORE_THRESH}")
    print(f"    Hard Threshold    : >{RECENCY_HARD} days")
    return stats


# ═══════════════════════════════════════════
# 4. ANOMALY DETECTION LOGIC
# ═══════════════════════════════════════════
def detect_anomaly(row, stats):
    recency   = row["recency"]
    zscore    = (recency - stats["mean"]) / stats["std"]
    iqr_flag  = int(recency > stats["iqr_upper"])
    hard_flag = int(recency > RECENCY_HARD)
    z_flag    = int(abs(zscore) > ZSCORE_THRESH)

    is_anomaly = bool(z_flag or iqr_flag or hard_flag)

    if is_anomaly:
        if hard_flag and z_flag:
            severity = "CRITICAL"
        elif hard_flag or z_flag:
            severity = "HIGH"
        else:
            severity = "MEDIUM"
        methods = []
        if z_flag:   methods.append("ZScore")
        if iqr_flag: methods.append("IQR")
        if hard_flag: methods.append("HardThreshold")
        method = "+".join(methods)
    else:
        severity = "NORMAL"
        method   = "-"

    return {
        "is_anomaly" : is_anomaly,
        "zscore"     : round(zscore, 3),
        "iqr_flag"   : iqr_flag,
        "hard_flag"  : hard_flag,
        "severity"   : severity,
        "method"     : method,
    }


# ═══════════════════════════════════════════
# 5. LOG ALERT TO DB
# ═══════════════════════════════════════════
def log_alert(conn, row, result):
    conn.execute("""
        INSERT INTO anomaly_alerts
        (customer_id, recency, zscore, iqr_flag, hard_flag, severity, method, detected_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        int(row["id"]),
        int(row["recency"]),
        result["zscore"],
        result["iqr_flag"],
        result["hard_flag"],
        result["severity"],
        result["method"],
        datetime.now().isoformat(),
    ))
    conn.commit()


def log_run(conn, batch_no, total_in, anomalies):
    conn.execute("""
        INSERT INTO detection_runs (batch_no, total_in, anomalies, run_at)
        VALUES (?, ?, ?, ?)
    """, (batch_no, total_in, anomalies, datetime.now().isoformat()))
    conn.commit()


# ═══════════════════════════════════════════
# 6. LIVE FEED SIMULATION
# ═══════════════════════════════════════════
def severity_color(sev):
    return {
        "CRITICAL": ALERT_COLOR + BOLD,
        "HIGH"    : ALERT_COLOR,
        "MEDIUM"  : WARN_COLOR,
        "NORMAL"  : OK_COLOR,
    }.get(sev, RESET)


def run_live_feed(conn, df, stats, num_batches=8):
    print(f"\n{'═'*60}")
    print(f"  {BOLD}REAL-TIME ANOMALY DETECTION STARTED{RESET}")
    print(f"  Simulating {num_batches} batches × {BATCH_SIZE} records")
    print(f"{'═'*60}")

    all_results = []
    sample_pool = df.sample(frac=1, random_state=42).reset_index(drop=True)
    pointer = 0

    for batch_no in range(1, num_batches + 1):
        batch = sample_pool.iloc[pointer: pointer + BATCH_SIZE]
        pointer += BATCH_SIZE
        if pointer >= len(sample_pool):
            pointer = 0

        batch_anomalies = 0
        print(f"\n  {BOLD}── Batch {batch_no}/{num_batches}  [{datetime.now().strftime('%H:%M:%S')}] ──{RESET}")
        print(f"  {'ID':<8} {'Recency':>8} {'Z-Score':>9} {'IQR':>5} {'Hard':>5} {'Severity':<12} {'Method'}")
        print(f"  {'-'*70}")

        for _, row in batch.iterrows():
            result = detect_anomaly(row, stats)
            sc = severity_color(result["severity"])

            print(f"  {sc}{int(row['id']):<8} {int(row['recency']):>8} "
                  f"{result['zscore']:>9.3f} {result['iqr_flag']:>5} "
                  f"{result['hard_flag']:>5}  {result['severity']:<12} {result['method']}{RESET}")

            if result["is_anomaly"]:
                log_alert(conn, row, result)
                batch_anomalies += 1

            all_results.append({**row.to_dict(), **result})
            time.sleep(FEED_INTERVAL)

        log_run(conn, batch_no, BATCH_SIZE, batch_anomalies)
        rate = batch_anomalies / BATCH_SIZE * 100
        color = ALERT_COLOR if rate > 30 else WARN_COLOR if rate > 15 else OK_COLOR
        print(f"\n  {color}Batch {batch_no} summary → {batch_anomalies}/{BATCH_SIZE} anomalies "
              f"({rate:.0f}% flagged){RESET}")

    return pd.DataFrame(all_results)


# ═══════════════════════════════════════════
# 7. QUERY SUMMARY FROM DB
# ═══════════════════════════════════════════
def print_db_summary(conn):
    print(f"\n{'═'*60}")
    print(f"  {BOLD}DATABASE SUMMARY (live query){RESET}")
    print(f"{'═'*60}")

    total    = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    alerts   = conn.execute("SELECT COUNT(*) FROM anomaly_alerts").fetchone()[0]
    critical = conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE severity='CRITICAL'").fetchone()[0]
    high     = conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE severity='HIGH'").fetchone()[0]
    medium   = conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE severity='MEDIUM'").fetchone()[0]

    print(f"  Total customers in DB  : {total:,}")
    print(f"  Total alerts logged    : {alerts}")
    print(f"  {ALERT_COLOR+BOLD}  CRITICAL : {critical}{RESET}")
    print(f"  {ALERT_COLOR}  HIGH     : {high}{RESET}")
    print(f"  {WARN_COLOR}  MEDIUM   : {medium}{RESET}")

    print(f"\n  {BOLD}Top 5 Most Inactive Customers{RESET}")
    top5 = conn.execute("""
        SELECT a.customer_id, a.recency, a.zscore, a.severity, a.method, a.detected_at
        FROM anomaly_alerts a
        ORDER BY a.recency DESC LIMIT 5
    """).fetchall()
    print(f"  {'CustID':<10} {'Recency':>8} {'Z-Score':>9} {'Severity':<12} {'Method':<25} {'Detected At'}")
    print(f"  {'-'*80}")
    for row in top5:
        sc = severity_color(row[3])
        print(f"  {sc}{row[0]:<10} {row[1]:>8} {row[2]:>9.3f} {row[3]:<12} {row[4]:<25} {row[5]}{RESET}")


# ═══════════════════════════════════════════
# 8. VISUALIZATION
# ═══════════════════════════════════════════
def visualize(conn, results_df):
    alerts_df = pd.read_sql("SELECT * FROM anomaly_alerts", conn)
    all_df    = pd.read_sql("SELECT * FROM customers", conn)

    fig = plt.figure(figsize=(16, 11))
    fig.suptitle("Real-Time Inactive Customer Anomaly Detection — Report",
                 fontsize=15, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    BG = "#F8F9FA"
    fig.patch.set_facecolor(BG)

    # ── Plot 1: Recency distribution + anomaly threshold ──
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor(BG)
    rec = all_df["recency"]
    ax1.hist(rec, bins=40, color="#AED6F1", edgecolor="white", linewidth=0.5, label="All Customers")
    if len(alerts_df):
        ax1.hist(alerts_df["recency"], bins=20, color="#E74C3C",
                 edgecolor="white", alpha=0.7, label="Anomalies")
    ax1.axvline(RECENCY_HARD, color="red", linestyle="--", linewidth=1.5,
                label=f"Hard Threshold ({RECENCY_HARD}d)")
    iqr_upper = rec.quantile(0.75) + IQR_MULTIPLIER * (rec.quantile(0.75) - rec.quantile(0.25))
    ax1.axvline(iqr_upper, color="darkorange", linestyle=":", linewidth=1.5,
                label=f"IQR Fence ({iqr_upper:.0f}d)")
    ax1.set_title("Recency Distribution with Anomaly Thresholds")
    ax1.set_xlabel("Days Since Last Purchase (Recency)")
    ax1.set_ylabel("Customer Count")
    ax1.legend(fontsize=8)

    # ── Plot 2: Severity breakdown pie ──
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(BG)
    if len(alerts_df):
        sev_counts = alerts_df["severity"].value_counts()
        colors_map = {"CRITICAL": "#C0392B", "HIGH": "#E74C3C", "MEDIUM": "#F39C12"}
        colors = [colors_map.get(s, "#95A5A6") for s in sev_counts.index]
        ax2.pie(sev_counts.values, labels=sev_counts.index, autopct="%1.1f%%",
                colors=colors, startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax2.set_title("Alert Severity Breakdown")

    # ── Plot 3: Anomalies per batch ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(BG)
    runs_df = pd.read_sql("SELECT * FROM detection_runs", conn)
    if len(runs_df):
        bars = ax3.bar(runs_df["batch_no"], runs_df["anomalies"],
                       color="#E74C3C", edgecolor="white")
        for bar in bars:
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     str(int(bar.get_height())), ha="center", va="bottom", fontsize=8)
        ax3.set_title("Anomalies Detected per Batch")
        ax3.set_xlabel("Batch Number")
        ax3.set_ylabel("Anomaly Count")
        ax3.set_xticks(runs_df["batch_no"])

    # ── Plot 4: Z-Score scatter ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(BG)
    if len(results_df):
        normal = results_df[~results_df["is_anomaly"]]
        anomaly = results_df[results_df["is_anomaly"]]
        ax4.scatter(normal["recency"], normal["zscore"],
                    color="#2ECC71", alpha=0.5, s=20, label="Normal")
        ax4.scatter(anomaly["recency"], anomaly["zscore"],
                    color="#E74C3C", alpha=0.8, s=40, label="Anomaly", zorder=5)
        ax4.axhline(ZSCORE_THRESH, color="darkorange", linestyle="--",
                    linewidth=1, label=f"Z={ZSCORE_THRESH}")
        ax4.axhline(-ZSCORE_THRESH, color="darkorange", linestyle="--", linewidth=1)
        ax4.set_title("Recency vs Z-Score")
        ax4.set_xlabel("Recency (days)")
        ax4.set_ylabel("Z-Score")
        ax4.legend(fontsize=8)

    # ── Plot 5: Detection method breakdown ──
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(BG)
    if len(alerts_df):
        method_counts = alerts_df["method"].value_counts()
        colors5 = plt.cm.Set2(np.linspace(0, 1, len(method_counts)))
        bars = ax5.barh(method_counts.index, method_counts.values,
                        color=colors5, edgecolor="white")
        for bar in bars:
            ax5.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                     str(int(bar.get_width())), va="center", fontsize=8)
        ax5.set_title("Alerts by Detection Method")
        ax5.set_xlabel("Count")

    plt.tight_layout()
    plt.savefig("anomaly_report.png", dpi=150, bbox_inches="tight")
    print(f"\n  ✓ Saved: anomaly_report.png")
    plt.close()


# ═══════════════════════════════════════════
# 9. MAIN
# ═══════════════════════════════════════════
def main():
    print(f"\n{'═'*60}")
    print(f"  {BOLD}REAL-TIME INACTIVE CUSTOMER ANOMALY DETECTION{RESET}")
    print(f"  DB: {DB_PATH}  |  Source: {CSV_PATH}")
    print(f"{'═'*60}\n")

    # Remove old DB for a clean run
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)

    print("[ STEP 1 ] Initialising database...")
    init_db(conn)

    print("\n[ STEP 2 ] Loading CSV into SQLite...")
    df = load_csv_to_db(conn)

    print("\n[ STEP 3 ] Computing baseline statistics...")
    stats = compute_baseline(df)

    print("\n[ STEP 4 ] Starting live feed simulation...")
    results_df = run_live_feed(conn, df, stats, num_batches=8)

    print("\n[ STEP 5 ] Querying DB for summary...")
    print_db_summary(conn)

    print("\n[ STEP 6 ] Generating anomaly report...")
    visualize(conn, results_df)

    conn.close()

    print(f"\n{'═'*60}")
    print(f"  {OK_COLOR+BOLD}✓ DETECTION COMPLETE{RESET}")
    print(f"  DB saved  → {DB_PATH}")
    print(f"  Report    → anomaly_report.png")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
