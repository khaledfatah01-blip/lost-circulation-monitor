"""
Step 5 - Real-Time Lost-Circulation Monitoring Dashboard
=====================================================================
Project : Real-Time Proactive Detection of Lost Circulation
Author  : Khaled Ahmed Mohamed Abd Elftah (Suez University)

A Streamlit dashboard that replays the cleaned drilling data as a live
WITSML-style stream, scores every reading with the trained detector, and
raises a lost-circulation warning when the anomaly score crosses threshold.

Adds three thesis-aligned features:
  1. LCM recommendation panel  - maps loss severity -> treatment strategy
  2. Geological environment selector (Western Desert / Gulf of Suez / FORGE)
  3. Export of the event log to CSV (and PDF if reportlab is installed)

Run locally:
    streamlit run app.py
"""
from __future__ import annotations
import io
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = "data/processed/forge16a_clean.parquet"
MODEL_PATH = "models/forge_detector.joblib"

# --------------------------------------------------------------------------- #
# Domain knowledge: LCM strategy by environment and loss severity
# --------------------------------------------------------------------------- #
ENVIRONMENTS = [
    "Western Desert - fractured carbonate",
    "Gulf of Suez - complex pressure",
    "FORGE 16A - granite (baseline)",
]

LCM_TABLE = {
    "Western Desert - fractured carbonate": {
        "Seepage": dict(
            blend="Fine graded CaCO3 + fine cellulosic fibre",
            conc="10-20 ppb in active system",
            action="Sweep and continue; seal microfractures (wellbore strengthening).",
        ),
        "Partial": dict(
            blend="Medium/coarse CaCO3 + mica (F/M) + cedar fibre",
            conc="25-40 ppb; 30-50 bbl bridging pill",
            action="Spot bridging pill across loss zone; raise LCM in system.",
        ),
        "Severe / total": dict(
            blend="High-fluid-loss squeeze or graded CaCO3 + coarse nut plug",
            conc="50+ ppb; escalate to cross-linked/thixotropic cement if persistent",
            action="Squeeze the zone; if losses continue consider mud cap / MPD.",
        ),
    },
    "Gulf of Suez - complex pressure": {
        "Seepage": dict(
            blend="Fine graded CaCO3 (stress-cage / wellbore strengthening)",
            conc="10-20 ppb; keep ECD within the narrow window",
            action="Strengthen wellbore; avoid over-pressuring the formation.",
        ),
        "Partial": dict(
            blend="Engineered graded CaCO3 + fibre blend",
            conc="25-40 ppb; controlled bridging pill",
            action="Bridge while holding ECD; monitor the mud-weight window closely.",
        ),
        "Severe / total": dict(
            blend="Engineered squeeze pill; managed-pressure drilling",
            conc="High-conc squeeze; plan cement/casing point if unresolved",
            action="Deploy MPD; squeeze and evaluate a liner/casing point.",
        ),
    },
    "FORGE 16A - granite (baseline)": {
        "Seepage": dict(
            blend="Fine CaCO3 + fibre",
            conc="10-20 ppb",
            action="Sweep and monitor returns.",
        ),
        "Partial": dict(
            blend="Coarse CaCO3 + nut shells + mica",
            conc="30-50 ppb bridging pill",
            action="Spot bridging pill across the fractured interval.",
        ),
        "Severe / total": dict(
            blend="Cement plug / gunk squeeze",
            conc="Balanced plug",
            action="Set a plug; drill ahead with mud cap if required.",
        ),
    },
}

COST_NOTE = ("Cost control: start with the lowest-cost fine LCM and escalate only if "
             "losses persist - avoids over-treating minor seepage.")


# --------------------------------------------------------------------------- #
# Pure logic (no Streamlit) - unit-testable
# --------------------------------------------------------------------------- #
def compute_scores(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score every row with the trained detector; flag alerts while circulating."""
    df = df.copy()
    if "pit_trend" not in df.columns:
        df["pit_trend"] = df["pit_rate"].rolling(30, min_periods=10).mean()
    feats = bundle["features"]
    M = df[feats].replace([np.inf, -np.inf], np.nan)
    valid = M.dropna()
    score = pd.Series(np.nan, index=df.index)
    if len(valid):
        s = -bundle["model"].score_samples(bundle["scaler"].transform(valid.values))
        score.loc[valid.index] = s
    df["anomaly_score"] = score
    thr = bundle["threshold"]
    circ = df["is_circulating"] if "is_circulating" in df.columns else True
    df["is_anomaly"] = (df["anomaly_score"] > thr) & circ
    return df


def loss_severity(pit_loss_rate: float, return_flow: float) -> str:
    """Classify severity from pit loss rate (bbl/min) and return flow (%)."""
    if return_flow is not None and return_flow < 15:
        return "Severe / total"
    if pit_loss_rate > 5:
        return "Severe / total"
    if pit_loss_rate > 1:
        return "Partial"
    return "Seepage"


def recommend_lcm(env: str, severity: str) -> dict:
    return LCM_TABLE.get(env, LCM_TABLE[ENVIRONMENTS[0]]).get(severity, {})


def _pit_loss_rate(df: pd.DataFrame, ts) -> float:
    """Approx sustained pit loss rate (bbl/min) over the 5 min ending at ts."""
    win = df.loc[:ts].tail(30)
    if len(win) < 2 or "pit_vol" not in win:
        return 0.0
    dv = win["pit_vol"].iloc[-1] - win["pit_vol"].iloc[0]
    dt_min = max(1e-6, (win.index[-1] - win.index[0]).total_seconds() / 60.0)
    return max(0.0, -dv / dt_min)


def build_event_log(scored: pd.DataFrame, merge_gap_min: int = 30) -> pd.DataFrame:
    """One row per loss episode: a sustained alert (>=3 samples), with onsets
    within merge_gap_min minutes collapsed into a single episode."""
    a = scored["is_anomaly"].fillna(False).astype(bool)
    sustained = a & a.shift(1, fill_value=False) & a.shift(2, fill_value=False)
    raw_onsets = sustained & ~sustained.shift(1, fill_value=False)
    kept, last = [], None
    gap = pd.Timedelta(minutes=merge_gap_min)
    for ts in scored.index[raw_onsets]:
        if last is None or (ts - last) > gap:
            kept.append(ts)
            last = ts
    rows = []
    for ts in kept:
        r = scored.loc[ts]
        rate = _pit_loss_rate(scored, ts)
        rf = float(r["return_flow"]) if "return_flow" in scored and pd.notna(r.get("return_flow")) else None
        rows.append({
            "timestamp": ts,
            "depth_ft": round(float(r.get("hole_depth", np.nan)), 0) if pd.notna(r.get("hole_depth", np.nan)) else None,
            "anomaly_score": round(float(r["anomaly_score"]), 3),
            "pit_loss_bbl_min": round(rate, 2),
            "return_flow_pct": round(rf, 1) if rf is not None else None,
            "severity": loss_severity(rate, rf),
        })
    return pd.DataFrame(rows)


def make_pdf(events: pd.DataFrame, env: str) -> bytes | None:
    """Build a simple PDF report; returns None if reportlab is unavailable."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
    except Exception:
        return None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    story = [Paragraph("Lost-Circulation Event Report", styles["Title"]),
             Paragraph(f"Environment: {env}", styles["Normal"]),
             Paragraph(f"Generated: {datetime.utcnow():%Y-%m-%d %H:%M UTC}", styles["Normal"]),
             Spacer(1, 12)]
    if len(events):
        cols = ["timestamp", "depth_ft", "anomaly_score", "pit_loss_bbl_min", "severity"]
        data = [cols] + events[cols].astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ]))
        story.append(t)
    else:
        story.append(Paragraph("No events recorded.", styles["Normal"]))
    doc.build(story)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #
def run_app() -> None:
    import time

    st.set_page_config(page_title="Lost Circulation Monitor", layout="wide")

    @st.cache_resource
    def load_bundle(path):
        return joblib.load(path)

    @st.cache_data
    def load_scored(data_path, model_path):
        df = pd.read_parquet(data_path)
        bundle = load_bundle(model_path)
        return compute_scores(df, bundle), bundle["threshold"]

    # ---- sidebar ----
    st.sidebar.title("Controls")
    env = st.sidebar.selectbox("Geological environment", ENVIRONMENTS, index=0,
                               help="Calibration context - adjusts the LCM strategy.")
    data_path = st.sidebar.text_input("Data file", DATA_PATH)
    model_path = st.sidebar.text_input("Model file", MODEL_PATH)
    window_min = st.sidebar.slider("Display window (minutes)", 10, 120, 40, 5)
    speed = st.sidebar.select_slider("Playback speed", [1, 2, 4, 8, 16], value=8)

    try:
        scored, thr = load_scored(data_path, model_path)
    except Exception as e:
        st.error(f"Could not load data or model ({e}). Run Step 4 first, then set the paths "
                 f"in the sidebar to your f9a/forge parquet and models/forge_detector.joblib.")
        st.stop()

    n = len(scored)
    win = window_min * 6  # 10-second samples per minute

    if "idx" not in st.session_state:
        st.session_state.idx = min(win, n - 1)
    if "playing" not in st.session_state:
        st.session_state.playing = False

    c1, c2, c3, _ = st.sidebar.columns(4)
    if c1.button("Play"):
        st.session_state.playing = True
    if c2.button("Pause"):
        st.session_state.playing = False
    if c3.button("Reset"):
        st.session_state.idx = min(win, n - 1)
        st.session_state.playing = False
    st.session_state.idx = st.sidebar.slider("Scrub position", 1, n - 1, st.session_state.idx)

    idx = int(st.session_state.idx)
    row = scored.iloc[idx]
    lo = max(0, idx - win)
    view = scored.iloc[lo:idx + 1]
    alerting = bool(row.get("is_anomaly", False))

    # ---- header + status ----
    head, badge = st.columns([4, 1])
    head.subheader("Lost circulation monitor - FORGE 16A(78)-32")
    head.caption(f"WITSML stream (10 s) · {env}")
    if alerting:
        badge.error("ALERT")
    else:
        badge.success("Normal")

    # ---- alert banner + LCM panel ----
    rate = _pit_loss_rate(scored, scored.index[idx])
    rf = float(row["return_flow"]) if "return_flow" in scored and pd.notna(row.get("return_flow")) else None
    severity = loss_severity(rate, rf)
    if alerting:
        st.error(f"**Lost-circulation warning** - anomaly {row['anomaly_score']:.2f} > {thr:.2f} "
                 f"at {row.get('hole_depth', float('nan')):.0f} ft · severity: {severity} "
                 f"(~{rate:.1f} bbl/min).")

    # ---- metric tiles ----
    m = st.columns(6)
    m[0].metric("Depth (ft)", f"{row.get('hole_depth', float('nan')):.0f}")
    m[1].metric("Return flow (%)", f"{rf:.0f}" if rf is not None else "-")
    m[2].metric("Pit gain/loss (bbl)", f"{row.get('pit_gl', float('nan')):.0f}")
    m[3].metric("Pit volume (bbl)", f"{row.get('pit_vol', float('nan')):.0f}")
    m[4].metric("SPP (psi)", f"{row.get('spp', float('nan')):.0f}")
    m[5].metric("Flow in (gpm)", f"{row.get('flow_in', float('nan')):.0f}")

    # ---- charts ----
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view.index, y=view["anomaly_score"],
                                 mode="lines", name="anomaly score", line=dict(color="#3182ce")))
        fig.add_hline(y=thr, line_dash="dash", line_color="#e53e3e",
                      annotation_text="threshold")
        al = view[view["is_anomaly"] == True]  # noqa: E712
        fig.add_trace(go.Scatter(x=al.index, y=al["anomaly_score"], mode="markers",
                                 name="alert", marker=dict(color="#e53e3e", size=6)))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                          title="Anomaly score", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        f2 = go.Figure()
        if "return_flow" in view:
            f2.add_trace(go.Scatter(x=view.index, y=view["return_flow"], name="return flow (%)",
                                    line=dict(color="#2b6cb0")))
        if "pit_vol" in view:
            f2.add_trace(go.Scatter(x=view.index, y=view["pit_vol"], name="pit volume (bbl)",
                                    line=dict(color="#dd6b20"), yaxis="y2"))
        f2.update_layout(height=240, margin=dict(l=10, r=10, t=30, b=10), title="Key channels",
                         yaxis=dict(title="return %"), yaxis2=dict(title="pit bbl", overlaying="y", side="right"),
                         legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(f2, use_container_width=True)

    # ---- LCM recommendation panel ----
    with right:
        st.markdown("#### LCM recommendation")
        if alerting:
            rec = recommend_lcm(env, severity)
            st.markdown(f"**Severity:** {severity}")
            st.markdown(f"**Recommended blend:** {rec.get('blend', '-')}")
            st.markdown(f"**Concentration:** {rec.get('conc', '-')}")
            st.markdown(f"**Action:** {rec.get('action', '-')}")
            st.info(COST_NOTE)
        else:
            st.success("No active loss detected. Continue normal drilling; keep baseline "
                       "LCM concentration for the current interval.")

    # ---- event log + export ----
    st.markdown("#### Event log")
    events = build_event_log(scored.iloc[:idx + 1])
    if len(events):
        show = events.sort_values("timestamp", ascending=False).head(15)
        st.dataframe(show, use_container_width=True, hide_index=True)
        e1, e2 = st.columns(2)
        e1.download_button("Export CSV", events.to_csv(index=False).encode(),
                           file_name="loss_events.csv", mime="text/csv")
        pdf = make_pdf(events, env)
        if pdf:
            e2.download_button("Export PDF", pdf, file_name="loss_events.pdf",
                               mime="application/pdf")
        else:
            e2.caption("Install reportlab for PDF export: pip install reportlab")
    else:
        st.caption("No events yet at this position.")

    # ---- playback engine ----
    if st.session_state.playing and idx < n - 1:
        st.session_state.idx = min(n - 1, idx + speed * 6)  # advance ~speed minutes/frame
        time.sleep(0.4)
        st.rerun()


if __name__ == "__main__":
    run_app()
