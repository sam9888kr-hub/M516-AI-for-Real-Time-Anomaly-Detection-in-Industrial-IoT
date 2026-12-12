"""Streamlit dashboard for the SKAB calibrate-then-monitor project (M516).
Run:  streamlit run streamlit_app.py
Needs data/ (SKAB files) and figures/summary_stats.json + figures/per_experiment_results.csv from the notebook.
"""
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pipeline as P

st.set_page_config(page_title="SKAB fault monitor", layout="wide")


@st.cache_data
def experiments():
    return P.list_experiments("data")


@st.cache_data
def load(path):
    return P.load_experiment(path)


@st.cache_data
def run(path, fit_n, thr_n, k, pct):
    return P.monitor(load(path), fit_n=fit_n, thr_n=thr_n, k=k, pct=pct)


@st.cache_data
def summary():
    with open("figures/summary_stats.json") as f:
        return json.load(f)


ex = experiments()
page = st.sidebar.radio("Page", ["Overview", "Explore an experiment", "Monitor an experiment", "Results by experiment"])

if page == "Overview":
    st.title("Fault monitoring on a real pump test rig (SKAB)")
    s = summary()
    c = st.columns(4)
    c[0].metric("Experiments evaluated", s["n_experiments"])
    c[1].metric("Seconds of data", f"{s['total_seconds']:,}")
    c[2].metric("Anomalous share", f"{s['anomalous_seconds'] / s['total_seconds']:.0%}")
    m = pd.DataFrame(s["metrics"]).set_index("model")
    best = m["event detection rate"].max(); tie = int((m["event detection rate"] == best).sum())
    c[3].metric("Best event detection", f"{best:.0%}", "all models tied" if tie == len(m) else m["event detection rate"].idxmax())
    st.dataframe(m.round(3), width="stretch")
    st.caption("Each experiment is calibrated on its own first 300 s (200 s to fit, 100 s to set the threshold) and monitored afterwards.")

elif page == "Explore an experiment":
    st.header("Explore an experiment")
    name = st.selectbox("Experiment", ex["name"])
    row = ex.set_index("name").loc[name]
    d = load(row["path"])
    st.write(f"**{row['fault']}**, {len(d)} seconds, {int(d['anomaly'].sum())} labelled anomalous")
    sensors = st.multiselect("Sensors", P.ALL_SENSORS, default=["Volume Flow RateRMS", "Current", "Accelerometer2RMS"])
    for sname in sensors:
        fig = px.line(x=np.arange(len(d)), y=d[sname].values, labels={"x": "Seconds", "y": sname}, title=sname)
        for s0, e0 in P.runs(d["anomaly"].values == 1):
            fig.add_vrect(x0=s0, x1=e0, fillcolor="#C8553D", opacity=0.15, line_width=0)
        st.plotly_chart(fig, width="stretch")

elif page == "Monitor an experiment":
    st.header("Monitor an experiment")
    c = st.columns(4)
    names = [n for n in ex["name"] if n != "other/2"]
    name = c[0].selectbox("Experiment", names, index=names.index("valve1/3"))
    model = c[1].selectbox("Model", P.MODELS, index=2)
    fit_n = c[2].slider("Fit seconds", 100, 300, 200, 50)
    tuned = c[3].checkbox("Use tuned settings", True, help="Each model's own window, threshold percentile and persistence, chosen on valve1.")
    c2 = st.columns(2)
    k = c2[0].slider("Seconds above threshold to alarm", 1, 15, 8, disabled=tuned)
    pct = c2[1].slider("Threshold percentile (lower = more alarms)", 80.0, 99.9, 99.0, 0.1, disabled=tuned)
    row = ex.set_index("name").loc[name]
    res = run(row["path"], fit_n, 100, None if tuned else k, None if tuned else pct)
    s = res["scores"][model].values
    al = res["alarms"][model].values
    t_now = st.slider("Replay: current second", res["start"], len(s) - 1, len(s) - 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=s[: t_now + 1], mode="lines", name="score"))
    fig.add_hline(y=res["thr"][model], line_dash="dash", annotation_text="threshold")
    for s0, e0 in P.runs(res["y"] == 1):
        fig.add_vrect(x0=s0, x1=e0, fillcolor="#C8553D", opacity=0.15, line_width=0)
    for s0, e0 in P.runs(al[: t_now + 1]):
        fig.add_vrect(x0=s0, x1=e0, fillcolor="#3B5BA5", opacity=0.12, line_width=0)
    fig.add_vrect(x0=0, x1=res["start"], fillcolor="#2E7D6B", opacity=0.08, line_width=0)
    pos = s[s > 0]
    fig.update_yaxes(type="log", range=[float(np.log10(pos.min())) - 0.1, float(np.log10(pos.max())) + 0.1])
    st.plotly_chart(fig, width="stretch")
    agree = int(sum(res["alarms"][m].values[t_now] for m in P.SINGLE))
    d1, d2 = st.columns([3, 1])
    (d1.error if al[t_now] else d1.success)(f"Second {t_now}: {'ALARM' if al[t_now] else 'normal'}")
    d2.metric("Detectors in alarm", f"{agree} / {len(P.SINGLE)}", help="How many of the four single detectors are in alarm at this second.")
    ev = P.event_table(res, model)
    if ev:
        st.dataframe(pd.DataFrame(ev).rename(columns={"delay": "delay (s)"}), width="stretch")

else:
    st.header("Results by experiment")
    R = pd.read_csv("figures/per_experiment_results.csv")
    piv = R.pivot(index="name", columns="model", values="auc")[P.MODELS]
    piv = piv.loc[[n for n in ex["name"] if n in piv.index]]
    st.plotly_chart(px.imshow(piv, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=0.4, zmax=1, aspect="auto", height=800),
                    width="stretch")
    st.subheader("Fault types in the 'other' group (Mahalanobis distance)")
    st.dataframe(R[(R.group == "other") & (R.model == "Mahalanobis distance")][["name", "fault", "auc", "detected", "events"]].round(3),
                 width="stretch")
