import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
import networkx as nx
import matplotlib.pyplot as plt

st.set_page_config(layout="wide", page_title="BEIS Dashboard")

st.title("Behavioural Escalation Intelligence System (BEIS)")
st.caption("A Multi-Platform Behavioural Analytics & Escalation Prediction Framework for Conflict Discourse")

@st.cache_data
def load_data():
    try:
        daily_df = pd.read_csv("data/daily_timeseries.csv")
        raw_df = pd.read_csv("data/engineered_dataset.csv")
        return daily_df, raw_df
    except Exception as e:
        return None, None

@st.cache_resource
def load_models():
    try:
        xgb_escalation = joblib.load("models/xgb_escalation.pkl")
        xgb_state = joblib.load("models/xgb_state.pkl")
        le = joblib.load("models/label_encoder.pkl")
        features = joblib.load("models/features.pkl")
        return xgb_escalation, xgb_state, le, features
    except:
        return None, None, None, None

daily_df, raw_df = load_data()
xgb_esc, xgb_state, le, features = load_models()

if daily_df is None:
    st.warning("Data not found. Please run the preprocessing, signal engineering, and modeling pipelines first.")
    st.stop()

# Top KPIs for the most recent day
latest_day = daily_df.iloc[-1]
current_wbei = latest_day['wbei_score']
current_state = latest_day['current_state']

if xgb_esc is not None:
    # Predict for the most recent day (to forecast 5 days out)
    latest_X = latest_day[features].to_frame().T.astype(float)
    esc_prob = xgb_esc.predict_proba(latest_X)[0][1] * 100
    pred_state_idx = xgb_state.predict(latest_X)[0]
    pred_state = le.inverse_transform([pred_state_idx])[0]
else:
    esc_prob = 0
    pred_state = "Unknown"

# --- TOP ROW ---
col1, col2, col3, col4 = st.columns(4)

col1.metric("War Behavioural Escalation Index", f"{current_wbei:.1f} / 100")
col2.metric("Escalation Prob (Next 7 Days)", f"{esc_prob:.1f}%")
col3.metric("Current State", current_state)
col4.metric("Predicted State", pred_state)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Behavioural Escalation Gauge")
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = current_wbei,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "WBEI"},
        gauge = {'axis': {'range': [None, 100]},
                 'bar': {'color': "darkred"},
                 'steps': [
                     {'range': [0, 30], 'color': "lightgreen"},
                     {'range': [30, 70], 'color': "yellow"},
                     {'range': [70, 100], 'color': "red"}]}
    ))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Primary Behavioural Drivers (Explainability)")
    if xgb_esc is not None:
        explainer = shap.TreeExplainer(xgb_esc)
        shap_values = explainer.shap_values(latest_X)
        
        # Sort features by SHAP value importance for the latest prediction
        shap_df = pd.DataFrame({'Feature': features, 'Impact': shap_values[0]})
        shap_df = shap_df.sort_values(by='Impact', key=abs, ascending=False).head(4)
        
        st.write("Escalation probability driven by:")
        for _, row in shap_df.iterrows():
            direction = "+" if row['Impact'] > 0 else "-"
            color = "red" if row['Impact'] > 0 else "green"
            st.markdown(f"- **{row['Feature']}**: <span style='color:{color}'>{direction}{abs(row['Impact']):.4f}</span> impact", unsafe_allow_html=True)
    else:
        st.write("Models not loaded.")

st.markdown("---")

st.subheader("Emotion Trend Graph")
fig_emotions = px.line(daily_df, x='date', y=['avg_fear', 'avg_anger', 'avg_hope'], 
                       title="Daily Average Emotion Scores",
                       labels={'value': 'Score', 'date': 'Date', 'variable': 'Emotion'})
st.plotly_chart(fig_emotions, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Cascade Velocity Heatmap")
    if raw_df is not None and 'platform' in raw_df.columns:
        # Average cascade velocity by platform and date
        if 'date' in raw_df.columns:
            heatmap_data = raw_df.groupby(['date', 'platform'])['cascade_velocity'].mean().reset_index()
            fig_hm = px.density_heatmap(heatmap_data, x="date", y="platform", z="cascade_velocity", 
                                        histfunc="avg", title="Cascade Velocity by Platform over Time")
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.write("Date column missing in raw dataset.")

with col2:
    st.subheader("Polarization Cluster Map (Demo)")
    if raw_df is not None and 'polarization_cluster_id' in raw_df.columns:
        cluster_counts = raw_df['polarization_cluster_id'].value_counts().reset_index()
        cluster_counts.columns = ['Cluster', 'Count']
        # Filter out noise (-1)
        cluster_counts = cluster_counts[cluster_counts['Cluster'] != -1]
        
        # Map numeric clusters to descriptive names
        cluster_names = {
            0: "Moderate / Neutral Discussion",
            1: "Proactive Escalation (Aggressive)",
            2: "Fear / Defensive Posturing",
            3: "Geopolitical Commentary",
            4: "Misinformation / Conspiracy"
        }
        
        # Apply mapping, defaulting to "Group X" if dynamic clusters exceed our map
        cluster_counts['Cluster Name'] = cluster_counts['Cluster'].apply(
            lambda x: cluster_names.get(x, f"Polarization Group {x}")
        )
        
        fig_pie = px.pie(cluster_counts, values='Count', names='Cluster Name', title="Comment Distribution Across Polarization Clusters")
        st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")
st.subheader("Misinformation Density Score")
fig_misinfo = px.bar(daily_df, x='date', y='avg_misinfo', title="Daily Misinformation Density",
                     color='avg_misinfo', color_continuous_scale='Reds')
st.plotly_chart(fig_misinfo, use_container_width=True)
