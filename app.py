import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.io import loadmat
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Battery Intelligence",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = ["discharge_time", "mean_voltage", "min_voltage", "max_temp", "mean_temp"]
EOL_CAPACITY = 1.4
DEGRADED_CAPACITY = 1.7
BATTERY_COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24"]

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp { background: #0b1120; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg,#172033,#111827);
        border: 1px solid #263449; padding: 15px 17px; border-radius: 13px;
    }
    [data-testid="stMetricLabel"] { color: #9ca3af; }
    [data-testid="stMetricValue"] { color: #f8fafc; }
    .block-container { padding-top: 1.5rem; }
    h1,h2,h3 { color: #f8fafc; }
    .small-muted { color: #94a3b8; font-size: .88rem; }
    div[data-testid="stAlert"] { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


# ---------- Data loading ----------
def scalar(x):
    a = np.asarray(x).squeeze()
    if a.size == 1:
        return float(a)
    return a


def load_battery_mat(file_bytes, battery_name):
    """Read discharge cycles from one NASA-style .mat battery file."""
    mat = loadmat(io.BytesIO(file_bytes), struct_as_record=False, squeeze_me=True)
    if battery_name not in mat:
        candidates = [k for k in mat if not k.startswith("__")]
        if len(candidates) == 1:
            battery_name = candidates[0]
        else:
            raise ValueError(
                f"Could not find variable '{battery_name}' in the MAT file. "
                f"Available variables: {candidates}"
            )

    battery = mat[battery_name]
    cycles = np.atleast_1d(battery.cycle)
    rows, discharge_cycle = [], 0

    for cycle in cycles:
        cycle_type = str(getattr(cycle, "type", "")).strip().lower()
        if cycle_type != "discharge":
            continue

        data = cycle.data
        voltage = np.asarray(data.Voltage_measured, dtype=float).ravel()
        temperature = np.asarray(data.Temperature_measured, dtype=float).ravel()
        times = np.asarray(data.Time, dtype=float).ravel()
        capacity = float(np.asarray(data.Capacity).squeeze())

        if not len(voltage) or not len(temperature) or not len(times):
            continue

        discharge_cycle += 1
        rows.append({
            "battery": battery_name,
            "cycle": discharge_cycle,
            "capacity": capacity,
            "discharge_time": float(times[-1]),
            "mean_voltage": float(np.mean(voltage)),
            "min_voltage": float(np.min(voltage)),
            "max_temp": float(np.max(temperature)),
            "mean_temp": float(np.mean(temperature)),
        })

    if not rows:
        raise ValueError(f"No discharge cycles were found in {battery_name}.")
    return pd.DataFrame(rows)


def add_targets(frame):
    pieces = []
    for battery, group in frame.groupby("battery"):
        g = group.sort_values("cycle").copy()
        first_capacity = float(g["capacity"].iloc[0])
        g["SOH"] = g["capacity"] / first_capacity * 100.0
        eol_rows = g[g["capacity"] <= EOL_CAPACITY]
        eol_cycle = int(eol_rows["cycle"].iloc[0]) if len(eol_rows) else int(g["cycle"].max())
        g["RUL"] = (eol_cycle - g["cycle"]).clip(lower=0)
        g["health"] = pd.cut(
            g["capacity"],
            bins=[0, EOL_CAPACITY, DEGRADED_CAPACITY, np.inf],
            labels=["End-of-life", "Degraded", "Healthy"],
            include_lowest=True,
        ).astype("object")
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def health_color(label):
    return {"Healthy": "#34d399", "Degraded": "#fbbf24", "End-of-life": "#fb7185"}.get(label, "#94a3b8")


@st.cache_data(show_spinner=False)
def cached_targets(df):
    return add_targets(df)


def train_prediction_models(df):
    X = df[FEATURES]
    capacity_model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
    soh_model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
    rul_model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
    health_model = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    capacity_model.fit(X, df["capacity"])
    soh_model.fit(X, df["SOH"])
    rul_model.fit(df[FEATURES + ["cycle"]], df["RUL"])
    valid = df["health"].notna()
    health_model.fit(X.loc[valid], df.loc[valid, "health"].astype(str))
    return capacity_model, soh_model, rul_model, health_model


def evaluate_models(df):
    rows = []
    for held_out in sorted(df["battery"].unique()):
        train = df[df["battery"] != held_out]
        test = df[df["battery"] == held_out]
        if train.empty or test.empty:
            continue
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2),
        }
        try:
            from xgboost import XGBRegressor
            models["XGBoost"] = XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                objective="reg:squarederror", random_state=42, verbosity=0
            )
        except Exception:
            pass

        for model_name, model in models.items():
            model.fit(train[FEATURES], train["capacity"])
            prediction = model.predict(test[FEATURES])
            rows.append({
                "Model": model_name,
                "Held-out battery": held_out,
                "MAE (Ah)": mean_absolute_error(test["capacity"], prediction),
                "RMSE (Ah)": np.sqrt(mean_squared_error(test["capacity"], prediction)),
            })
    return pd.DataFrame(rows)


def feature_importance(model):
    return pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_}).sort_values("Importance")


def make_synthetic_battery(name, real_training):
    """Generate a synthetic trajectory using feature-capacity relationships from real training data."""
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    relations = {}
    for feature in FEATURES:
        lr = LinearRegression().fit(real_training[["capacity"]], real_training[feature])
        residual = real_training[feature] - lr.predict(real_training[["capacity"]])
        relations[feature] = (lr, max(float(residual.std()), 1e-6))

    start_capacity = rng.uniform(1.85, 2.05)
    fade = rng.uniform(0.0015, 0.0028)
    acceleration = rng.uniform(0, 1e-5)
    capacities = []
    for cycle in range(1, 201):
        cap = start_capacity * (1 - fade * cycle - acceleration * cycle**2) + rng.normal(0, 0.008)
        if rng.random() < 0.04:
            cap += rng.uniform(0.04, 0.10)
        capacities.append(cap)
        if cap < 1.3:
            break

    synthetic = pd.DataFrame({
        "battery": name,
        "cycle": np.arange(1, len(capacities) + 1),
        "capacity": capacities,
    })
    for feature, (lr, residual_sd) in relations.items():
        synthetic[feature] = lr.predict(synthetic[["capacity"]]) + rng.normal(0, residual_sd, len(synthetic))
    return synthetic


# ---------- Header / sidebar ----------
st.markdown("## 🔋 BATTERY INTELLIGENCE")
st.markdown("<p class='small-muted'>AI-powered battery health monitoring · Capacity · SOH · RUL · Predictive analytics</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("# 🔋 Battery Intelligence")
    st.caption("DATA & NAVIGATION")
    uploaded_files = st.file_uploader(
        "Upload NASA battery .mat files",
        type=["mat"],
        accept_multiple_files=True,
        help="Upload B0005.mat, B0006.mat, B0007.mat and B0018.mat. The filename is used as the battery identifier.",
    )
    st.divider()
    page = st.radio(
        "DASHBOARD",
        ["Overview", "Battery Explorer", "Battery Analysis", "Prediction Lab", "Model Performance", "Synthetic Data", "Real vs Synthetic"],
        index=0,
    )
    st.divider()
    st.caption("Model targets follow the notebook's definitions:")
    st.caption("EOL ≤ 1.4 Ah · Degraded 1.4–1.7 Ah · Healthy > 1.7 Ah")

if not uploaded_files:
    st.info("Upload one or more NASA-style battery `.mat` files in the sidebar to activate the dashboard.")
    st.markdown("### Getting started")
    st.markdown("""
    1. Download the four battery data files used by your notebook: `B0005.mat`, `B0006.mat`, `B0007.mat`, `B0018.mat`.
    2. Upload them using the sidebar.
    3. Select a dashboard page.
    """)
    st.warning("The notebook expects these files at `/content/B0005.mat` etc. They were not included in the uploaded notebook, so the dashboard asks you to upload them.")
    st.stop()

frames, errors = [], []
for uploaded in uploaded_files:
    name = Path(uploaded.name).stem
    try:
        frames.append(load_battery_mat(uploaded.getvalue(), name))
    except Exception as exc:
        errors.append(f"{uploaded.name}: {exc}")

if errors:
    with st.expander(f"{len(errors)} file(s) could not be loaded"):
        for error in errors:
            st.error(error)

if not frames:
    st.error("No valid battery data could be loaded. Check that these are NASA battery .mat files.")
    st.stop()

raw_df = pd.concat(frames, ignore_index=True)
df = cached_targets(raw_df)
if len(df) < 10:
    st.error("Not enough discharge-cycle data was loaded to train the models.")
    st.stop()

# Fit shared models once per app run
with st.spinner("Preparing battery models and analytics..."):
    capacity_model, soh_model, rul_model, health_model = train_prediction_models(df)

batteries = sorted(df["battery"].unique())
health_counts = df.groupby("battery")["health"].apply(lambda x: x.value_counts()).unstack(fill_value=0)
overall_health = df["health"].value_counts()

# ---------- Pages ----------
if page == "Overview":
    st.markdown("### Fleet overview")
    c1, c2, c3, c4 = st.columns(4)
    latest = df.sort_values("cycle").groupby("battery").tail(1)
    c1.metric("Batteries loaded", f"{len(batteries)}")
    c2.metric("Total discharge cycles", f"{len(df):,}")
    c3.metric("Average latest SOH", f"{latest['SOH'].mean():.1f}%")
    c4.metric("Average latest capacity", f"{latest['capacity'].mean():.3f} Ah")

    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("#### Capacity degradation")
        fig = px.line(df, x="cycle", y="capacity", color="battery", markers=False,
                      color_discrete_sequence=BATTERY_COLORS,
                      labels={"cycle": "Discharge cycle", "capacity": "Capacity (Ah)", "battery": "Battery"})
        fig.add_hline(y=EOL_CAPACITY, line_dash="dash", line_color="#fb7185",
                      annotation_text="EOL threshold · 1.4 Ah")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Latest health distribution")
        latest["health"] = latest["health"].fillna("Unknown")
        counts = latest["health"].value_counts().rename_axis("Health").reset_index(name="Batteries")
        fig = px.pie(counts, names="Health", values="Batteries", hole=.62,
                     color="Health", color_discrete_map={
                         "Healthy": "#34d399", "Degraded": "#fbbf24",
                         "End-of-life": "#fb7185", "Unknown": "#94a3b8"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Battery fleet snapshot")
    display = latest[["battery", "cycle", "capacity", "SOH", "RUL", "health"]].copy()
    display.columns = ["Battery", "Latest cycle", "Capacity (Ah)", "SOH (%)", "Estimated RUL (cycles)", "Health"]
    st.dataframe(display.round(2), use_container_width=True, hide_index=True)
    st.caption("RUL shown here is the notebook-derived historical target at the latest observed cycle, not a live field measurement.")

elif page == "Battery Explorer":
    st.markdown("### 🔎 Battery Explorer")
    st.caption("Select any real NASA battery or generated synthetic battery and inspect its cycle-by-cycle condition.")

    source = st.radio("Dataset source", ["Real NASA", "Synthetic"], horizontal=True, key="explorer_source")
    if source == "Real NASA":
        explorer_df = df.copy()
        available_batteries = sorted(explorer_df["battery"].unique())
    else:
        if "explorer_synthetic_df" not in st.session_state:
            st.info("No synthetic explorer batteries have been generated in this session yet.")
        n_explorer = st.slider("Number of synthetic batteries to generate", 5, 50, 20, 5, key="explorer_n_synth")
        if st.button("Generate synthetic batteries for Explorer", type="primary", key="explorer_generate"):
            with st.spinner("Generating synthetic battery trajectories..."):
                synth_raw = pd.concat(
                    [make_synthetic_battery(f"SYN{i:02d}", df) for i in range(1, n_explorer + 1)],
                    ignore_index=True,
                )
                st.session_state["explorer_synthetic_df"] = add_targets(synth_raw)
        explorer_df = st.session_state.get("explorer_synthetic_df")
        if explorer_df is None:
            st.stop()
        available_batteries = sorted(explorer_df["battery"].unique())

    selected = st.selectbox("Select battery", available_batteries, key="explorer_battery")
    bdf = explorer_df[explorer_df["battery"] == selected].sort_values("cycle").copy()
    latest_row = bdf.iloc[-1]
    first_capacity = float(bdf["capacity"].iloc[0])
    latest_capacity = float(latest_row["capacity"])
    capacity_loss = max(0.0, (first_capacity - latest_capacity) / first_capacity * 100.0) if first_capacity else 0.0

    st.markdown(f"#### {selected} · {'Real NASA measurement' if source == 'Real NASA' else 'Generated synthetic trajectory'}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Latest capacity", f"{latest_capacity:.3f} Ah")
    m2.metric("Latest SOH", f"{latest_row['SOH']:.1f}%")
    m3.metric("RUL target", f"{int(latest_row['RUL'])} cycles")
    m4.metric("Health class", str(latest_row["health"]))
    m5.metric("Capacity loss", f"{capacity_loss:.1f}%")
    st.caption(f"Recorded discharge cycles: {len(bdf)} · First capacity: {first_capacity:.3f} Ah · Latest recorded cycle: {int(latest_row['cycle'])}")

    tab_a, tab_b, tab_c, tab_d = st.tabs(["Health history", "Operating parameters", "Cycle records", "Battery summary"])
    with tab_a:
        left, right = st.columns(2)
        with left:
            fig = px.line(bdf, x="cycle", y="capacity", markers=True, title="Capacity degradation", labels={"cycle":"Discharge cycle", "capacity":"Capacity (Ah)"})
            fig.add_hline(y=EOL_CAPACITY, line_dash="dash", line_color="#fb7185", annotation_text="EOL threshold · 1.4 Ah")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.line(bdf, x="cycle", y="SOH", markers=True, title="State of Health", labels={"cycle":"Discharge cycle", "SOH":"SOH (%)"})
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        fig = px.scatter(bdf, x="cycle", y="health", color="health", title="Health classification by cycle", color_discrete_map={"Healthy":"#34d399", "Degraded":"#fbbf24", "End-of-life":"#fb7185"})
        fig.update_layout(template="plotly_dark", xaxis_title="Discharge cycle", yaxis_title="Health class")
        st.plotly_chart(fig, use_container_width=True)
    with tab_b:
        feature = st.selectbox("Operating parameter", FEATURES, format_func=lambda x: x.replace("_", " ").title(), key="explorer_feature")
        fig = px.line(bdf, x="cycle", y=feature, markers=True, title=f"{feature.replace('_',' ').title()} over cycles")
        fig.update_layout(template="plotly_dark", xaxis_title="Discharge cycle")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(bdf[["cycle"] + FEATURES].describe().T.round(3), use_container_width=True)
    with tab_c:
        st.dataframe(bdf.round(4), use_container_width=True, hide_index=True)
        st.download_button("Download selected battery CSV", bdf.to_csv(index=False).encode("utf-8"), file_name=f"{selected}_battery_history.csv", mime="text/csv")
    with tab_d:
        summary = pd.DataFrame({"Metric":["Dataset source", "Battery ID", "Recorded cycles", "Initial capacity (Ah)", "Latest capacity (Ah)", "Latest SOH (%)", "Capacity loss (%)", "Latest health class", "Latest RUL target (cycles)"], "Value":[source, selected, len(bdf), round(first_capacity,4), round(latest_capacity,4), round(float(latest_row['SOH']),2), round(capacity_loss,2), str(latest_row['health']), int(latest_row['RUL'])]})
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.download_button("Download battery summary", summary.to_csv(index=False).encode("utf-8"), file_name=f"{selected}_summary.csv", mime="text/csv")

    st.warning("RUL is a dataset-derived target based on the dashboard's 1.4 Ah threshold. If the battery never crosses that threshold during the recorded data, the displayed RUL is not a verified future-life prediction. Synthetic trajectories are generated data, not laboratory measurements.")

elif page == "Battery Analysis":
    st.markdown("### Individual battery analysis")
    selected = st.selectbox("Select battery", batteries)
    bdf = df[df["battery"] == selected].sort_values("cycle")
    latest_row = bdf.iloc[-1]
    a, b, c, d = st.columns(4)
    a.metric("Capacity", f"{latest_row['capacity']:.3f} Ah")
    b.metric("SOH", f"{latest_row['SOH']:.1f}%")
    c.metric("RUL target", f"{int(latest_row['RUL'])} cycles")
    d.metric("Health class", str(latest_row["health"]))

    tab1, tab2, tab3 = st.tabs(["Capacity & SOH", "Operating features", "Raw cycle data"])
    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bdf["cycle"], y=bdf["capacity"], name="Capacity (Ah)", line=dict(color="#38bdf8", width=3)))
        fig.add_hline(y=EOL_CAPACITY, line_dash="dash", line_color="#fb7185", annotation_text="EOL · 1.4 Ah")
        fig.update_layout(template="plotly_dark", title="Capacity fade", xaxis_title="Cycle", yaxis_title="Capacity (Ah)")
        st.plotly_chart(fig, use_container_width=True)
        fig = px.line(bdf, x="cycle", y="SOH", title="State of Health over cycles",
                      labels={"cycle": "Cycle", "SOH": "SOH (%)"})
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        feature = st.selectbox("Feature to inspect", FEATURES)
        fig = px.line(bdf, x="cycle", y=feature, title=f"{feature.replace('_',' ').title()} over cycles")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(bdf[["cycle"] + FEATURES].describe().T.round(3), use_container_width=True)
    with tab3:
        st.dataframe(bdf, use_container_width=True, hide_index=True)
        st.download_button("Download this battery's processed CSV",
                           bdf.to_csv(index=False).encode("utf-8"),
                           file_name=f"{selected}_processed.csv", mime="text/csv")

elif page == "Prediction Lab":
    st.markdown("### Battery prediction lab")
    st.markdown("Enter one cycle's measured features. The models are trained on all currently uploaded batteries.")
    with st.form("prediction_form"):
        selected_battery = st.selectbox("Reference battery (used to normalize SOH)", batteries)
        cycle = st.number_input("Current discharge cycle", min_value=1, value=int(df["cycle"].max()), step=1)
        col1, col2, col3 = st.columns(3)
        with col1:
            discharge_time = st.number_input("Discharge time", min_value=0.0, value=float(df["discharge_time"].median()))
            mean_voltage = st.number_input("Mean voltage (V)", min_value=0.0, value=float(df["mean_voltage"].median()))
        with col2:
            min_voltage = st.number_input("Minimum voltage (V)", min_value=0.0, value=float(df["min_voltage"].median()))
            max_temp = st.number_input("Maximum temperature (°C)", value=float(df["max_temp"].median()))
        with col3:
            mean_temp = st.number_input("Mean temperature (°C)", value=float(df["mean_temp"].median()))
        submitted = st.form_submit_button("Predict battery condition", type="primary", use_container_width=True)

    if submitted:
        x = pd.DataFrame([{
            "discharge_time": discharge_time, "mean_voltage": mean_voltage,
            "min_voltage": min_voltage, "max_temp": max_temp, "mean_temp": mean_temp
        }], columns=FEATURES)
        predicted_capacity = float(capacity_model.predict(x)[0])
        first_capacity = float(df[df["battery"] == selected_battery].sort_values("cycle")["capacity"].iloc[0])
        predicted_soh = float(predicted_capacity / first_capacity * 100)
        predicted_rul = max(0, float(rul_model.predict(x.assign(cycle=cycle))[0]))
        predicted_health = str(health_model.predict(x)[0])
        st.markdown("#### Prediction results")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Predicted capacity", f"{predicted_capacity:.3f} Ah")
        p2.metric("Predicted SOH", f"{predicted_soh:.1f}%")
        p3.metric("Predicted RUL", f"{predicted_rul:.0f} cycles")
        p4.metric("Health classification", predicted_health)
        st.progress(min(max(predicted_soh / 100, 0.0), 1.0), text="Predicted SOH relative to reference battery's initial capacity")
        st.caption("These are model estimates based on the uploaded historical dataset. Validate on independent batteries before using for operational or safety decisions.")

elif page == "Model Performance":
    st.markdown("### Model performance")
    st.caption("Evaluation follows the notebook's leave-one-battery-out approach: train on all but one battery, test on the held-out battery.")
    with st.spinner("Evaluating models across held-out batteries..."):
        results = evaluate_models(df)
    if results.empty:
        st.warning("At least two distinct batteries are needed for leave-one-battery-out evaluation.")
    else:
        agg = results.groupby("Model", as_index=False)[["MAE (Ah)", "RMSE (Ah)"]].mean()
        x, y = st.columns(2)
        with x:
            fig = px.bar(agg, x="Model", y="MAE (Ah)", color="Model", title="Mean absolute error (lower is better)")
            fig.update_layout(template="plotly_dark", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with y:
            fig = px.bar(agg, x="Model", y="RMSE (Ah)", color="Model", title="Root mean squared error (lower is better)")
            fig.update_layout(template="plotly_dark", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Held-out battery results")
        st.dataframe(results.round(4), use_container_width=True, hide_index=True)
        st.markdown("#### Random Forest feature importance")
        fig = px.bar(feature_importance(capacity_model), x="Importance", y="Feature", orientation="h",
                     title="Feature importance for capacity model")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

elif page == "Synthetic Data":
    st.markdown("### Synthetic battery data")
    st.caption("Generate synthetic battery trajectories using feature-to-capacity relationships learned from the uploaded real data.")
    n_synthetic = st.slider("Number of synthetic batteries", min_value=5, max_value=50, value=30, step=5)
    if st.button("Generate synthetic dataset", type="primary"):
        with st.spinner("Generating synthetic battery cycles..."):
            generated = pd.concat(
                [make_synthetic_battery(f"S{i:02d}", df) for i in range(n_synthetic)],
                ignore_index=True,
            )
            generated = add_targets(generated)
            st.session_state["synthetic_df"] = generated

    if "synthetic_df" in st.session_state:
        synthetic = st.session_state["synthetic_df"]
        fig = go.Figure()
        for battery, group in synthetic.groupby("battery"):
            fig.add_trace(go.Scatter(x=group["cycle"], y=group["capacity"], mode="lines",
                                     line=dict(color="#64748b", width=1), opacity=.35,
                                     showlegend=False, hovertemplate=f"{battery}<br>Cycle %{{x}}<br>%{{y:.3f}} Ah"))
        for battery, group in df.groupby("battery"):
            fig.add_trace(go.Scatter(x=group["cycle"], y=group["capacity"], mode="lines",
                                     name=battery, line=dict(width=3)))
        fig.update_layout(template="plotly_dark", title="Synthetic (muted) vs real (colored) capacity trajectories",
                          xaxis_title="Cycle", yaxis_title="Capacity (Ah)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Training data strategy comparison")
        held_out_battery = st.selectbox("Real battery to hold out", batteries, key="synthetic_holdout")
        real_train = df[df["battery"] != held_out_battery]
        real_test = df[df["battery"] == held_out_battery]
        synthetic_raw = synthetic[["battery", "cycle", "capacity"] + FEATURES].copy()
        setups = {
            "Real only": real_train,
            "Synthetic only": synthetic_raw,
            "Real + synthetic": pd.concat([real_train, synthetic_raw], ignore_index=True),
        }
        comparison_rows = []
        for setup_name, training_data in setups.items():
            model = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
            model.fit(training_data[FEATURES], training_data["capacity"])
            pred = model.predict(real_test[FEATURES])
            comparison_rows.append({
                "Training strategy": setup_name,
                "Held-out battery": held_out_battery,
                "MAE (Ah)": mean_absolute_error(real_test["capacity"], pred),
                "RMSE (Ah)": np.sqrt(mean_squared_error(real_test["capacity"], pred)),
            })
        comparison = pd.DataFrame(comparison_rows)
        fig = px.bar(comparison, x="Training strategy", y="MAE (Ah)",
                     title=f"Capacity prediction on held-out {held_out_battery}")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(comparison.round(4), use_container_width=True, hide_index=True)
        st.download_button("Download synthetic dataset CSV",
                           synthetic.to_csv(index=False).encode("utf-8"),
                           file_name="synthetic_battery_data.csv", mime="text/csv")


elif page == "Real vs Synthetic":
    st.markdown("### Real vs synthetic battery comparison")
    st.caption("Compare generated trajectories with a real NASA battery held out from synthetic-data generation and model training.")
    st.info("Validation design: one real battery is held out. Synthetic data is generated using only the other real batteries. All training strategies are evaluated on the same held-out real battery.")

    c1, c2 = st.columns(2)
    with c1:
        held_out = st.selectbox("Real battery reserved for testing", batteries, key="comparison_holdout")
    with c2:
        n_synth = st.slider("Synthetic batteries to generate", 5, 50, 20, 5, key="comparison_count")

    real_train = df[df["battery"] != held_out].copy()
    real_test = df[df["battery"] == held_out].copy()
    cache_key = f"{held_out}_{n_synth}"
    if st.button("Build comparison", type="primary", use_container_width=True) or st.session_state.get("comparison_key") != cache_key:
        with st.spinner("Generating synthetic batteries from training batteries only..."):
            synth_raw = pd.concat([make_synthetic_battery(f"SYN{i:02d}", real_train) for i in range(1, n_synth + 1)], ignore_index=True)
            st.session_state["comparison_synthetic"] = add_targets(synth_raw)
            st.session_state["comparison_key"] = cache_key

    synthetic = st.session_state.get("comparison_synthetic")
    if synthetic is not None and st.session_state.get("comparison_key") == cache_key:
        a, b, c, d = st.columns(4)
        a.metric("Real training batteries", real_train["battery"].nunique())
        b.metric("Synthetic batteries", synthetic["battery"].nunique())
        c.metric("Synthetic cycles", f"{len(synthetic):,}")
        d.metric("Held-out real battery", held_out)

        st.markdown("#### Capacity degradation trajectories")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=real_test["cycle"], y=real_test["capacity"], mode="lines+markers", name=f"Real test · {held_out}", line=dict(color="#38bdf8", width=3)))
        for name, group in synthetic.groupby("battery"):
            fig.add_trace(go.Scatter(x=group["cycle"], y=group["capacity"], mode="lines", name=name, line=dict(color="#a78bfa", width=1), opacity=.25, showlegend=False))
        fig.add_hline(y=EOL_CAPACITY, line_dash="dash", line_color="#fb7185", annotation_text="EOL threshold · 1.4 Ah")
        fig.update_layout(template="plotly_dark", xaxis_title="Discharge cycle", yaxis_title="Capacity (Ah)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Capacity and SOH distributions")
        left, right = st.columns(2)
        for container, metric, title in [(left, "capacity", "Capacity distribution"), (right, "SOH", "SOH distribution")]:
            with container:
                dist = pd.concat([real_train[[metric]].assign(Dataset="Real training"), synthetic[[metric]].assign(Dataset="Synthetic"), real_test[[metric]].assign(Dataset="Held-out real test")], ignore_index=True)
                fig = px.histogram(dist, x=metric, color="Dataset", barmode="overlay", histnorm="probability density", opacity=.55, title=title, color_discrete_map={"Real training":"#38bdf8", "Synthetic":"#a78bfa", "Held-out real test":"#34d399"})
                fig.update_layout(template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Operating-feature comparison")
        feature = st.selectbox("Select operating feature", FEATURES, format_func=lambda x: x.replace("_", " ").title(), key="comparison_feature")
        dist = pd.concat([real_train[[feature]].assign(Dataset="Real training"), synthetic[[feature]].assign(Dataset="Synthetic"), real_test[[feature]].assign(Dataset="Held-out real test")], ignore_index=True)
        fig = px.histogram(dist, x=feature, color="Dataset", barmode="overlay", histnorm="probability density", opacity=.55, title=f"{feature.replace('_',' ').title()} distribution", color_discrete_map={"Real training":"#38bdf8", "Synthetic":"#a78bfa", "Held-out real test":"#34d399"})
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Does synthetic data improve prediction?")
        st.caption("A Random Forest is trained three ways and tested against the same held-out real battery. Lower MAE and RMSE are better. Repeat with each battery before drawing a general conclusion.")
        synth_train = synthetic[["battery", "cycle", "capacity"] + FEATURES].copy()
        strategies = {"Real only": real_train, "Synthetic only": synth_train, "Real + synthetic": pd.concat([real_train, synth_train], ignore_index=True)}
        rows=[]
        for label, train_data in strategies.items():
            model=RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
            model.fit(train_data[FEATURES], train_data["capacity"])
            pred=model.predict(real_test[FEATURES])
            rows.append({"Training strategy":label, "Test battery":held_out, "MAE (Ah)":mean_absolute_error(real_test["capacity"],pred), "RMSE (Ah)":np.sqrt(mean_squared_error(real_test["capacity"],pred))})
        results=pd.DataFrame(rows)
        x,y=st.columns(2)
        with x:
            fig=px.bar(results,x="Training strategy",y="MAE (Ah)",color="Training strategy",title="MAE on held-out real battery")
            fig.update_layout(template="plotly_dark",showlegend=False); st.plotly_chart(fig,use_container_width=True)
        with y:
            fig=px.bar(results,x="Training strategy",y="RMSE (Ah)",color="Training strategy",title="RMSE on held-out real battery")
            fig.update_layout(template="plotly_dark",showlegend=False); st.plotly_chart(fig,use_container_width=True)
        st.dataframe(results.round(4), use_container_width=True, hide_index=True)
        x,y=st.columns(2)
        with x:
            st.download_button("Download synthetic comparison data",synthetic.to_csv(index=False).encode(),file_name=f"synthetic_for_{held_out}.csv",mime="text/csv")
        with y:
            st.download_button("Download held-out real data",real_test.to_csv(index=False).encode(),file_name=f"{held_out}_held_out.csv",mime="text/csv")
        st.warning("Synthetic measurements are generated data, not new laboratory observations. Visual similarity does not prove physical validity. Repeat the held-out test across all batteries and validate against independent experimental cells before making performance claims.")

st.divider()
st.markdown("<p class='small-muted'>Battery Intelligence · Research prototype · Predictions are estimates, not certified battery safety diagnostics.</p>", unsafe_allow_html=True)
