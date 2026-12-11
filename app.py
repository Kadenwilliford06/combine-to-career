"""Combine to Career - Streamlit demo.
Run with:  streamlit run app.py
Loads model.pkl written by the last cell of finalcode_chillers2.ipynb.
"""
import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Combine to Career", page_icon="🏈")


@st.cache_resource
def load():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


saved = load()
model = saved["model"]              # LogisticRegression trained on x_train
fill_values = saved["fill_values"]  # training medians (pd.Series indexed by num_cols)
scaler = saved["scaler"]            # StandardScaler fit on the 15 numeric columns
encoder = saved["encoder"]          # OneHotEncoder fit on combine_position
num_cols = saved["num_cols"]
positions = saved["positions"]

LABELS = {
    "combine_height": ("Height (in)", 0.125), "combine_weight": ("Weight (lb)", 1.0),
    "hand_size": ("Hand size (in)", 0.125), "arm_length": ("Arm length (in)", 0.125),
    "wing_span": ("Wingspan (in)", 0.125), "ten_yd_split": ("10-yd split (s)", 0.01),
    "forty": ("40-yd dash (s)", 0.01), "vertical": ("Vertical (in)", 0.5),
    "broad_jump": ("Broad jump (in)", 1.0), "three_cone": ("3-cone (s)", 0.01),
    "short_shuttle": ("Short shuttle (s)", 0.01), "bench_reps": ("Bench reps", 1.0),
    "ngs_athleticism_score": ("NGS athleticism score", 1.0),
    "ngs_college_production_score": ("NGS college production score", 1.0),
    "ngs_final_score": ("NGS final score", 1.0),
}


# Demo prospect loaded on startup. None = drill skipped (filled with the training median).
PRESET_POSITION = "WR"
PRESET = {
    "combine_height": 68, "combine_weight": 175, "hand_size": 10, "arm_length": 30,
    "wing_span": 68, "ten_yd_split": 1.6, "forty": 4.45, "vertical": 29, "broad_jump": 104,
    "three_cone": 7, "short_shuttle": 4.5, "bench_reps": None,
    "ngs_athleticism_score": 85, "ngs_college_production_score": 74, "ngs_final_score": 80,
}


def preprocess(position, numeric):
    """Same steps as the notebook: median fill -> StandardScaler -> one-hot position."""
    num = pd.DataFrame([numeric], columns=num_cols).astype(float).fillna(fill_values)
    scaled = scaler.transform(num)
    pos = encoder.transform(pd.DataFrame({"combine_position": [position]})).toarray()
    return np.concatenate([scaled, pos], axis=1)


st.title("Combine to Career")
st.write(f"Enter a prospect's combine results to estimate the chance he makes "
         f"**{saved['start_cutoff']}+ NFL starts in his first 2 seasons**. "
         "Uses only information available at the combine (no draft pick).")

with st.sidebar:
    st.header("Prospect")
    position = st.selectbox("Position group", positions,
                            index=positions.index(PRESET_POSITION))

numeric = {}
cols = st.columns(3)
for i, feat in enumerate(num_cols):
    label, step = LABELS.get(feat, (feat, 1.0))
    with cols[i % 3]:
        preset = PRESET.get(feat, fill_values[feat])
        skipped = st.checkbox(f"{label} skipped", value=preset is None, key=f"skip_{feat}")
        start = fill_values[feat] if preset is None else preset
        value = st.number_input(label, value=float(round(start, 2)),
                                step=step, disabled=skipped, key=f"val_{feat}")
        numeric[feat] = np.nan if skipped else value

x = preprocess(position, numeric)
prob = model.predict_proba(x)[0, 1]

st.divider()
st.metric("Estimated probability of success", f"{prob:.0%}")
st.progress(float(prob))
if prob >= 0.5:
    st.success("Model prediction: **likely early starter**")
else:
    st.warning("Model prediction: **unlikely to reach the starts cutoff**")

with st.expander("How the inputs are processed"):
    names = num_cols + list(encoder.get_feature_names_out(["combine_position"]))
    st.write("1. Missing drills are filled with the training median. "
             "2. Numbers are standardized (z-scores). 3. Position is one-hot encoded.")
    st.dataframe(pd.DataFrame({"feature": names, "processed value": x[0].round(2)}),
                 hide_index=True)
    contrib = x[0] * model.coef_[0]
    top = pd.Series(contrib, index=names).sort_values(key=abs, ascending=False).head(6)
    st.write("Biggest pushes on this prediction (coefficient × value):")
    st.bar_chart(top)
