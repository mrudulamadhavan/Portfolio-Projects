"""Jamboree Admission Predictor: linear regression on 500 applicants."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["GRE Score", "TOEFL Score", "University Rating", "LOR", "CGPA", "Research"]  # SOP dropped (p > 0.05)

st.set_page_config(page_title="Jamboree Admission Predictor", page_icon="🎓", layout="centered")


@st.cache_resource
def train():
    df = pd.read_csv(Path(__file__).parent / "data" / "Jamboree_Admission.csv")
    df.columns = df.columns.str.strip()
    X, y = df[FEATURES], df["Chance of Admit"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    model = LinearRegression().fit(scaler.transform(X_tr), y_tr)
    pred = model.predict(scaler.transform(X_te))
    stats = {"r2": r2_score(y_te, pred), "mae": mean_absolute_error(y_te, pred)}
    return model, scaler, stats, X


model, scaler, stats, X_all = train()
lo, hi = X_all.min(), X_all.max()

st.title("🎓 Graduate Admission Predictor")
st.caption(
    "Estimates the chance of admission from an Indian applicant's profile, "
    "using a linear regression trained on 500 Jamboree applicants."
)

with st.form("profile"):
    c1, c2 = st.columns(2)
    gre = c1.slider("GRE Score (out of 340)", 260, 340, 316)
    toefl = c2.slider("TOEFL Score (out of 120)", 80, 120, 107)
    cgpa = c1.slider("Undergraduate CGPA (out of 10)", 6.0, 10.0, 8.6, 0.01)
    uni = c2.slider("University Rating (1 to 5)", 1, 5, 3)
    lor = c1.slider("Letter of Recommendation strength (1 to 5)", 1.0, 5.0, 3.5, 0.5)
    research = c2.checkbox("Has research experience", value=True)
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

row = pd.DataFrame(
    [[gre, toefl, uni, lor, cgpa, int(research)]], columns=FEATURES
)
z = scaler.transform(row)
raw = float(model.predict(z)[0])
prob = float(np.clip(raw, 0.0, 1.0))

st.divider()
st.metric("Estimated chance of admission", f"{prob:.0%}")
st.progress(prob)

if raw < 0 or raw > 1:
    st.warning("The linear model predicted outside 0 to 100%, so the result is capped.")

out_of_range = [
    f for f in FEATURES if row[f].iloc[0] < lo[f] or row[f].iloc[0] > hi[f]
]
if out_of_range:
    st.warning(
        "These inputs are outside the range the model was trained on, so the estimate "
        "is an extrapolation: " + ", ".join(out_of_range) + "."
    )

st.subheader("What is driving this estimate?")
st.caption("Each bar shows how far a feature moves the prediction from the average applicant (percentage points).")
contrib = pd.Series(model.coef_ * z[0], index=FEATURES) * 100
st.bar_chart(contrib.sort_values(), horizontal=True, y_label="Effect on chance (pp)")

with st.expander("About the model"):
    st.markdown(
        f"""
- **Test R²:** {stats['r2']:.3f}. **Mean absolute error:** {stats['mae']*100:.1f} percentage points (80/20 split, `random_state=42`).
- **CGPA does most of the work.** A CGPA-only model scores R² 0.806, so the other features add about 1.3 points.
- **SOP is excluded** because it was not statistically significant (p > 0.05).
- This is a statistical estimate from a small dataset, not a guarantee. Real admissions also depend on
  the specific university, program, and factors not in this data.
        """
    )
