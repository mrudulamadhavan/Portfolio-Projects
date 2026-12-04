"""Aerofit treadmill customer profiling: matcher, profile explorer, probability tables."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Aerofit Treadmill Profiling", page_icon="🏃", layout="wide")

PRICE = {"KP281": 1500, "KP481": 1750, "KP781": 2500}
COLORS = alt.Scale(domain=list(PRICE), range=["#2563eb", "#f59e0b", "#dc2626"])
NUM = ["Age", "Education", "Usage", "Fitness", "Income", "Miles"]
CAT = ["Gender", "MaritalStatus"]


@st.cache_data
def load():
    df = pd.read_csv(Path(__file__).parent / "data" / "aerofit_treadmill.txt")
    df["AgeGroup"] = pd.cut(df.Age, [17, 24, 29, 34, 50], labels=["18-24", "25-29", "30-34", "35-50"]).astype(str)
    df["IncomeBand"] = pd.cut(df.Income, [0, 40000, 55000, 70000, 200000],
                              labels=["<$40K", "$40-55K", "$55-70K", ">$70K"]).astype(str)
    return df


@st.cache_resource
def train(df):
    X, y = df[NUM + CAT], df["Product"]
    pre = ColumnTransformer([("n", StandardScaler(), NUM), ("c", OneHotEncoder(drop="if_binary"), CAT)])
    pipe = make_pipeline(pre, LogisticRegression(max_iter=2000))
    cv = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    return pipe.fit(X, y), cv.mean(), y.value_counts(normalize=True).max()


df = load()
model, cv_acc, baseline = train(df)

st.title("🏃 Aerofit Treadmill Customer Profiling")
st.caption("180 customers who bought a KP281 ($1,500), KP481 ($1,750) or KP781 ($2,500) treadmill.")

tab1, tab2, tab3 = st.tabs(["🎯 Treadmill matcher", "👥 Customer profiles", "🎲 Probability tables"])

# ---------------- Matcher ----------------
with tab1:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Customer profile")
        c1, c2 = st.columns(2)
        age = c1.slider("Age", 18, 50, 28)
        edu = c2.slider("Education (years)", 12, 21, 16)
        gender = c1.radio("Gender", ["Male", "Female"], horizontal=True)
        marital = c2.radio("Marital status", ["Partnered", "Single"], horizontal=True)
        income = c1.slider("Annual income ($)", 25000, 110000, 50000, 1000)
        miles = c2.slider("Expected miles / week", 20, 360, 85, 5)
        usage = c1.slider("Planned uses / week", 1, 7, 3)
        fitness = c2.slider("Self-rated fitness (1-5)", 1, 5, 3)

    row = pd.DataFrame([[age, edu, usage, fitness, income, miles, gender, marital]], columns=NUM + CAT)
    proba = pd.Series(model.predict_proba(row)[0], index=model.classes_)
    probs = proba.rename("probability").reset_index().rename(columns={"index": "Product"})
    best = proba.idxmax()

    with right:
        st.subheader("Predicted choice")
        st.metric("Most likely product", f"{best}  ({proba[best]:.0%})")
        ch = (
            alt.Chart(probs).mark_bar()
            .encode(
                x=alt.X("probability:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Probability"),
                y=alt.Y("Product:N", title=None),
                color=alt.Color("Product:N", scale=COLORS, legend=None),
                tooltip=["Product", alt.Tooltip("probability:Q", format=".0%")],
            ).properties(height=150)
        )
        st.altair_chart(ch, width="stretch")
        if best == "KP781":
            st.success("This profile looks like an **advanced-treadmill (KP781)** buyer: high income, heavy planned use, strong fitness.")
        elif proba["KP781"] < 0.15:
            gap = abs(proba["KP281"] - proba["KP481"])
            st.info(
                f"Clearly **not** a KP781 profile. Between KP281 and KP481 the data can barely separate buyers "
                f"(gap here: {gap:.0%}), so price and feature fit should decide."
            )
        else:
            st.info("A mixed profile: KP781 is plausible but not dominant.")

    out = [c for c, lo, hi in [("Age", 18, 50), ("Education", 12, 21), ("Income", 29562, 104581), ("Miles", 21, 360)]
           if not (lo <= row[c].iloc[0] <= hi)]
    if out:
        st.warning("Outside the range seen in the data: " + ", ".join(out))

    st.markdown("**How this profile compares with average buyers of each model**")
    prof = df.groupby("Product")[["Age", "Education", "Usage", "Fitness", "Income", "Miles"]].mean().round(1)
    prof.loc["▶ This customer"] = [age, edu, usage, fitness, income, miles]
    st.dataframe(prof.style.format({"Income": "${:,.0f}", "Age": "{:.0f}", "Education": "{:.1f}", "Usage": "{:.1f}",
                                    "Fitness": "{:.1f}", "Miles": "{:.0f}"}), width="stretch")
    st.caption(
        f"Multinomial logistic regression, 5-fold CV accuracy **{cv_acc:.0%}** vs {baseline:.0%} for always guessing KP281. "
        "Nearly all the gain comes from spotting KP781 buyers."
    )

# ---------------- Profiles ----------------
with tab2:
    st.subheader("Who buys which model?")
    k = st.columns(3)
    for col, (p, g) in zip(k, df.groupby("Product")):
        col.metric(f"{p} · ${PRICE[p]:,}", f"{len(g)} buyers ({len(g)/len(df):.0%})")
        col.caption(f"{len(g)*PRICE[p]/sum(df.Product.map(PRICE)):.0%} of revenue")
    var = st.selectbox("Compare a numeric variable across products", NUM, index=4)
    box = (
        alt.Chart(df).mark_boxplot(extent="min-max", size=60)
        .encode(x=alt.X("Product:N", title=None), y=alt.Y(f"{var}:Q"), color=alt.Color("Product:N", scale=COLORS, legend=None))
        .properties(height=340)
    )
    st.altair_chart(box, width="stretch")
    st.markdown("**Correlation between numeric variables**")
    corr = df[NUM].corr().round(2).reset_index().melt("index")
    heat = alt.Chart(corr).mark_rect().encode(
        x=alt.X("variable:N", title=None), y=alt.Y("index:N", title=None),
        color=alt.Color("value:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]), title="r"),
        tooltip=["index", "variable", "value"]).properties(height=300)
    txt = heat.mark_text(fontSize=12).encode(text=alt.Text("value:Q", format=".2f"), color=alt.value("black"))
    st.altair_chart(heat + txt, width="stretch")

# ---------------- Probability tables ----------------
with tab3:
    st.subheader("Contingency tables and probabilities")
    by = st.selectbox("Cross Product with", ["Gender", "MaritalStatus", "Fitness", "Usage", "AgeGroup", "IncomeBand"])
    ct = pd.crosstab(df[by], df["Product"])
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Counts** (with marginals)")
    c1.dataframe(pd.crosstab(df[by], df["Product"], margins=True, margins_name="Total"), width="stretch")
    c2.markdown(f"**P(Product | {by})**: how each segment splits")
    c2.dataframe(ct.div(ct.sum(axis=1), axis=0).style.format("{:.0%}").background_gradient(cmap="Blues", axis=None), width="stretch")
    c3.markdown(f"**P({by} | Product)**: who buys each model")
    c3.dataframe(ct.div(ct.sum(axis=0), axis=1).style.format("{:.0%}").background_gradient(cmap="Oranges", axis=None), width="stretch")
    st.caption(
        "Read the middle table as the buying rate within a segment. For example, compare the KP781 column across "
        "genders: that gap is real, while the gap across marital status is not."
    )

with st.expander("About the data and model"):
    st.markdown(
        """
- Data covers customers who **already bought** a treadmill, so the matcher predicts *which model a buyer chose*,
  not whether someone will buy.
- 180 rows is small: cross-validated accuracy varies by about ±8 points between folds.
- Usage and fitness are self-reported plans and ratings, not measured behaviour.
        """
    )
