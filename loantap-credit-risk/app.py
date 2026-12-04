"""LoanTap credit risk: underwriting tool, policy simulator, portfolio insights, data check."""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="LoanTap Credit Risk", page_icon="🏦", layout="wide")

MODEL = json.loads((ROOT / "model" / "model.json").read_text())
FEATS, MET = MODEL["features"], MODEL["metrics"]
GRADES = list("ABCDEFG")
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase", "small_business",
            "car", "medical", "moving", "vacation", "house", "wedding", "renewable_energy"]
NICE = {
    "grade": "LoanTap grade", "term_60": "60-month term", "int_rate": "Interest rate", "dti": "Debt-to-income",
    "annual_inc_log": "Annual income", "revol_util": "Revolving utilisation", "open_acc": "Open credit lines",
    "loan_amnt": "Loan amount", "home_RENT": "Renting", "home_OWN": "Owns home", "total_acc": "Total credit lines",
    "revol_bal_log": "Revolving balance", "pub_rec": "Derogatory record", "mort_acc": "Mortgage accounts",
    "credit_history_yrs": "Credit history length", "emp_length": "Employment length",
    "pub_rec_bankruptcies": "Bankruptcy on record", "ver_Verified": "Income verified",
    "ver_Source_Verified": "Income source verified", "initial_list_w": "Initial listing 'w'",
}


@st.cache_data
def holdout():
    return pd.read_csv(ROOT / "data" / "holdout.csv.gz")


@st.cache_data
def zip_stats():
    return pd.read_csv(ROOT / "data" / "zip_stats.csv", dtype={"zip": str})


H = holdout()
GRADE_RATE = H.groupby("grade").int_rate.mean().round(1).to_dict()
GRADE_DEFAULT = H.groupby("grade").y.mean().to_dict()


def build_row(a):
    """Mirror of features.engineer() for one applicant."""
    v = dict.fromkeys(FEATS, 0.0)
    v.update(
        loan_amnt=a["loan_amnt"], term_60=int(a["term"] == 60), int_rate=a["int_rate"], grade=GRADES.index(a["grade"]),
        emp_length=a["emp_length"], annual_inc_log=np.log1p(min(a["annual_inc"], MODEL["inc_cap"])),
        dti=min(max(a["dti"], 0), 60), credit_history_yrs=a["history"], open_acc=min(a["open_acc"], 40),
        total_acc=min(a["total_acc"], 80), pub_rec=int(a["pub_rec"]), pub_rec_bankruptcies=int(a["bankr"]),
        revol_bal_log=np.log1p(max(a["revol_bal"], 0)), revol_util=min(max(a["revol_util"], 0), 150),
        mort_acc=min(a["mort_acc"], 10), initial_list_w=int(a["list_w"]),
    )
    if a["home"] in ("RENT", "OWN", "OTHER"):
        v[f"home_{a['home']}"] = 1
    if a["verif"] != "Not Verified":
        v[f"ver_{a['verif'].replace(' ', '_')}"] = 1
    if f"purpose_{a['purpose']}" in v:
        v[f"purpose_{a['purpose']}"] = 1
    return np.array([v[f] for f in FEATS], dtype=float)


def predict(a):
    z = (build_row(a) - np.array(MODEL["mean"])) / np.array(MODEL["scale"])
    contrib = z * np.array(MODEL["coef"])
    logit = contrib.sum() + MODEL["intercept"]
    return 1 / (1 + np.exp(-logit)), pd.Series(contrib, index=FEATS)


# ---------------- Sidebar: economics ----------------
st.sidebar.header("Lending economics")
st.sidebar.caption("Illustrative assumptions: set your own.")
margin = st.sidebar.slider("Net margin on a repaid loan (% of principal)", 2, 20, 8) / 100
lgd = st.sidebar.slider("Loss on a defaulted loan (% of principal)", 20, 90, 55) / 100
BREAK_EVEN = margin / (margin + lgd)
st.sidebar.metric("Break-even default probability", f"{BREAK_EVEN:.1%}")
st.sidebar.caption("Approve when predicted default risk is below this: expected profit is then positive.")

st.title("🏦 LoanTap Credit Risk")
st.caption(f"Logistic regression on {MET['n_loans']:,} personal loans · {MET['charge_off_rate']:.0%} charged off")

t1, t2, t3, t4 = st.tabs(["🧾 Underwriting", "🎚️ Policy simulator", "📊 Portfolio insights", "⚠️ Data check: the zip-code trap"])

# ---------------- Underwriting ----------------
with t1:
    def sync_rate():
        st.session_state["int_rate"] = float(GRADE_RATE[st.session_state["grade"]])

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Loan**")
        amt = st.slider("Loan amount ($)", 500, 40000, 12000, 500)
        term = st.radio("Term (months)", [36, 60], horizontal=True)
        grade = st.selectbox("LoanTap grade", GRADES, index=1, key="grade", on_change=sync_rate)
        st.session_state.setdefault("int_rate", float(GRADE_RATE["B"]))
        rate = st.number_input("Interest rate (%)", 5.0, 31.0, key="int_rate", step=0.1)
        purpose = st.selectbox("Purpose", PURPOSES)
    with c2:
        st.markdown("**Borrower**")
        inc = st.number_input("Annual income ($)", 10000, 500000, 65000, 1000)
        dti = st.slider("Debt-to-income (%)", 0.0, 60.0, 17.0, 0.5)
        emp = st.slider("Employment length (years)", 0, 10, 5)
        home = st.selectbox("Home ownership", ["MORTGAGE", "RENT", "OWN", "OTHER"])
        verif = st.selectbox("Income verification", ["Verified", "Source Verified", "Not Verified"])
    with c3:
        st.markdown("**Credit file**")
        hist = st.slider("Credit history (years)", 1, 50, 15)
        oa = st.slider("Open credit lines", 0, 40, 11)
        ta = st.slider("Total credit lines", 2, 80, 25)
        rb = st.number_input("Revolving balance ($)", 0, 200000, 15000, 500)
        ru = st.slider("Revolving utilisation (%)", 0, 150, 55)
        ma = st.slider("Mortgage accounts", 0, 10, 1)
        pr = st.checkbox("Derogatory public record")
        bk = st.checkbox("Bankruptcy on record")

    a = dict(loan_amnt=amt, term=term, grade=grade, int_rate=rate, purpose=purpose, annual_inc=inc, dti=dti,
             emp_length=emp, home=home, verif=verif, history=hist, open_acc=oa, total_acc=ta, revol_bal=rb,
             revol_util=ru, mort_acc=ma, pub_rec=pr, bankr=bk, list_w=False)
    p, contrib = predict(a)
    ev = amt * ((1 - p) * margin - p * lgd)
    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted default probability", f"{p:.1%}")
    r2.metric("Grade-average default rate", f"{GRADE_DEFAULT[grade]:.1%}", help="Observed in the holdout set for this grade")
    r3.metric("Expected profit on this loan", f"${ev:,.0f}")
    if p < BREAK_EVEN:
        st.success(f"**Approve**: risk {p:.1%} is below the {BREAK_EVEN:.1%} break-even point.")
    else:
        st.error(f"**Decline**: risk {p:.1%} is above the {BREAK_EVEN:.1%} break-even point.")
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
    cd = pd.DataFrame({"factor": [NICE.get(i, i.replace("_", " ")) for i in top.index], "effect": top.values})
    cd["direction"] = np.where(cd.effect > 0, "raises risk", "lowers risk")
    ch = (alt.Chart(cd).mark_bar().encode(
        x=alt.X("effect:Q", title="Effect on log-odds of default vs. an average borrower"),
        y=alt.Y("factor:N", sort=alt.EncodingSortField("effect", order="descending"), title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=["#dc2626", "#16a34a"]), title=None),
        tooltip=["factor", alt.Tooltip("effect:Q", format="+.2f")]).properties(height=260, title="What drives this score"))
    st.altair_chart(ch, width="stretch")
    st.caption("Decision support, not a final credit decision. The model has modest discrimination "
               f"(AUC {MET['auc']}) and was trained on past loans only.")

# ---------------- Policy simulator ----------------
with t2:
    st.subheader("Where should the approval line sit?")
    pay = np.where(H.y == 0, margin, -lgd) * H.loan_amnt
    cthr = st.slider("Approve loans with default risk below", 0.02, 0.60, float(round(BREAK_EVEN, 2)), 0.01, format="%.2f")
    ap = H.p < cthr
    prof = pay[ap].sum() / 1e6
    allp = pay.sum() / 1e6
    gp = {g: pay[H.grade <= g].sum() / 1e6 for g in GRADES}
    bg = max(gp, key=gp.get)
    k = st.columns(4)
    k[0].metric("Approval rate", f"{ap.mean():.0%}")
    k[1].metric("Default rate among approved", f"{H.y[ap].mean():.1%}" if ap.any() else "n/a")
    k[2].metric("Profit (holdout)", f"${prof:,.1f}M", f"{prof - allp:+,.1f}M vs approve-all", delta_color="off")
    k[3].metric(f"Best grade-only rule (A–{bg})", f"${gp[bg]:,.1f}M", f"{prof - gp[bg]:+,.1f}M for model", delta_color="off")

    ths = np.arange(0.02, 0.601, 0.01)
    curve = pd.DataFrame({"threshold": ths, "profit": [pay[H.p < t].sum() / 1e6 for t in ths]})
    best = curve.loc[curve.profit.idxmax()]
    line = alt.Chart(curve).mark_line(color="#2563eb").encode(
        x=alt.X("threshold:Q", axis=alt.Axis(format="%"), title="Approval threshold (max default risk)"),
        y=alt.Y("profit:Q", title="Profit on holdout ($M)"))
    pts = alt.Chart(pd.DataFrame({"threshold": [cthr, float(best.threshold)], "profit": [prof, float(best.profit)],
                                   "label": ["your setting", "best"]})).mark_point(size=120, filled=True).encode(
        x="threshold:Q", y="profit:Q", color=alt.Color("label:N", scale=alt.Scale(range=["#16a34a", "#dc2626"]), title=None))
    st.altair_chart((line + pts).properties(height=320), width="stretch")

    flagged = ~ap
    rec = H.y[flagged].sum() / H.y.sum()
    prec = H.y[flagged].mean() if flagged.any() else float("nan")
    st.markdown(
        f"At this setting the model **declines {flagged.mean():.0%}** of applicants. "
        f"That catches **{rec:.0%} of all defaulters** (recall), and **{prec:.0%} of declined applicants** really would have defaulted (precision)."
    )
    st.caption("Precision and recall are not fixed properties of the model: they move with the approval line, "
               "and the right line depends on the economics in the sidebar, not on accuracy.")

# ---------------- Portfolio insights ----------------
with t3:
    st.subheader("Charge-off rate by segment")
    dim = st.selectbox("Segment by", ["grade", "term", "purpose", "home_ownership", "verification_status", "issue_year"])
    g = H.groupby(dim).y.agg(loans="size", rate="mean").reset_index()
    g = g[g.loans >= 100]
    base = H.y.mean()
    bars = alt.Chart(g).mark_bar(color="#2563eb").encode(
        x=alt.X("rate:Q", axis=alt.Axis(format="%"), title="Charge-off rate"),
        y=alt.Y(f"{dim}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        tooltip=[dim, alt.Tooltip("rate:Q", format=".1%"), alt.Tooltip("loans:Q", format=",")])
    rule = alt.Chart(pd.DataFrame({"x": [base]})).mark_rule(color="#dc2626", strokeDash=[5, 4]).encode(x="x:Q")
    st.altair_chart((bars + rule).properties(height=max(200, 34 * len(g))), width="stretch")
    st.caption(f"Dashed line = portfolio average ({base:.1%}). Segments with fewer than 100 loans hidden. "
               "Note: 'Not Verified' incomes default *less* than verified ones, probably because LoanTap verifies riskier applicants more often.")

# ---------------- Data check ----------------
with t4:
    st.subheader("A model that looks great, and why it shouldn't be trusted")
    st.markdown(
        "The address field contains only **10 distinct zip codes**. Adding them as features makes the model look excellent, "
        "but the reason is suspicious:"
    )
    z = zip_stats()
    z["kind"] = np.where(z.charge_off_rate > 0.9, "100% charged off",
                         np.where(z.charge_off_rate < 0.01, "0% charged off", "at portfolio average"))
    zc = alt.Chart(z).mark_bar().encode(
        x=alt.X("charge_off_rate:Q", axis=alt.Axis(format="%"), title="Charge-off rate"),
        y=alt.Y("zip:N", sort="-x", title="Zip code"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(
            domain=["100% charged off", "0% charged off", "at portfolio average"], range=["#dc2626", "#16a34a", "#94a3b8"])),
        tooltip=["zip", alt.Tooltip("loans:Q", format=","), alt.Tooltip("charge_off_rate:Q", format=".1%")]).properties(height=300)
    st.altair_chart(zc, width="stretch")
    st.markdown(
        "Three zip codes have a **100%** charge-off rate, three have **0%**, and the other four sit exactly at the "
        "portfolio average. Real borrowers never separate this cleanly, so this is almost certainly an artifact of how the "
        "dataset was built, not a real signal."
    )
    cmp_ = pd.DataFrame({
        "Model": ["Application features only", "+ LoanTap grade & rate (used here)", "Gradient boosting (same features)",
                  "Logistic regression + zip code"],
        "AUC": [MET["auc_application_only"], MET["auc"], MET["auc_gradient_boosting"], MET["auc_with_zip_artifact"]],
    })
    st.dataframe(cmp_, hide_index=True, width="stretch")
    st.warning(
        "Using location as a decisive credit factor would also raise **fair-lending (redlining) risk**: zip code can act "
        "as a proxy for protected characteristics. That is why the app deliberately leaves it out. "
        f"The honest model's AUC is {MET['auc']} ({MET['auc_out_of_time']} when trained on 2007–2013 loans and tested on 2014–15)."
    )
