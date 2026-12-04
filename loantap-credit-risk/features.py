"""Feature engineering shared by training (and mirrored in app.py for single applicants)."""
import numpy as np, pandas as pd
RAW = "data/raw/logistic_regression.txt"
def load():
    df=pd.read_csv(RAW)
    df["y"]=(df.loan_status=="Charged Off").astype(int)
    return df
def engineer(df):
    X=pd.DataFrame(index=df.index)
    X["loan_amnt"]=df.loan_amnt
    X["term_60"]=(df.term.str.strip()=="60 months").astype(int)
    X["int_rate"]=df.int_rate
    X["grade"]=df.grade.map({g:i for i,g in enumerate("ABCDEFG")})
    el=df.emp_length.str.extract(r"(\d+)")[0].astype(float); el[df.emp_length=="< 1 year"]=0
    X["emp_length"]=el.fillna(-1)
    X["annual_inc_log"]=np.log1p(df.annual_inc.clip(upper=df.annual_inc.quantile(.999)))
    X["dti"]=df.dti.clip(0,60)
    iss=pd.to_datetime(df.issue_d,format="%b-%Y"); ec=pd.to_datetime(df.earliest_cr_line,format="%b-%Y")
    X["credit_history_yrs"]=((iss-ec).dt.days/365.25)
    X["open_acc"]=df.open_acc.clip(upper=40); X["total_acc"]=df.total_acc.clip(upper=80)
    X["pub_rec"]=(df.pub_rec>0).astype(int)
    X["pub_rec_bankruptcies"]=(df.pub_rec_bankruptcies.fillna(0)>0).astype(int)
    X["revol_bal_log"]=np.log1p(df.revol_bal.clip(lower=0))
    X["revol_util"]=df.revol_util.fillna(df.revol_util.median()).clip(0,150)
    X["mort_acc"]=df.mort_acc.fillna(0).clip(upper=10); X["mort_acc_missing"]=df.mort_acc.isna().astype(int)
    X["initial_list_w"]=(df.initial_list_status=="w").astype(int)
    X["joint_app"]=(df.application_type!="INDIVIDUAL").astype(int)
    ho=df.home_ownership.replace({"NONE":"OTHER","ANY":"OTHER"})
    for h in ["RENT","OWN","OTHER"]: X[f"home_{h}"]=(ho==h).astype(int)
    for v in ["Verified","Source Verified"]: X[f"ver_{v.replace(' ','_')}"]=(df.verification_status==v).astype(int)
    top=["credit_card","home_improvement","other","major_purchase","small_business","car","medical","moving","vacation","house","wedding","renewable_energy"]
    for p in top: X[f"purpose_{p}"]=(df.purpose==p).astype(int)
    return X.fillna(X.median(numeric_only=True))
