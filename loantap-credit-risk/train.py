"""Train the LoanTap default model and export small artifacts for the app.

Usage: python train.py [path/to/logistic_regression.txt]
Writes: model/model.json, data/holdout.csv.gz, data/zip_stats.csv
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import features as F

if len(sys.argv) > 1:
    F.RAW = sys.argv[1]

df = F.load()
X, y = F.engineer(df), df.y
zip_ = df.address.str[-5:]

# Data check: the address field only has 10 zip codes and some are perfectly separable
zip_stats = df.assign(zip=zip_).groupby("zip").y.agg(loans="size", charge_off_rate="mean").reset_index()
zip_stats.to_csv("data/zip_stats.csv", index=False)

tr, te = train_test_split(X.index, test_size=0.3, stratify=y, random_state=42)


def fit_lr(Xf, class_weight=None):
    sc = StandardScaler().fit(Xf.loc[tr])
    m = LogisticRegression(max_iter=1000, class_weight=class_weight).fit(sc.transform(Xf.loc[tr]), y[tr])
    return sc, m, m.predict_proba(sc.transform(Xf.loc[te]))[:, 1]


sc, model, p = fit_lr(X)
auc = lambda q: round(float(roc_auc_score(y[te], q)), 3)
zipd = pd.get_dummies(zip_, prefix="zip", drop_first=True).astype(int)
_, _, p_zip = fit_lr(pd.concat([X, zipd], axis=1))
_, _, p_bal = fit_lr(X, "balanced")
_, _, p_app = fit_lr(X.drop(columns=["int_rate", "grade"]))
gb = HistGradientBoostingClassifier(random_state=42).fit(X.loc[tr], y[tr])
p_gb = gb.predict_proba(X.loc[te])[:, 1]

yr = pd.to_datetime(df.issue_d, format="%b-%Y").dt.year
a, b = yr <= 2013, yr.isin([2014, 2015])
sc2 = StandardScaler().fit(X[a])
m2 = LogisticRegression(max_iter=1000).fit(sc2.transform(X[a]), y[a])
oot = round(float(roc_auc_score(y[b], m2.predict_proba(sc2.transform(X[b]))[:, 1])), 3)

metrics = {
    "n_loans": int(len(df)), "n_holdout": int(len(te)), "charge_off_rate": round(float(y.mean()), 4),
    "auc": auc(p), "pr_auc": round(float(average_precision_score(y[te], p)), 3),
    "auc_balanced_weights": auc(p_bal), "auc_application_only": auc(p_app),
    "auc_gradient_boosting": auc(p_gb), "auc_with_zip_artifact": auc(p_zip),
    "auc_out_of_time": oot,
}
print(metrics)

json.dump({
    "features": list(X.columns), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
    "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
    "inc_cap": float(df.annual_inc.quantile(0.999)), "metrics": metrics,
}, open("model/model.json", "w"))

hold = df.loc[te, ["loan_amnt", "term", "int_rate", "grade", "purpose", "home_ownership",
                   "verification_status", "dti"]].copy()
hold["term"] = hold.term.str.strip().str.split().str[0].astype(int)
hold["issue_year"] = yr[te].values
hold["y"] = y[te].values
hold["p"] = np.round(p, 4)
hold.to_csv("data/holdout.csv.gz", index=False, compression="gzip")
print("holdout", hold.shape)
