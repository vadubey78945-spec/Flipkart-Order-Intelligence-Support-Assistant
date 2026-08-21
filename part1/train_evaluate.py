"""
Part 1 -- Return-Risk Scoring Pipeline: EDA, preprocessing, baseline,
Logistic Regression, tuned Random Forest, feature importance, subgroup
analysis, and t*_rf risk-bucket calibration.

Run: python3 part1/train_evaluate.py
Writes: models/return_risk_model.pkl, models/risk_threshold.json,
        evaluation/part1_report.json
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPORT = {}

# ---------------------------------------------------------------- load / EDA
df = pd.read_csv("data/orders_dataset.csv")
REPORT["rows"] = len(df)
REPORT["cols"] = df.shape[1]
REPORT["overall_return_rate"] = round(df["returned"].mean(), 4)
REPORT["pct_missing_rating_given"] = round(df["rating_given"].isna().mean() * 100, 2)
REPORT["return_rate_by_category"] = df.groupby("product_category")["returned"].mean().round(4).to_dict()
REPORT["return_rate_by_payment"] = df.groupby("payment_method")["returned"].mean().round(4).to_dict()

miss_by_pay = df.groupby("payment_method")["rating_given"].apply(lambda s: s.isna().mean())
REPORT["missing_rating_by_payment"] = miss_by_pay.round(4).to_dict()
REPORT["missingness_classification"] = (
    "MAR (Missing At Random). rating_given's missingness depends on the OBSERVED "
    "payment_method column (COD orders are missing at a much higher rate than "
    f"non-COD orders: {miss_by_pay.to_dict()}), which is exactly the definition of MAR. "
    "It is not MCAR because there is a real, measurable dependency on payment_method "
    "(if it were MCAR, missingness would be unrelated to any observed column). It is not "
    "MNAR because the missingness does not depend on the unobserved rating_given value "
    "itself -- only on the observed payment_method."
)

print("Rows:", REPORT["rows"], "Cols:", REPORT["cols"])
print("Overall return rate:", REPORT["overall_return_rate"])
print("Pct missing rating_given:", REPORT["pct_missing_rating_given"])
print("Return rate by category:", REPORT["return_rate_by_category"])
print("Return rate by payment:", REPORT["return_rate_by_payment"])
print("Missing rating_given by payment:", REPORT["missing_rating_by_payment"])

# ---------------------------------------------------------------- split
target = "returned"
features = [c for c in df.columns if c not in (target, "order_id")]
X, y = df[features], df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric_features = ["price_inr", "discount_pct", "customer_tenure_days",
                     "num_previous_orders", "num_previous_returns",
                     "delivery_distance_km", "delivery_days",
                     "is_weekend_order", "rating_given"]
categorical_features = ["product_category", "payment_method"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("scale", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                       ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])
# Fit ONLY on training data -- ColumnTransformer inside a Pipeline that is
# .fit() on X_train guarantees no leakage from the test split.

# ---------------------------------------------------------------- baseline
dummy = Pipeline([("prep", preprocess), ("clf", DummyClassifier(strategy="most_frequent"))])
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
REPORT["dummy"] = {
    "accuracy": round(accuracy_score(y_test, dummy_pred), 4),
    "f1_returned1": round(f1_score(y_test, dummy_pred, pos_label=1, zero_division=0), 4),
    "explanation": (
        "The DummyClassifier always predicts the majority class (not-returned). Because "
        "~77% of orders are not returned, it reaches ~77% accuracy while never flagging a "
        "single returned order -- recall and F1 for the class we actually care about "
        "(returned=1) are 0. High accuracy here is a trap: it rewards ignoring the minority "
        "class entirely, which is the opposite of what a return-risk flagging system needs."
    ),
}
print("\nDummy:", REPORT["dummy"])

# ---------------------------------------------------------------- logistic regression
logreg = Pipeline([("prep", preprocess),
                    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])
logreg.fit(X_train, y_train)
lr_proba = logreg.predict_proba(X_test)[:, 1]
lr_pred_default = (lr_proba >= 0.5).astype(int)
REPORT["logreg_default"] = {
    "accuracy": round(accuracy_score(y_test, lr_pred_default), 4),
    "f1": round(f1_score(y_test, lr_pred_default, pos_label=1), 4),
    "recall": round(recall_score(y_test, lr_pred_default, pos_label=1), 4),
    "precision": round(precision_score(y_test, lr_pred_default, pos_label=1, zero_division=0), 4),
    "roc_auc": round(roc_auc_score(y_test, lr_proba), 4),
}
print("\nLogReg @0.5:", REPORT["logreg_default"])


def threshold_sweep(y_true, proba, lo=0.10, hi=0.90, step=0.02):
    rows = []
    t = lo
    while t <= hi + 1e-9:
        pred = (proba >= t).astype(int)
        rows.append({
            "threshold": round(t, 2),
            "precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
            "recall": recall_score(y_true, pred, pos_label=1, zero_division=0),
            "f1": f1_score(y_true, pred, pos_label=1, zero_division=0),
        })
        t += step
    return pd.DataFrame(rows)


lr_sweep = threshold_sweep(y_test, lr_proba)
lr_best = lr_sweep.loc[lr_sweep["f1"].idxmax()]
REPORT["logreg_threshold_sweep_best"] = lr_best.round(4).to_dict()
REPORT["logreg_threshold_business_note"] = (
    "Lowering the threshold below 0.5 catches more true returns (higher recall) at the cost "
    "of more false alarms flagged as high-risk (lower precision) -- i.e. more legitimate "
    "orders get extra scrutiny/friction. Raising it does the opposite: fewer false alarms but "
    "more missed returns slip through un-flagged. The F1-optimal threshold below balances "
    "these two costs for this dataset."
)
print("\nLogReg best-F1 threshold:", REPORT["logreg_threshold_sweep_best"])

# ---------------------------------------------------------------- random forest + gridsearch
rf_pipe = Pipeline([("prep", preprocess),
                     ("clf", RandomForestClassifier(class_weight="balanced", random_state=42))])
param_grid = {"clf__n_estimators": [100, 200], "clf__max_depth": [6, 10, None]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(rf_pipe, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)
best_rf = grid.best_estimator_
rf_test_proba = best_rf.predict_proba(X_test)[:, 1]
REPORT["rf_grid"] = {
    "best_params": grid.best_params_,
    "best_cv_roc_auc": round(grid.best_score_, 4),
    "test_roc_auc": round(roc_auc_score(y_test, rf_test_proba), 4),
}
print("\nRF grid search:", REPORT["rf_grid"])

# ---------------------------------------------------------------- feature importance
ohe_names = best_rf.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"] \
    .get_feature_names_out(categorical_features)
all_feature_names = numeric_features + list(ohe_names)
importances = best_rf.named_steps["clf"].feature_importances_
imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances}) \
    .sort_values("importance", ascending=False)
top5 = imp_df.head(5)
REPORT["rf_top5_impurity_importance"] = top5.round(4).to_dict("records")
print("\nTop-5 impurity importance:\n", top5)

perm = permutation_importance(best_rf, X_test, y_test, n_repeats=15, random_state=42, n_jobs=-1,
                               scoring="roc_auc")
# map permutation importance (computed per raw input column) onto the same top-5 features
raw_perm = dict(zip(X_test.columns, perm.importances_mean))
perm_for_top5 = {}
for f in top5["feature"]:
    if f in raw_perm:
        perm_for_top5[f] = round(float(raw_perm[f]), 4)
    else:
        base_cat = "product_category" if f.startswith("product_category_") else "payment_method"
        perm_for_top5[f] = round(float(raw_perm[base_cat]), 4)
REPORT["rf_permutation_importance_for_top5"] = perm_for_top5
REPORT["importance_comparison_note"] = (
    "Impurity-based importance can overrate high-cardinality/continuous features (e.g. "
    "price_inr, customer_tenure_days) because a tree can always find *some* split point on a "
    "continuous variable that reduces impurity by chance, even if that variable carries little "
    "real signal. Permutation importance instead measures the actual drop in held-out ROC-AUC "
    "when a feature's values are shuffled, so it isn't biased by how many distinct split points "
    "a feature offers."
)
print("\nPermutation importance for top-5:", perm_for_top5)

# ---------------------------------------------------------------- subgroup analysis
test_df = X_test.copy()
test_df["y_true"] = y_test.values
test_df["y_pred"] = (rf_test_proba >= 0.5).astype(int)


def subgroup_table(col):
    rows = []
    for val, g in test_df.groupby(col):
        rows.append({
            col: val,
            "n": len(g),
            "precision": round(precision_score(g["y_true"], g["y_pred"], pos_label=1, zero_division=0), 4),
            "recall": round(recall_score(g["y_true"], g["y_pred"], pos_label=1, zero_division=0), 4),
        })
    return pd.DataFrame(rows)


cat_table = subgroup_table("product_category")
pay_table = subgroup_table("payment_method")
REPORT["subgroup_by_category"] = cat_table.to_dict("records")
REPORT["subgroup_by_payment"] = pay_table.to_dict("records")
overall_recall = recall_score(test_df["y_true"], test_df["y_pred"], pos_label=1)
worst_cat = cat_table.loc[cat_table["recall"].idxmin()]
REPORT["overall_recall"] = round(overall_recall, 4)
REPORT["weakest_subgroup"] = worst_cat.to_dict()
REPORT["intervention"] = (
    f"The weakest subgroup is product_category='{worst_cat['product_category']}' with recall "
    f"{worst_cat['recall']} vs overall {round(overall_recall,4)}. Concrete intervention: apply a "
    "category-specific (lower) decision threshold for this category so the model flags more of "
    "its orders as risky, rather than using one global threshold across all categories -- this "
    "directly trades a small amount of precision in that category for materially higher recall "
    "where the model is currently under-flagging real returns."
)
print("\nSubgroup by category:\n", cat_table)
print("\nSubgroup by payment:\n", pay_table)
print("\nIntervention:", REPORT["intervention"])

# ---------------------------------------------------------------- t*_rf threshold + buckets
rf_sweep = threshold_sweep(y_test, rf_test_proba)
rf_best = rf_sweep.loc[rf_sweep["f1"].idxmax()]
t_star_rf = float(rf_best["threshold"])
REPORT["rf_threshold_sweep_best"] = rf_best.round(4).to_dict()
REPORT["t_star_rf"] = t_star_rf
REPORT["bucket_cutpoints"] = {
    "low_below": t_star_rf,
    "medium_from": t_star_rf,
    "medium_below": round(t_star_rf + 0.15, 4),
    "high_from_or_above": round(t_star_rf + 0.15, 4),
}
print(f"\nt*_rf = {t_star_rf} (F1-maximizing threshold on the Random Forest's own predict_proba "
      f"on the held-out test set). Bucket cut points: LOW < {t_star_rf}, MEDIUM in "
      f"[{t_star_rf}, {round(t_star_rf+0.15,4)}), HIGH >= {round(t_star_rf+0.15,4)}.")

# ---------------------------------------------------------------- save artifacts
joblib.dump(best_rf, "models/return_risk_model.pkl")
with open("models/risk_threshold.json", "w") as f:
    json.dump({"t_star_rf": t_star_rf,
               "medium_upper": round(t_star_rf + 0.15, 4),
               "feature_columns": features}, f, indent=2)

with open("evaluation/part1_report.json", "w") as f:
    json.dump(REPORT, f, indent=2, default=str)

print("\nSaved models/return_risk_model.pkl, models/risk_threshold.json, "
      "evaluation/part1_report.json")
