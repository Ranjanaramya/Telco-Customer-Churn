# IT3091 – Telco Customer Churn Prediction (Individual Project)
# Standalone Python implementation derived from the supplied notebook.
# Group IDs, member names, and member task allocations have been removed.

from IPython.display import display



# ==============================================================================
# Workflow section 1
# ==============================================================================
# 0. Imports and reproducibility
import warnings, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay)

SEED = 42
pd.set_option("display.max_columns", 100)
pd.set_option("display.max_colwidth", 100)
sns.set_theme(style="whitegrid")
# Kaggle-style churn plot colors: No churn = green; churn = red.
custom_colors = {"No": "green", "Yes": "red"}
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Output directory:", OUTPUT_DIR.resolve())


# ==============================================================================
# Workflow section 3
# ==============================================================================
# 1. Load the CSV from Kaggle directly when running on Kaggle.
# The paths below support Kaggle and local execution.
# Fallbacks support other Kaggle slug layouts, local VS Code/Jupyter, and a public download.
KAGGLE_DATA_PATHS = [
    Path("/kaggle/input/datasets/blastchar/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
    Path("/kaggle/input/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
    Path("/kaggle/input/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
]
LOCAL_DATA_PATHS = [
    Path("WA_Fn-UseC_-Telco-Customer-Churn.csv"),
    Path("./data/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
]
DATA_FILE = next((path for path in KAGGLE_DATA_PATHS + LOCAL_DATA_PATHS if path.exists()), None)

if DATA_FILE is None:
    import urllib.request
    download_path = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    # Updated URL to the stable, verified alternative source
    url = "https://github.com/YBIFoundation/Dataset/raw/main/TelecomCustomerChurn.csv"
    try:
        urllib.request.urlretrieve(url, download_path)
        DATA_FILE = download_path
        print("Downloaded dataset to", DATA_FILE.resolve())
    except Exception as exc:
        searched = "\n".join(str(path) for path in KAGGLE_DATA_PATHS + LOCAL_DATA_PATHS)
        raise FileNotFoundError(
            "Dataset CSV was not found. Checked these paths:\n" + searched +
            "\nOn Kaggle, add the Telco Customer Churn dataset using Add Input. "
            "Locally, place WA_Fn-UseC_-Telco-Customer-Churn.csv beside the notebook. "
            f"Public download attempt failed: {exc}"
        )

print("Dataset source:", DATA_FILE.resolve())
df = pd.read_csv(DATA_FILE)
# Fingerprint the actual input bytes so the dataset version can be documented in the report.
import hashlib
_dataset_sha256 = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
print("Dataset SHA-256:", _dataset_sha256)
print("Shape:", df.shape)
display(df.head())
print("\nColumn names:")
print(df.columns.tolist())
print("\nData types:")
display(df.dtypes.to_frame("dtype"))
print("\nNumeric summary:")
display(df.describe(include="all").T)


# ==============================================================================
# Workflow section 7
# ==============================================================================
# 2. Data quality audit (before modelling)
quality = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_count": df.isna().sum(),
    "missing_pct": (df.isna().mean() * 100).round(2),
    "unique_values": df.nunique(dropna=False)
}).sort_values("missing_count", ascending=False)
display(quality)
print("Exact duplicate rows:", int(df.duplicated().sum()))
if "Churn" not in df.columns:
    raise ValueError("Expected target column 'Churn' was not found.")
print("Target labels:", df["Churn"].value_counts(dropna=False).to_dict())

# Convert blank strings to NaN; TotalCharges is commonly stored as object because of blanks.
df = df.replace(r"^\s*$", np.nan, regex=True)
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# A target cannot be imputed; drop records with missing target.
df = df.dropna(subset=["Churn"]).copy()
df = df[df["Churn"].isin(["Yes", "No"])].copy()
print("Shape after target cleanup:", df.shape)
print("Missing TotalCharges after numeric conversion:", int(df["TotalCharges"].isna().sum()) if "TotalCharges" in df else "column absent")


# ==============================================================================
# Workflow section 9
# ==============================================================================
# 3.1 Churn distribution
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
order = df["Churn"].value_counts().index
sns.countplot(data=df, x="Churn", order=order, palette=custom_colors, ax=ax[0])
ax[0].set_title("Customer count by churn")
ax[0].set_xlabel("Churn")
(df["Churn"].value_counts(normalize=True).reindex(order) * 100).plot(kind="bar", ax=ax[1])
ax[1].set_title("Churn distribution (%)")
ax[1].set_ylabel("Percent")
plt.tight_layout(); plt.show()
print((df["Churn"].value_counts(normalize=True) * 100).round(2).rename("percent"))


# ==============================================================================
# Workflow section 10
# ==============================================================================
# 3.2 Numeric distributions by churn
numeric_for_eda = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in df.columns]
for col in numeric_for_eda:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x=col, hue="Churn", kde=True, element="step", stat="density", common_norm=False, ax=ax)
    ax.set_title(f"{col} distribution by churn")
    plt.tight_layout(); plt.show()


# ==============================================================================
# Workflow section 11
# ==============================================================================
# 3.3 Churn rates across selected categorical variables
cat_eda = [c for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling"] if c in df.columns]
for col in cat_eda:
    rate = df.groupby(col, dropna=False)["Churn"].apply(lambda s: (s == "Yes").mean()).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    rate.plot(kind="bar", ax=ax)
    ax.set_title(f"Observed churn rate by {col}")
    ax.set_ylabel("Share with Churn = Yes")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=35, ha="right"); plt.tight_layout(); plt.show()
    display(rate.rename("observed_churn_rate").to_frame())


# ==============================================================================
# Workflow section 13
# ==============================================================================
_data_dictionary = pd.DataFrame({
    "column": df.columns,
    "dtype": [str(df[c].dtype) for c in df.columns],
    "non_null_count": [int(df[c].notna().sum()) for c in df.columns],
    "missing_count": [int(df[c].isna().sum()) for c in df.columns],
    "unique_count": [int(df[c].nunique(dropna=False)) for c in df.columns],
    "example_values": [", ".join(df[c].dropna().astype(str).unique()[:5]) for c in df.columns]
})
display(_data_dictionary)
_data_dictionary.to_csv(OUTPUT_DIR / "data_dictionary.csv", index=False)


# ==============================================================================
# Workflow section 14
# ==============================================================================
# 3.4 Correlation heatmap for numeric columns
num_corr = df.select_dtypes(include=np.number)
if num_corr.shape[1] >= 2:
    plt.figure(figsize=(8, 6))
    sns.heatmap(num_corr.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Numeric feature correlation")
    plt.tight_layout(); plt.show()
else:
    print("Not enough numeric columns for a correlation heatmap.")


# ==============================================================================
# Workflow section 16
# ==============================================================================
# Numeric-only VIF diagnostic (EDA support; not used to fit or select the final model)
vif_columns = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in df.columns]
if len(vif_columns) >= 2:
    vif_frame = df[vif_columns].apply(pd.to_numeric, errors="coerce")
    vif_frame = vif_frame.fillna(vif_frame.median()).dropna()
    # Constant columns can make VIF undefined, so exclude them.
    vif_frame = vif_frame.loc[:, vif_frame.nunique(dropna=False) > 1]
    if vif_frame.shape[1] >= 2:
        vif_design = sm.add_constant(vif_frame, has_constant="add")
        vif_rows = []
        for idx, feature in enumerate(vif_design.columns):
            if feature == "const":
                continue
            try:
                vif_rows.append({"feature": feature, "VIF": float(variance_inflation_factor(vif_design.to_numpy(), idx))})
            except Exception as exc:
                vif_rows.append({"feature": feature, "VIF": np.nan, "note": str(exc)})
        vif_results = pd.DataFrame(vif_rows)
        display(vif_results)
        vif_results.to_csv(OUTPUT_DIR / "numeric_vif_diagnostic.csv", index=False)
    else:
        print("VIF skipped: fewer than two non-constant numeric columns.")
else:
    print("VIF skipped: fewer than two selected numeric columns.")


# ==============================================================================
# Workflow section 18
# ==============================================================================
# 4. Feature/target separation and stratified split
TARGET = "Churn"
DROP_ID_COLUMNS = [c for c in ["customerID"] if c in df.columns]
y = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
X = df.drop(columns=[TARGET] + DROP_ID_COLUMNS).copy()

# Force TotalCharges to numeric in case it exists and has mixed values.
if "TotalCharges" in X.columns:
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=SEED, stratify=y_dev
)
print("Train:", X_train.shape, f"({len(X_train)/len(X):.1%})")
print("Validation:", X_val.shape, f"({len(X_val)/len(X):.1%})")
print("Test:", X_test.shape, f"({len(X_test)/len(X):.1%})")
print("Train churn rate:", round(y_train.mean(), 3), "Validation:", round(y_val.mean(), 3), "Test:", round(y_test.mean(), 3))
assert set(X_train.columns) == set(X_val.columns) == set(X_test.columns)
assert not any(c.lower() == "customerid" for c in X_train.columns)


# ==============================================================================
# Workflow section 20
# ==============================================================================
# 5. Preprocessing helpers
numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_features = [c for c in X_train.columns if c not in numeric_features]

def make_one_hot_encoder():
    # Compatibility with older and newer scikit-learn releases.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def make_preprocessor(scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder())
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ], remainder="drop", verbose_feature_names_out=False)

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)


# ==============================================================================
# Workflow section 22
# ==============================================================================
# 6. Compare four machine learning model families.
baseline_models = {
    # Member 1 — IT24101720 Peiris D P S S: baseline model
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
    # Member 2 — IT24102425 Anoja C: Decision Tree
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    # Member 3 — IT24102414 Theebika L: Random Forest
    "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
    # Member 4 — IT24102513 Ranjanaramya L: Gradient Boosting
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED)
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"roc_auc": "roc_auc", "accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1"}

baseline_rows = []
for name, estimator in baseline_models.items():
    pipe = Pipeline([("preprocess", make_preprocessor(scale_numeric=(name == "Logistic Regression"))), ("model", estimator)])
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False)
    row = {"Model": name}
    for metric in scoring:
        row[f"CV {metric.upper()} mean"] = scores[f"test_{metric}"].mean()
        row[f"CV {metric.upper()} std"] = scores[f"test_{metric}"].std()
    baseline_rows.append(row)
baseline_results = pd.DataFrame(baseline_rows).sort_values("CV ROC_AUC mean", ascending=False).reset_index(drop=True)
display(baseline_results.round(4))
baseline_results.to_csv(OUTPUT_DIR / "baseline_cv_results.csv", index=False)


# ==============================================================================
# Workflow section 24
# ==============================================================================
# 7. Compact grids for the same four model types
param_grids = {
    "Logistic Regression": {
        "model__C": [0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"]
    },
    "Decision Tree": {
        "model__criterion": ["gini", "entropy"],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_leaf": [1, 5, 10]
    },
    "Random Forest": {
        "model__n_estimators": [150, 300],
        "model__max_depth": [None, 15],
        "model__min_samples_leaf": [1, 3],
        "model__max_features": ["sqrt"]
    },
    "Gradient Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3],
        "model__min_samples_leaf": [3, 5]
    }
}

tuned_searches = {}
tuned_rows = []
for name, estimator in baseline_models.items():
    print(f"Tuning {name} ...")
    pipe = Pipeline([
        ("preprocess", make_preprocessor(scale_numeric=(name == "Logistic Regression"))),
        ("model", estimator)
    ])
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grids[name],
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )
    start = time.time()
    search.fit(X_train, y_train)
    tuned_searches[name] = search
    tuned_rows.append({
        "Model": name,
        "Best CV ROC-AUC": search.best_score_,
        "Best parameters": str(search.best_params_),
        "Search seconds": round(time.time() - start, 1)
    })
    print("Best CV ROC-AUC:", round(search.best_score_, 4), "Best parameters:", search.best_params_)

tuned_cv_results = pd.DataFrame(tuned_rows).sort_values("Best CV ROC-AUC", ascending=False).reset_index(drop=True)
display(tuned_cv_results)
tuned_cv_results.to_csv(OUTPUT_DIR / "tuned_cv_results.csv", index=False)


# ==============================================================================
# Workflow section 26
# ==============================================================================
# 8. Validation metrics at threshold 0.50

def probability_for_positive(fitted_pipeline, X_part):
    return fitted_pipeline.predict_proba(X_part)[:, 1]

def metric_row(name, y_true, probabilities, threshold=0.5):
    pred = (probabilities >= threshold).astype(int)
    return {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "PR-AUC (Average Precision)": average_precision_score(y_true, probabilities)
    }

val_probabilities = {}
validation_rows = []
for name, search in tuned_searches.items():
    probs = probability_for_positive(search.best_estimator_, X_val)
    val_probabilities[name] = probs
    validation_rows.append(metric_row(name, y_val, probs, threshold=0.5))
validation_results = pd.DataFrame(validation_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
display(validation_results.round(4))
validation_results.to_csv(OUTPUT_DIR / "validation_results_threshold_050.csv", index=False)

plt.figure(figsize=(8, 5))
for name, probs in val_probabilities.items():
    RocCurveDisplay.from_predictions(y_val, probs, name=name, ax=plt.gca())
plt.title("Validation ROC curves — tuned models")
plt.tight_layout(); plt.show()


# ==============================================================================
# Workflow section 28
# ==============================================================================
# 9. Choose candidate by training CV ROC-AUC, then threshold by validation F1
selected_name = tuned_cv_results.iloc[0]["Model"]
selected_search = tuned_searches[selected_name]
selected_model = selected_search.best_estimator_
selected_val_probs = val_probabilities[selected_name]

threshold_rows = []
for threshold in np.linspace(0.10, 0.90, 81):
    row = metric_row(selected_name, y_val, selected_val_probs, threshold=float(threshold))
    threshold_rows.append(row)
threshold_table = pd.DataFrame(threshold_rows)
best_idx = threshold_table["F1"].idxmax()
selected_threshold = float(threshold_table.loc[best_idx, "Threshold"])
display(threshold_table.sort_values(["F1", "Recall"], ascending=False).head(10).round(4))
print("Selected model:", selected_name)
print("Selected validation threshold (max F1):", round(selected_threshold, 3))
print("Selected validation metrics:")
display(pd.DataFrame([metric_row(selected_name, y_val, selected_val_probs, selected_threshold)]).round(4))
threshold_table.to_csv(OUTPUT_DIR / "validation_threshold_analysis.csv", index=False)


# ==============================================================================
# Workflow section 30
# ==============================================================================
# 10. One-time final evaluation on the untouched test set
final_test_probs = probability_for_positive(selected_model, X_test)
final_test_pred = (final_test_probs >= selected_threshold).astype(int)
final_test_metrics = metric_row(selected_name, y_test, final_test_probs, selected_threshold)
print("FINAL TEST — selected model:", selected_name)
display(pd.DataFrame([final_test_metrics]).round(4))
print("\nClassification report:")
print(classification_report(y_test, final_test_pred, target_names=["No Churn", "Churn"], zero_division=0))
cm = confusion_matrix(y_test, final_test_pred, labels=[0, 1])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Predicted No", "Predicted Yes"], yticklabels=["Actual No", "Actual Yes"])
plt.title("Final test confusion matrix")
plt.xlabel("Prediction"); plt.ylabel("Actual")
plt.tight_layout(); plt.show()
RocCurveDisplay.from_predictions(y_test, final_test_probs)
plt.title("Final test ROC curve")
plt.tight_layout(); plt.show()
PrecisionRecallDisplay.from_predictions(y_test, final_test_probs)
plt.title("Final test precision-recall curve")
plt.tight_layout(); plt.show()
pd.DataFrame([final_test_metrics]).to_csv(OUTPUT_DIR / "final_test_metrics.csv", index=False)


# ==============================================================================
# Workflow section 32
# ==============================================================================
# 11. Fit candidate pipeline on all development data after model/threshold selection.
# This creates the deployment candidate; final test metrics above remain from the train-fitted model.
# Hyperparameters are fixed from the training CV search; refit on train + validation.
deployment_model = selected_search.best_estimator_
deployment_model.fit(X_dev, y_dev)
dev_probs = probability_for_positive(deployment_model, X_dev)
high_risk_mask = dev_probs >= selected_threshold
high_risk = X_dev.loc[high_risk_mask].copy()
high_risk["actual_churn"] = y_dev.loc[high_risk_mask].map({0: "No", 1: "Yes"}).values
high_risk["predicted_churn_probability"] = dev_probs[high_risk_mask]
high_risk["risk_category"] = "High"
print(f"Development records above threshold: {len(high_risk):,} / {len(X_dev):,} ({len(high_risk)/len(X_dev):.1%})")
if len(high_risk):
    display(high_risk.head(10))
    profile_cols = [c for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling"] if c in high_risk.columns]
    for col in profile_cols:
        print(f"\n{col} — high-risk group distribution (%)")
        display((high_risk[col].value_counts(normalize=True, dropna=False) * 100).round(1).rename("percent").to_frame())
else:
    print("No development customers exceed the selected threshold; interpret this threshold accordingly.")
high_risk.to_csv(OUTPUT_DIR / "development_high_risk_customers.csv", index=False)


# ==============================================================================
# Workflow section 34
# ==============================================================================
# 12. Optional inference on new, unlabeled customer records
NEW_FILE = Path("new_customers.csv")
if NEW_FILE.exists():
    new_df = pd.read_csv(NEW_FILE)
    new_df = new_df.drop(columns=[c for c in ["Churn", "customerID"] if c in new_df.columns], errors="ignore")
    missing_cols = sorted(set(X.columns) - set(new_df.columns))
    extra_cols = sorted(set(new_df.columns) - set(X.columns))
    if missing_cols:
        raise ValueError(f"new_customers.csv is missing required input columns: {missing_cols}")
    if extra_cols:
        print("Ignoring extra columns:", extra_cols)
        new_df = new_df.drop(columns=extra_cols)
    new_df = new_df[X.columns]
    if "TotalCharges" in new_df.columns:
        new_df["TotalCharges"] = pd.to_numeric(new_df["TotalCharges"], errors="coerce")
    probs = probability_for_positive(deployment_model, new_df)
    predictions = new_df.copy()
    predictions["churn_probability"] = probs
    # Output target classes strictly mapped to 'Churn' / 'No Churn'
    predictions["predicted_churn"] = np.where(probs >= selected_threshold, "Churn", "No Churn")
    predictions["risk_category"] = np.where(probs >= selected_threshold, "High", "Below threshold")
    predictions.to_csv(OUTPUT_DIR / "new_customer_predictions.csv", index=False)
    display(predictions.head())
else:
    print("Optional file not found; skipping inference. To use it, create new_customers.csv with the training input columns.")


# ==============================================================================
# Workflow section 36
# ==============================================================================
# 13. Save reusable model bundle and run summary
bundle = {
    "model": deployment_model,
    "model_name": selected_name,
    "threshold": selected_threshold,
    "feature_columns": list(X.columns),
    "target_mapping": {"No": 0, "Yes": 1},
    "random_seed": SEED,
    "threshold_selection": "Validation F1 maximization",
    "note": "Predictions support human review; they do not establish causation or automatically decide customer treatment."
}
joblib.dump(bundle, OUTPUT_DIR / "telco_churn_model.joblib")
summary = {
    "project": "IT3091 Telco Customer Churn",
    "project_type": "Individual academic project",
    "models": list(baseline_models.keys()),
    "split": {"train": 0.60, "validation": 0.20, "test": 0.20},
    "selected_model": selected_name,
    "selected_threshold": selected_threshold,
    "validation_metrics_at_selected_threshold": metric_row(selected_name, y_val, selected_val_probs, selected_threshold),
    "final_test_metrics": final_test_metrics,
    "seed": SEED,
    "dataset_path": str(DATA_FILE.resolve()),
    "dataset_sha256": _dataset_sha256,
    "python_version": __import__("sys").version.split()[0],
    "pandas_version": pd.__version__,
    "scikit_learn_version": __import__("sklearn").__version__
}
with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("Saved files:")
for path in sorted(OUTPUT_DIR.glob("*")):
    print(" -", path.name, f"({path.stat().st_size:,} bytes)")


# ==============================================================================
# Workflow section 42
# ==============================================================================
# Consolidated comparison evidence (baseline and tuned CV results)
comparison_evidence = baseline_results[["Model", "CV ROC_AUC mean", "CV ROC_AUC std", "CV RECALL mean", "CV F1 mean"]].merge(
    tuned_cv_results[["Model", "Best CV ROC-AUC", "Best parameters", "Search seconds"]], on="Model", how="left"
)
display(comparison_evidence.round(4))
comparison_evidence.to_csv(OUTPUT_DIR / "model_method_comparison.csv", index=False)