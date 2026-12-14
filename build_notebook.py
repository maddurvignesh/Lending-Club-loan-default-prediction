"""Build the course notebook Lending_Club_Loan_Default_Prediction.ipynb.

Run after outputs/metrics.json exists so the Conclusions cell can quote the
actual test-set numbers. Usage:
    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebook/Lending_Club_Loan_Default_Prediction.ipynb
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).parent
METRICS_PATH = ROOT / "outputs" / "metrics.json"
m = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
nn = m.get("keras_model", {}).get("at_threshold_0.5", {})
lr = m.get("logistic_regression_baseline_at_0.5", {})
best = m.get("keras_model", {}).get("at_best_f1_threshold", {})
maj = m.get("majority_class_baseline_accuracy", 0.84)
best_t = m.get("keras_model", {}).get("best_f1_threshold_from_validation", "—")
best_t_str = f"{best_t:.2f}" if isinstance(best_t, (int, float)) else "—"


def fmt(d, k):
    return f"{d[k]:.3f}" if k in d else "—"


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""# Lending Club Loan Default Prediction
### Deep Learning with Keras and TensorFlow — Course-End Project 1

**Objective:** Build a deep-learning model that predicts whether a loan will be **not fully paid (default)** using Lending Club historical loan data (2007–2015, as supplied).

**Target:** `not.fully.paid` — `0` = loan fully paid, `1` = not fully paid (defaulted / charged off / missed payments).

**Tasks**
1. **Feature transformation** — categorical values → discrete numerical values (one-hot encoding of `purpose`).
2. **Exploratory data analysis** — target balance, default rate by purpose / credit policy / binned features, correlations.
3. **Additional feature engineering** — drop strongly correlated features, cap outliers, add interpretable engineered features.
4. **Modelling** — Keras (TensorFlow backend) neural network, handling the severe class imbalance.

| Column | Meaning |
|---|---|
| `credit.policy` | 1 if the borrower meets Lending Club's underwriting criteria, else 0 |
| `purpose` | Loan purpose (`credit_card`, `debt_consolidation`, `educational`, `major_purchase`, `small_business`, `home_improvement`, `all_other`) |
| `int.rate` | Interest rate as a proportion (0.11 = 11%) — higher for riskier borrowers |
| `installment` | Monthly installment if funded |
| `log.annual.inc` | Natural log of self-reported annual income |
| `dti` | Debt-to-income ratio |
| `fico` | FICO credit score |
| `days.with.cr.line` | Days the borrower has had a credit line |
| `revol.bal` | Revolving balance (unpaid at end of billing cycle) |
| `revol.util` | Revolving utilisation rate (%) |
| `inq.last.6mths` | Creditor inquiries in the last 6 months |
| `delinq.2yrs` | Times 30+ days past due in the past 2 years |
| `pub.rec` | Derogatory public records (bankruptcies, tax liens, judgments) |
| `not.fully.paid` | **Target:** 1 = defaulted / not fully paid |
""")

md(r"""## 1. Setup and data loading

All **three datasets** required by the brief are imported: `loan_data.csv` (full loan table, used for EDA), `input.csv` (feature matrix) and `output.csv` (target labels `not.fully.paid`). `load_data` validates them row by row (same 9,578 loans, every predictor present, target aligned) before returning the modelling table.

Shared preprocessing/plotting helpers live in `lending_club_analysis.py` (same folder level as this notebook's parent) so the notebook and the standalone script (`python lending_club_analysis.py`) produce identical preprocessing. All data-dependent fitting (correlation pruning, outlier caps, scaling) is done on the **training split only** to avoid leakage.""")
code(r"""
import sys
from pathlib import Path

# Locate the project root (works whether the notebook is run from
# the project folder or from the notebook/ subfolder).
for candidate in [Path.cwd(), *Path.cwd().parents]:
    if (candidate / "lending_club_analysis.py").exists():
        PROJECT_ROOT = candidate
        break
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("inline")  # embed plots in the notebook (script uses Agg instead)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                               precision_score, recall_score, roc_auc_score,
                               roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from lending_club_analysis import (class_weights, eda_summary,
                                   find_correlated_pairs, fit_preprocessing,
                                   load_data, make_eda_plots,
                                   permutation_importance, prepare_matrices,
                                   split_data, transform)

sns.set_theme(style="whitegrid")
DATA_PATH = PROJECT_ROOT / "data" / "loan_data.csv"
INPUT_PATH = PROJECT_ROOT / "data" / "input.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "output.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
df = load_data(DATA_PATH, INPUT_PATH, OUTPUT_PATH)
print(f"Dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
df.head()
""")

md(r"""### Data checks — missing values, duplicates, types""")
code(r"""
print("Missing values per column:\n", df.isna().sum()[df.isna().sum() > 0].to_string() if df.isna().any().any() else "  (none)")
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDtypes:\n", df.dtypes.to_string())
print("\nTarget balance (not.fully.paid):")
print(df["not.fully.paid"].value_counts().to_string())
print("\nTarget proportions (%):")
print((df["not.fully.paid"].value_counts(normalize=True) * 100).round(2).to_string())
df.describe().T.round(2)
""")

md(r"""**Key observations**
- No missing values and no duplicate rows — no imputation required.
- The target is **heavily imbalanced: ≈84% fully paid vs ≈16% defaulted**. A naive "predict everyone pays" model already scores ≈84% accuracy, so accuracy alone is misleading — we will judge the model mainly by **ROC-AUC, precision, recall and F1**, and use balanced class weights during training.
- `purpose` is the only object (categorical) column; everything else is numeric.""")
code(r"""
# Save a copy of every EDA figure to outputs/figures/ for the report.
# (The cells below re-plot the key charts inline as well.)
FIG_DIR.mkdir(parents=True, exist_ok=True)
make_eda_plots(df, FIG_DIR)
print("EDA figures written to", FIG_DIR)
""")

md(r"""## 2. Exploratory data analysis""")
code(r"""
# Target distribution
counts = df["not.fully.paid"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(["Fully paid (0)", "Not fully paid (1)"], counts.values,
              color=["#2E86AB", "#E94F37"], edgecolor="white")
for bar, c in zip(bars, counts.values):
    ax.annotate(f"{c:,}\n({c/len(df)*100:.1f}%)",
                (bar.get_x() + bar.get_width()/2, bar.get_height()),
                ha="center", va="bottom", fontsize=11)
ax.set_ylabel("Number of loans")
ax.set_title("Loan outcome distribution — highly imbalanced (84% / 16%)", weight="bold")
ax.set_ylim(0, counts.max() * 1.18)
plt.tight_layout(); plt.show()
""")
code(r"""
# Default rate by loan purpose and by credit.policy
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

by_purpose = df.groupby("purpose")["not.fully.paid"].agg(["mean", "count"]).sort_values("mean")
axes[0].barh(by_purpose.index, by_purpose["mean"] * 100, color="#E94F37", edgecolor="white")
for i, (rate, n) in enumerate(zip(by_purpose["mean"], by_purpose["count"])):
    axes[0].annotate(f"{rate*100:.1f}% (n={n:,})", (rate*100 + 0.4, i), va="center", fontsize=10)
axes[0].axvline(df["not.fully.paid"].mean()*100, color="black", ls="--", lw=1.2,
                label=f"Overall {df['not.fully.paid'].mean()*100:.1f}%")
axes[0].set_xlabel("Default rate (%)"); axes[0].set_title("By loan purpose", weight="bold")
axes[0].set_xlim(0, by_purpose["mean"].max()*100*1.4); axes[0].legend()

by_policy = df.groupby("credit.policy")["not.fully.paid"].agg(["mean", "count"])
axes[1].bar(["Does not meet\ncredit policy (0)", "Meets\ncredit policy (1)"],
            by_policy["mean"].values*100, color=["#E94F37", "#2E86AB"], edgecolor="white")
for x, (rate, n) in enumerate(zip(by_policy["mean"], by_policy["count"])):
    axes[1].annotate(f"{rate*100:.1f}%\n(n={n:,})", (x, rate*100), ha="center", va="bottom", fontsize=11)
axes[1].set_ylabel("Default rate (%)"); axes[1].set_title("By credit.policy", weight="bold")
axes[1].set_ylim(0, by_policy["mean"].max()*100*1.25)
plt.tight_layout(); plt.show()
""")
code(r"""
# Correlation of each numeric feature with the target
corr_target = df.corr(numeric_only=True)["not.fully.paid"].drop("not.fully.paid").sort_values()
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#E94F37" if v > 0 else "#2E86AB" for v in corr_target.values]
ax.barh(corr_target.index, corr_target.values, color=colors, edgecolor="white")
for i, v in enumerate(corr_target.values):
    ax.annotate(f"{v:+.2f}", (v + (0.01 if v > 0 else -0.01), i),
                ha="left" if v > 0 else "right", va="center", fontsize=10)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("Pearson correlation with not.fully.paid (default)")
ax.set_title("Strongest single correlates of default: int.rate (+), credit.policy (−), fico (−), inq.last.6mths (+)",
             weight="bold", fontsize=11)
plt.tight_layout(); plt.show()
corr_target.round(3).to_string()
""")
code(r"""
# Binned default rates — is risk monotonic in the key risk drivers?
specs = [("int.rate", [0, .09, .11, .13, .15, 1], "Interest rate"),
         ("fico", [0, 660, 690, 720, 750, 1000], "FICO score"),
         ("inq.last.6mths", [-1, 0, 1, 2, 4, 1000], "Inquiries last 6m"),
         ("revol.util", [-1, 20, 40, 60, 80, 1000], "Revolving utilisation (%)")]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, (col, bins, label) in zip(axes.flat, specs):
    g = df.groupby(pd.cut(df[col], bins), observed=True)["not.fully.paid"].agg(["mean", "count"])
    bars = ax.bar([str(i) for i in g.index], g["mean"].values*100, color="#2E86AB", edgecolor="white")
    for bar, rate in zip(bars, g["mean"].values):
        ax.annotate(f"{rate*100:.0f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_xlabel(label); ax.set_ylabel("Default rate (%)")
    ax.set_title(f"Default rate by {label}", weight="bold"); ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.show()
""")

md(r"""**EDA findings**
- `small_business` loans default most (≈27.8%), `major_purchase`/`credit_card` least (≈11%).
- Borrowers **not** meeting credit policy default at ≈27.8% vs ≈13.2% for those who meet it.
- Default risk rises **monotonically** with interest rate (5% → 25%), inquiries (12% → 32% for >4 inquiries) and revolving utilisation, and falls with FICO score (31% below 660 → 7% above 750).
- Skewness is extreme for `revol.bal` (11.2, max $1.2M vs median $8.6k), `delinq.2yrs` (6.1), `pub.rec` (5.1) and `inq.last.6mths` (3.6) — these need capping / log-transforming before a neural network (handled in §3).
- Full set of EDA figures is saved in `outputs/figures/` (`distributions_by_target.png`, `correlation_heatmap.png`, `int_rate_vs_fico.png`, …).""")

md(r"""## 3. Feature transformation & feature engineering

### 3.1 Train / validation / test split (stratified, done first)
68% train / 12% validation / 20% test, stratified on the target. Everything data-dependent below (correlation pruning, outlier caps, scaler) is **fitted on the training split only**.""")
code(r"""
train_df, val_df, test_df = split_data(df)
print(f"Train: {len(train_df):,}  Validation: {len(val_df):,}  Test: {len(test_df):,}")
print(f"Default rate — train {train_df['not.fully.paid'].mean():.3f}, "
      f"val {val_df['not.fully.paid'].mean():.3f}, test {test_df['not.fully.paid'].mean():.3f}")
""")

md(r"""### 3.2 Task 1 — categorical → discrete numerical (one-hot encoding of `purpose`)
`purpose` is nominal (no ordering), so it is converted to 7 binary indicator columns. All other columns are already numeric/discrete/counts.""")
code(r"""
# Illustration of the transformation applied inside transform():
pd.get_dummies(df["purpose"], prefix="purpose", dtype=float).head(8)
""")

md(r"""### 3.3 Task 3a — correlation pruning
Upper-triangle scan of the training-set correlation matrix: if |r| > 0.70 for a pair, the later column is dropped (the earlier one keeps the shared signal).""")
code(r"""
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.drop("not.fully.paid").tolist()
pairs, dropped = find_correlated_pairs(train_df[numeric_cols], threshold=0.70)
print("Feature pairs with |r| > 0.70 (training set):")
for a, b, r in pairs:
    print(f"  {a}  vs  {b}:  r = {r:+.3f}  ->  drop '{b}'")
print("\nDropped correlated features:", dropped)
""")

md(r"""Only one pair exceeds 0.70: **`int.rate` and `fico` are strongly negatively correlated (r ≈ −0.71)** — Lending Club prices risk into the interest rate, so the two carry largely the same signal. We keep `int.rate` (Lending Club's own risk price, and the strongest single correlate of default) and drop `fico`. Dropping one of the pair removes multicollinearity without losing the shared information. (All other pairs are ≤ 0.56.)

### 3.4 Task 3b — outlier capping and engineered features
- **Winsorise** `revol.bal`, `inq.last.6mths`, `delinq.2yrs`, `pub.rec`, `days.with.cr.line` at the training 99th percentile (e.g. `revol.bal` max $1,207,359 → ≈$164k cap; a handful of extreme rows otherwise dominate scaling).
- **`log_revol_bal = log1p(revol.bal)`** replaces `revol.bal` (skewness 11.2 → ≈1).
- **`credit_line_years = days.with.cr.line / 365.25`** replaces `days.with.cr.line` (interpretable years; no information lost).
- **`installment_to_income_ratio = (installment × 12) / exp(log.annual.inc)`** — annual repayment burden relative to income, a domain-meaningful debt-service feature. `annual_inc` itself is *not* kept as a column (it would duplicate `log.annual.inc`).""")
code(r"""
config = fit_preprocessing(train_df)
print("Outlier caps (train 99th percentile):")
for col, cap in config["caps"].items():
    print(f"  {col:18s} capped at {cap:,.1f}")
print("\nPurpose categories one-hot encoded:", config["purpose_categories"])

X_train_raw, y_train = transform(train_df, config)
X_val_raw, y_val = transform(val_df, config)
X_test_raw, y_test = transform(test_df, config)
print(f"\nFinal features ({X_train_raw.shape[1]}): {list(X_train_raw.columns)}")
X_train_raw.head()
""")
code(r"""
# Sanity check: no remaining pair of final numeric features is strongly correlated
c = X_train_raw.select_dtypes(include=[np.number]).corr().abs()
np.fill_diagonal(c.values, 0)
print(f"Max |correlation| among final features: {c.max().max():.2f}  (threshold was 0.70)")
print("\nEngineered-feature summary:")
print(X_train_raw[["installment_to_income_ratio", "credit_line_years", "log_revol_bal"]].describe().round(2).to_string())
""")

md(r"""### 3.5 Scaling
Features are standardised (`StandardScaler`) fitted on the training split only, so the network sees comparable scales and test/val statistics never leak into training.""")
code(r"""
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw.reindex(columns=X_train_raw.columns, fill_value=0.0))
X_test = scaler.transform(X_test_raw.reindex(columns=X_train_raw.columns, fill_value=0.0))
feature_names = list(X_train_raw.columns)
print(f"Scaled matrices: train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
y_train, y_val, y_test = y_train.values, y_val.values, y_test.values
""")

md(r"""## 4. Modelling — Keras / TensorFlow neural network (Task 4)

Architecture: input (19 features) → Dense(64, ReLU) → Dropout(0.20) → Dense(32, ReLU) → Dropout(0.20) → Dense(16, ReLU) → Dropout(0.20) → Dense(1, sigmoid). Dropout regularises against overfitting the majority class. Because the data are 84/16 imbalanced, training uses **balanced class weights** (defaulters count ≈2.6× more) instead of plain resampling, plus early stopping on validation loss.""")
code(r"""
import tensorflow as tf
from tensorflow import keras

tf.random.set_seed(42)
np.random.seed(42)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

# Architecture chosen by validation ROC-AUC among a small grid
# (hidden sizes / dropout rates / learning rates).
model = keras.Sequential([
    keras.layers.Input(shape=(X_train.shape[1],)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dropout(0.20),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dropout(0.20),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dropout(0.20),
    keras.layers.Dense(1, activation="sigmoid"),
], name="lending_club_default_nn")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[keras.metrics.AUC(name="auc"),
             keras.metrics.Precision(name="precision"),
             keras.metrics.Recall(name="recall")],
)
model.summary()
""")
code(r"""
cw = {int(k): float(v) for k, v in class_weights(y_train).items()}
print("Balanced class weights:", cw)

early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=64,
    class_weight=cw, callbacks=[early_stop], verbose=2,
)
print(f"\nTraining stopped after {len(history.history['loss'])} epochs (best weights restored).")
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric, title in zip(axes, ["loss", "auc"], ["Loss", "ROC-AUC"]):
    ax.plot(history.history[metric], label="train")
    ax.plot(history.history[f"val_{metric}"], label="validation")
    ax.set_xlabel("Epoch"); ax.set_ylabel(metric); ax.set_title(title, weight="bold"); ax.legend()
plt.tight_layout(); plt.show()
fig.savefig(FIG_DIR / "training_curves.png", dpi=150)
""")

md(r"""## 5. Evaluation on the untouched test set
Headline metrics are reported at the default 0.5 probability threshold. Because the classes are imbalanced, ROC-AUC / F1 / recall matter more than raw accuracy (a "predict everyone pays" baseline already gets ≈84% accuracy but catches zero defaults).""")
code(r"""
def evaluate(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

test_prob = model.predict(X_test, verbose=0).ravel()
val_prob = model.predict(X_val, verbose=0).ravel()
nn_metrics = evaluate(y_test, test_prob, 0.5)

# Best-F1 threshold chosen on validation only (never on test)
thresholds = np.arange(0.05, 0.95, 0.01)
best_t = float(thresholds[np.argmax([f1_score(y_val, (val_prob >= t).astype(int), zero_division=0) for t in thresholds])])
nn_best = evaluate(y_test, test_prob, best_t)

# Simple logistic-regression baseline on the same features/scaling
from sklearn.linear_model import LogisticRegression
lr_clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr_clf.fit(X_train, y_train)
lr_metrics = evaluate(y_test, lr_clf.predict_proba(X_test)[:, 1], 0.5)

majority_acc = max(np.mean(y_test == 0), np.mean(y_test == 1))
results = pd.DataFrame({
    "Accuracy":  [majority_acc, lr_metrics["accuracy"], nn_metrics["accuracy"]],
    "Precision": [0.0, lr_metrics["precision"], nn_metrics["precision"]],
    "Recall":    [0.0, lr_metrics["recall"], nn_metrics["recall"]],
    "F1":        [0.0, lr_metrics["f1"], nn_metrics["f1"]],
    "ROC-AUC":   [0.5, lr_metrics["roc_auc"], nn_metrics["roc_auc"]],
}, index=["Majority class (all paid)", "Logistic regression", "Keras neural network"])
print(f"Best-F1 threshold from validation: {best_t:.2f}")
print(results.round(3).to_string())
print(f"\nKeras NN at best-F1 threshold ({best_t:.2f}): "
      f"F1={nn_best['f1']:.3f}, precision={nn_best['precision']:.3f}, recall={nn_best['recall']:.3f}")
""")
code(r"""
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(np.array(nn_metrics["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False,
            ax=ax, xticklabels=["Predicted paid", "Predicted default"],
            yticklabels=["Actual paid", "Actual default"])
ax.set_title("Confusion matrix (test, threshold 0.5)", weight="bold")
plt.tight_layout(); plt.show()
fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
fpr, tpr, _ = roc_curve(y_test, test_prob)
ax.plot(fpr, tpr, color="#E94F37", lw=2, label=f"Keras NN (AUC = {nn_metrics['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color="grey", label="Random (0.500)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curve (test set)", weight="bold"); ax.legend(loc="lower right")
plt.tight_layout(); plt.show()
fig.savefig(FIG_DIR / "roc_curve.png", dpi=150)
plt.close(fig)
""")

md(r"""### Which features drive the predictions? (permutation importance)
Each test-set feature column is shuffled in turn; the drop in ROC-AUC measures how much the model relies on it.""")
code(r"""
imp = permutation_importance(model, X_test, y_test, feature_names, n_repeats=5)
top = imp.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top["feature"], top["auc_drop_mean"], xerr=top["auc_drop_std"],
        color="#2E86AB", edgecolor="white", capsize=3)
ax.set_xlabel("Mean drop in ROC-AUC when the feature is shuffled")
ax.set_title("Permutation importance (top 12, test set)", weight="bold")
plt.tight_layout(); plt.show()
imp.head(15).round(4).to_string(index=False)
""")

code(r"""
# Persist artefacts (same filenames the standalone script writes)
import json
import pickle
model_dir = PROJECT_ROOT / "outputs" / "model"
model_dir.mkdir(parents=True, exist_ok=True)
model.save(model_dir / "lending_club_default_model.keras")
preproc = dict(config)
preproc["scaler"] = scaler
preproc["feature_names"] = feature_names
with open(model_dir / "preprocessor.pkl", "wb") as f:
    pickle.dump(preproc, f)

pd.DataFrame({
    "actual_not_fully_paid": y_test,
    "predicted_probability": test_prob,
    "predicted_label_0.5": (test_prob >= 0.5).astype(int),
}).to_csv(PROJECT_ROOT / "outputs" / "predictions_test.csv", index=False)
imp.to_csv(PROJECT_ROOT / "outputs" / "permutation_importance.csv", index=False)

with open(PROJECT_ROOT / "outputs" / "metrics.json", "w") as f:
    json.dump({
        # Same schema as lending_club_analysis.py writes
        "keras_model": {
            "at_threshold_0.5": nn_metrics,
            "best_f1_threshold_from_validation": best_t,
            "at_best_f1_threshold": nn_best,
        },
        "logistic_regression_baseline_at_0.5": lr_metrics,
        "majority_class_baseline_accuracy": float(majority_acc),
        "splits": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))},
        "dropped_correlated_features": config["dropped_correlated"],
        "correlated_pairs_above_threshold": [
            {"feature_a": a, "feature_b": b, "correlation": r} for a, b, r in config["correlated_pairs"]
        ],
        "outlier_caps_99th_percentile": config["caps"],
        "purpose_categories": config["purpose_categories"],
        "feature_names": feature_names,
        "n_features_used": len(feature_names),
        "epochs_trained": len(history.history["loss"]),
        "top_permutation_features": imp.head(10).to_dict("records"),
    }, f, indent=2)
print("Saved model + preprocessor.pkl + metrics.json to outputs/")
""")

md(f"""## 6. Conclusions

**Test-set results (threshold 0.5)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority class (predict all paid) | {maj:.3f} | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression (baseline) | {fmt(lr, 'accuracy')} | {fmt(lr, 'precision')} | {fmt(lr, 'recall')} | {fmt(lr, 'f1')} | {fmt(lr, 'roc_auc')} |
| **Keras neural network** | **{fmt(nn, 'accuracy')}** | **{fmt(nn, 'precision')}** | **{fmt(nn, 'recall')}** | **{fmt(nn, 'f1')}** | **{fmt(nn, 'roc_auc')}** |

At the validation-chosen best-F1 threshold ({best_t_str}), the NN reaches F1 ≈ {fmt(best, 'f1')} (precision {fmt(best, 'precision')}, recall {fmt(best, 'recall')}).

**What the analysis showed**
1. **The data are imbalanced (84% paid / 16% default) with no missing values.** Accuracy is therefore a weak metric; balanced class weights + ROC-AUC/F1/recall are the meaningful criteria.
2. **Risk is priced into `int.rate`** (strongest correlate of default, +0.16) and is strongly collinear with `fico` (r ≈ −0.71) — `fico` was dropped after correlation pruning, and the interest rate retains that signal.
3. **EDA risk gradient is monotonic:** default rises with interest rate, inquiries, revolving utilisation and `dti`, and falls with FICO, income and meeting `credit.policy`; `small_business` purpose is the riskiest segment (≈28% default).
4. **Feature engineering that mattered:** one-hot `purpose`; capping extreme outliers; `log_revol_bal` for the heavily skewed revolving balance; `installment_to_income_ratio` as a debt-service burden measure; `credit_line_years` for interpretability.
5. **Model behaviour:** the Keras network (64→32→16, dropout, early stopping, balanced class weights) discriminates defaulters moderately well (ROC-AUC ≈ {fmt(nn, 'roc_auc')}) — well above chance and competitive with logistic regression, as expected for a small tabular dataset where the signal is largely additive. Permutation importance (above) confirms the model relies mainly on the pricing/credit-history features identified in EDA, which is a good sanity check.

**Limitations & next steps**
- ROC-AUC ≈ {fmt(nn, 'roc_auc')} is respectable but far from perfect: application-time features alone cannot perfectly separate defaulters. At threshold 0.5 the model trades some precision for recall on the minority class — in a lending-policy setting the threshold should be chosen from the cost of a missed default vs a wrongly declined good loan, not from F1 alone.
- `int.rate` partially *leaks* Lending Club's own risk judgement (it is set by the lender, not the borrower). A production scoring model for *unpriced* applicants should be re-validated without it.
- Possible improvements: calibrated probabilities, a gradient-boosted-trees comparison, SMOTE vs class-weight ablation, and segment-specific thresholds (e.g. `small_business`).

**How to reproduce**
```bash
pip install -r requirements.txt
python lending_club_analysis.py          # EDA + training + all artefacts in outputs/
# or run this notebook end-to-end
```
Outputs: `outputs/figures/*.png`, `outputs/model/lending_club_default_model.keras`, `outputs/metrics.json`, `outputs/predictions_test.csv`, `outputs/permutation_importance.csv`.
""")

nb["cells"] = cells
out = ROOT / "notebook" / "Lending_Club_Loan_Default_Prediction.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(out))
print("Wrote", out, f"({len(cells)} cells)")
